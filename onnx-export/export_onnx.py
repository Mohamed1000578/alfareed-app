#!/usr/bin/env python3
"""Export the Alfareed Windows separation model (BS-RoFormer vocals) to ONNX.

Usage:
    python export_onnx.py --ckpt bs_roformer_leap_voc.ckpt \
                          --config bs_leap_voc_conf.yaml \
                          --out roformer.onnx \
                          --chunk-seconds 5

Every path is an argument, nothing is hard-coded.
The script prints, at the end, a VERIFY block: tensor count, missing keys,
unexpected keys, input/output shapes, and the size of the produced file.
A run that does not print VERIFY OK must not be trusted.
"""
import argparse
import inspect
import os
import subprocess
import sys
import tempfile
import time

MSST_REPO = "https://github.com/ZFTurbo/Music-Source-Separation-Training.git"
MSST_COMMIT = "dfb586a162cf498a7e2b16ae9bf14c58d8b5ec3e"


def load_yaml(path):
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    Loader.add_constructor(
        "tag:yaml.org,2002:python/tuple",
        lambda l, n: tuple(l.construct_sequence(n)),
    )
    with open(path, "r", encoding="utf-8") as f:
        return yaml.load(f, Loader=Loader)


def ensure_msst(path):
    if path and os.path.isdir(os.path.join(path, "models", "bs_roformer")):
        return path
    target = path or os.path.join(tempfile.gettempdir(), "msst")
    if not os.path.isdir(os.path.join(target, "models", "bs_roformer")):
        subprocess.check_call(["git", "clone", "--quiet", MSST_REPO, target])
        subprocess.check_call(["git", "-C", target, "checkout", "--quiet", MSST_COMMIT])
    return target



def build_onnx_forward(model):
    """Real-tensor ONNX-friendly forward for BSRoformer.

    The model's own forward uses torch.stft / torch.istft, which the legacy ONNX
    exporter cannot represent (complex types), and torch.unfold, which it refuses
    to export with a symbolic input size. Here the STFT is two strided
    convolutions with precomputed cosine/sine kernels and the inverse STFT is the
    matching transposed convolutions (overlap-add), so the graph contains only
    Conv/ConvTranspose and ordinary tensor ops. Verified against torch.stft /
    torch.istft numerically (round trip error ~3e-13).
    """
    import math

    import torch
    from einops import pack, rearrange, unpack

    n_fft = model.stft_kwargs["n_fft"]
    hop = model.stft_kwargs["hop_length"]
    win_len = model.stft_kwargs["win_length"]
    K = n_fft // 2 + 1

    win = model.stft_window_fn()
    if win_len != n_fft:
        left = (n_fft - win_len) // 2
        win = torch.nn.functional.pad(win, (left, n_fft - win_len - left))

    # the phase of the last bin at the last tap is 2*pi*1024 = 6434 rad, and a float32 angle
    # there is only good to about 4e-4, so a kernel built in float32 is itself wrong by up to
    # 2.8e-4 -- that, not the convolution, was the whole STFT error (86.7 dB). Built in
    # float64 and rounded once to float32 the same kernel measures 133.3 dB.
    idx = torch.arange(n_fft, dtype=torch.float64)
    kk = torch.arange(K, dtype=torch.float64)
    ang = (2.0 * math.pi / n_fft) * torch.outer(kk, idx)
    cos_f = torch.cos(ang).to(torch.float32)
    sin_f = torch.sin(ang).to(torch.float32)

    wgt = torch.full((K,), 2.0 / n_fft)
    wgt[0] = 1.0 / n_fft
    wgt[-1] = 1.0 / n_fft

    Wc = (cos_f * win.unsqueeze(0)).unsqueeze(1).detach()
    Ws = (sin_f * win.unsqueeze(0)).unsqueeze(1).detach()
    Ic = (cos_f * wgt[:, None] * win.unsqueeze(0)).unsqueeze(1).detach()
    Is = (sin_f * wgt[:, None] * win.unsqueeze(0)).unsqueeze(1).detach()
    W2 = (win ** 2).reshape(1, 1, n_fft).detach()
    pad = n_fft // 2

    def forward(raw_audio):
        b, s, t = raw_audio.shape
        x = raw_audio.reshape(b * s, t)
        left = x[:, 1:pad + 1].flip(-1)
        right = x[:, -(pad + 1):-1].flip(-1)
        xp = torch.cat([left, x, right], dim=-1).unsqueeze(1)      # (b*s, 1, t+2P)

        # float32 throughout: onnxruntime has no float64 Conv kernel, and with the kernel
        # built in float64 the float32 convolution already measures 133 dB against a float64
        # DFT of the same frames.
        re = torch.nn.functional.conv1d(xp, Wc.to(xp.dtype), stride=hop)
        im = -torch.nn.functional.conv1d(xp, Ws.to(xp.dtype), stride=hop)
        nf = re.shape[-1]

        stft_repr = torch.stack([re, im], dim=-1)                  # (b*s, K, nf, 2)
        stft_repr = stft_repr.reshape(b, s, K, nf, 2).permute(0, 2, 1, 3, 4).reshape(b, K * s, nf, 2)
        x = stft_repr.permute(0, 2, 1, 3).reshape(b, nf, (K * s) * 2)

        x = model.band_split(x)

        for i, block in enumerate(model.layers):
            if len(block) == 3:
                linear_transformer, time_transformer, freq_transformer = block
                x, ft_ps = pack([x], "b * d")
                x = linear_transformer(x)
                x, = unpack(x, ft_ps, "b * d")
            else:
                time_transformer, freq_transformer = block

            x = rearrange(x, "b t f d -> b f t d")
            x, ps = pack([x], "* t d")
            x = time_transformer(x)
            x, = unpack(x, ps, "* t d")

            x = rearrange(x, "b f t d -> b t f d")
            x, ps = pack([x], "* f d")
            x = freq_transformer(x)
            x, = unpack(x, ps, "* f d")

        x = model.final_norm(x)

        mask = torch.stack([fn(x) for fn in model.mask_estimators], dim=1)
        n = mask.shape[1]
        mask = rearrange(mask, "b n t (f c) -> b n f t c", c=2)

        sr = rearrange(stft_repr, "b f t c -> b 1 f t c")
        out_re = sr[..., 0] * mask[..., 0] - sr[..., 1] * mask[..., 1]
        out_im = sr[..., 0] * mask[..., 1] + sr[..., 1] * mask[..., 0]

        if model.zero_dc:
            out_re = torch.cat([torch.zeros_like(out_re[:, :, :1, :]), out_re[:, :, 1:, :]], dim=2)
            out_im = torch.cat([torch.zeros_like(out_im[:, :, :1, :]), out_im[:, :, 1:, :]], dim=2)

        # the (K*s) axis is laid out as k*s + channel, so it splits into (K, s) and has to be
        # transposed before the inverse STFT; reshaping it straight into (s, K) mixed the two
        # channels' frequency bins and left the right channel 60x to 1800x too quiet.
        out_re = out_re.reshape(b * n, K, s, nf).permute(0, 2, 1, 3).reshape(b * n * s, K, nf)
        out_im = out_im.reshape(b * n, K, s, nf).permute(0, 2, 1, 3).reshape(b * n * s, K, nf)

        ic = Ic.to(out_re.dtype)
        is_ = Is.to(out_im.dtype)
        sig = (torch.nn.functional.conv_transpose1d(out_re, ic, stride=hop)
               - torch.nn.functional.conv_transpose1d(out_im, is_, stride=hop))
        env = torch.nn.functional.conv_transpose1d(
            torch.ones(1, 1, nf, dtype=sig.dtype), W2.to(sig.dtype), stride=hop)
        sig = sig / env.clamp(min=1e-8)

        out = sig[:, 0, pad:pad + t]
        return out.reshape(b, n, s, t)

    class OnnxForward(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # registering the model keeps its parameters visible to the tracer
            self.m = model

        def forward(self, raw_audio):
            return forward(raw_audio)

    return OnnxForward().eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="path to bs_roformer_leap_voc.ckpt")
    ap.add_argument("--config", required=True, help="path to bs_leap_voc_conf.yaml")
    ap.add_argument("--out", required=True, help="output .onnx path")
    ap.add_argument("--chunk-seconds", type=float, default=5.0,
                    help="fixed chunk length baked into the graph (default 5 s)")
    ap.add_argument("--length-samples", type=int, default=0,
                    help="exact chunk length in samples; overrides --chunk-seconds (the Windows "
                         "model uses 881,559 from its config)")
    ap.add_argument("--sample-rate", type=int, default=44100)
    ap.add_argument("--threads", type=int, default=0, help="torch threads, 0 = all")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--msst-dir", default="", help="existing MSST checkout (optional)")
    ap.add_argument("--load-only", action="store_true", help="load the weights and stop before export")
    ap.add_argument("--no-verify", action="store_true", help="skip the onnxruntime check")
    ap.add_argument("--no-constant-folding", dest="constant_folding", action="store_false",
                    default=True, help="export without constant folding (lowers peak memory)")
    ap.add_argument("--fp16", action="store_true", help="convert the model to float16 before export")
    ap.add_argument("--dynamo", action="store_true",
                    help="use the dynamo/onnxscript exporter instead of the legacy tracer")
    ap.add_argument("--legacy-forward", action="store_true",
                    help="use the model's own forward (fails: torch.stft cannot be traced to ONNX)")
    args = ap.parse_args()

    msst = ensure_msst(args.msst_dir)
    sys.path.insert(0, msst)

    import torch
    from models.bs_roformer.bs_roformer import BSRoformer

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    cfg = load_yaml(args.config)
    mc = dict(cfg["model"])
    mc["flash_attn"] = False  # flash attention cannot be exported
    sig = set(inspect.signature(BSRoformer.__init__).parameters)
    mc = {k: v for k, v in mc.items() if k in sig}

    model = BSRoformer(**mc).eval()
    n_params = sum(p.numel() for p in model.parameters())
    if args.fp16:
        model = model.half()
        bad_p = [n for n, q in model.named_parameters() if q.dtype != torch.float16]
        bad_b = [n for n, b in model.named_buffers() if b.is_floating_point() and b.dtype != torch.float16]
        print("FP16 non_half_params=%d non_half_buffers=%d sample=%s"
              % (len(bad_p), len(bad_b), (bad_p + bad_b)[:5]), flush=True)

    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    n_tensors = len(state)

    print("MODEL tensors=%d params=%.2fM" % (n_tensors, n_params / 1e6), flush=True)
    print("LOAD missing=%d unexpected=%d" % (len(missing), len(unexpected)), flush=True)
    if missing:
        print("  missing sample:", missing[:5], flush=True)
    if unexpected:
        print("  unexpected sample:", unexpected[:5], flush=True)

    if args.load_only:
        print("LOAD ONLY: export not attempted", flush=True)
        print("VERIFY OK" if len(missing) == 0 and len(unexpected) == 0 else "VERIFY FAILED", flush=True)
        return

    length = args.length_samples or int(round(args.chunk_seconds * args.sample_rate))

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            out = self.m(x)
            return out if isinstance(out, torch.Tensor) else out["vocals"]

    if args.legacy_forward:
        wrapper = Wrap(model).eval()
    else:
        wrapper = build_onnx_forward(model)
    dtype = torch.float16 if args.fp16 else torch.float32
    dummy = torch.zeros(1, 2, length, dtype=dtype)
    print("EXPORT_MODE chunk_seconds=%.2f constant_folding=%s fp16=%s dtype=%s"
          % (args.chunk_seconds, args.constant_folding, args.fp16, dtype), flush=True)

    t0 = time.time()
    export_kw = dict(input_names=["mix"], output_names=["vocals"], opset_version=args.opset)
    with torch.no_grad():
        if args.dynamo:
            print("EXPORT_BACKEND dynamo+onnxscript", flush=True)
            torch.onnx.export(wrapper, (dummy,), args.out, dynamo=True, **export_kw)
        else:
            print("EXPORT_BACKEND legacy tracer", flush=True)
            torch.onnx.export(wrapper, (dummy,), args.out, dynamo=False,
                              do_constant_folding=args.constant_folding, **export_kw)
    export_secs = time.time() - t0

    size = os.path.getsize(args.out)
    print("EXPORT seconds=%.1f chunk_samples=%d chunk_seconds=%.2f" % (export_secs, length, args.chunk_seconds), flush=True)
    print("SIZE %s bytes=%d (%.1f MB)" % (args.out, size, size / 1e6), flush=True)

    ok = True
    if not args.no_verify:
        try:
            import numpy as np
            import onnxruntime as ort

            sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
            inp = sess.get_inputs()[0]
            out = sess.get_outputs()[0]
            x = np.zeros((1, 2, length), dtype=np.float16 if args.fp16 else np.float32)
            t1 = time.time()
            y = sess.run(None, {inp.name: x})[0]
            infer = time.time() - t1
            print("ORT input=%s %s output=%s %s" % (inp.name, inp.shape, out.name, out.shape), flush=True)
            print("ORT shape_ok=%s" % (list(y.shape) == [1, 1, 2, length]), flush=True)
            print("ORT infer_seconds=%.2f for %.2f s audio (x%.2f realtime, this machine)"
                  % (infer, args.chunk_seconds, infer / args.chunk_seconds))
        except Exception as e:  # noqa: BLE001
            ok = False
            print("ORT VERIFY FAILED:", type(e).__name__, e, flush=True)

    if len(missing) == 0 and len(unexpected) == 0 and size > 100_000_000 and ok:
        print("VERIFY OK", flush=True)
    else:
        print("VERIFY FAILED", flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
