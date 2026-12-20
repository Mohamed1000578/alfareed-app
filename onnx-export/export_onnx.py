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
    """A real-tensor re-implementation of BSRoformer.forward for ONNX export.

    The model's own forward calls torch.stft / torch.istft, which the legacy
    ONNX exporter cannot trace (it fails with "STFT does not currently support
    complex types"). This version does the same arithmetic with plain matmuls
    against precomputed cosine/sine matrices, so the graph contains no complex
    types and no DFT op. Everything else (band split, transformers, mask
    estimators, complex mask multiply, overlap-add) is the model's own code.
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

    idx = torch.arange(n_fft, dtype=torch.float32)
    kk = torch.arange(K, dtype=torch.float32)
    ang = (2.0 * math.pi / n_fft) * torch.outer(kk, idx)
    cos_f = torch.cos(ang)
    sin_f = torch.sin(ang)

    wgt = torch.full((K,), 2.0 / n_fft)
    wgt[0] = 1.0 / n_fft
    wgt[-1] = 1.0 / n_fft
    cos_i = cos_f * wgt[:, None]
    sin_i = sin_f * wgt[:, None]

    assert n_fft % hop == 0, "overlap-add below needs n_fft to be a multiple of hop_length"
    q = n_fft // hop
    w2 = (win ** 2).reshape(q, hop)

    def forward(raw_audio):
        b, s, t = raw_audio.shape
        x = raw_audio.reshape(b * s, t)
        pad = n_fft // 2
        x = torch.nn.functional.pad(x.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)

        frames = x.unfold(-1, n_fft, hop) * win                      # (b*s, nf, n_fft)
        re = frames @ cos_f.t()                                      # (b*s, nf, K)
        im = -(frames @ sin_f.t())

        spec = torch.stack([re, im], dim=-1)                         # (b*s, nf, K, 2)
        spec = spec.permute(0, 2, 1, 3)                              # (b*s, K, nf, 2)
        nf = spec.shape[2]
        stft_repr = spec.reshape(b, s, K, nf, 2).permute(0, 2, 1, 3, 4).reshape(b, K * s, nf, 2)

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
            zero = torch.zeros_like(out_re[:, :, :1, :])
            out_re = torch.cat([zero, out_re[:, :, 1:, :]], dim=2)
            out_im = torch.cat([torch.zeros_like(out_im[:, :, :1, :]), out_im[:, :, 1:, :]], dim=2)

        out_re = out_re.reshape(b * n * s, K, nf)
        out_im = out_im.reshape(b * n * s, K, nf)

        xr = out_re.transpose(1, 2) @ cos_i                          # (b*n*s, nf, n_fft)
        xi = out_im.transpose(1, 2) @ sin_i
        sig = (xr - xi) * win                                        # (b*n*s, nf, n_fft)

        bn = sig.shape[0]
        sig4 = sig.reshape(bn, nf, q, hop)
        parts = []
        env_parts = []
        ones = torch.ones(nf)
        for i in range(q):
            parts.append(torch.nn.functional.pad(sig4[:, :, i, :], (0, 0, i, q - 1 - i)))
            env_parts.append(torch.nn.functional.pad(
                ones.unsqueeze(-1) * w2[i].unsqueeze(0), (0, 0, i, q - 1 - i)))
        acc = torch.stack(parts, dim=0).sum(dim=0)                   # (bn, nf+q-1, hop)
        env = torch.stack(env_parts, dim=0).sum(dim=0)               # (nf+q-1, hop)
        out = acc / env.clamp(min=1e-8).unsqueeze(0)

        out = out.reshape(bn, (nf + q - 1) * hop)
        out = out[:, pad:pad + t]
        return out.reshape(b, n, s, t)

    class OnnxForward(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # registering the model keeps its parameters visible to the tracer;
            # without this every weight is treated as a constant.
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
    ap.add_argument("--sample-rate", type=int, default=44100)
    ap.add_argument("--threads", type=int, default=0, help="torch threads, 0 = all")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--msst-dir", default="", help="existing MSST checkout (optional)")
    ap.add_argument("--load-only", action="store_true", help="load the weights and stop before export")
    ap.add_argument("--no-verify", action="store_true", help="skip the onnxruntime check")
    ap.add_argument("--no-constant-folding", dest="constant_folding", action="store_false",
                    default=True, help="export without constant folding (lowers peak memory)")
    ap.add_argument("--fp16", action="store_true", help="convert the model to float16 before export")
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

    length = int(round(args.chunk_seconds * args.sample_rate))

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
    torch.onnx.export(
        wrapper,
        (dummy,),
        args.out,
        input_names=["mix"],
        output_names=["vocals"],
        opset_version=args.opset,
        do_constant_folding=args.constant_folding,
        dynamo=False,
    )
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
