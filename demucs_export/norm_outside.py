"""Test the fix the stage comparison points at.

The divergence starts at the graph's first tensor: the normalisation
`x = (x - mean) / (1e-5 + std)` with a reduction over dims (1,2,3), which onnxruntime
accumulates in a different order than torch. This export takes mean and std as inputs,
computed once in float64 outside the graph, so the graph only does the elementwise part.

Reports two numbers:
  a) onnx(external norm) vs torch(same external norm) - graph fidelity with the fix
  b) onnx(external norm) vs torch(original in-graph norm) - practical difference from the
     reference implementation as it exists today
"""
import hashlib
import json
import os
import sys

import numpy as np
import torch

CKPT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/htdemucs_6s.th"
OUT = "/tmp/htdemucs_normout.onnx"

_src = open(os.path.join(os.path.dirname(__file__), "htdemucs_export.py")).read()
_ns = {}
exec(compile(_src.split("def main()")[0], "htdemucs_export_prefix", "exec"), _ns)
Core, load, reference_clip = _ns["Core"], _ns["load"], _ns["reference_clip"]


class CoreExt(torch.nn.Module):
    """Core.forward with the normalisation statistics supplied as inputs."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, mix, mag, mean, std):
        m = self.m
        x = mag
        B, C, Fq, T = x.shape
        x = (x - mean) / (1e-5 + std)

        xt = mix
        meant = xt.mean(dim=(1, 2), keepdim=True)
        stdt = xt.std(dim=(1, 2), keepdim=True)
        xt = (xt - meant) / (1e-5 + stdt)

        saved, saved_t, lengths, lengths_t = [], [], [], []
        for idx, encode in enumerate(m.encoder):
            lengths.append(x.shape[-1])
            inject = None
            if idx < len(m.tencoder):
                lengths_t.append(xt.shape[-1])
                tenc = m.tencoder[idx]
                xt = tenc(xt)
                if not tenc.empty:
                    saved_t.append(xt)
                else:
                    inject = xt
            x = encode(x, inject)
            if idx == 0 and m.freq_emb is not None:
                frs = torch.arange(x.shape[-2], device=x.device)
                emb = m.freq_emb(frs).t()[None, :, :, None].expand_as(x)
                x = x + m.freq_emb_scale * emb
            saved.append(x)

        if m.crosstransformer:
            if m.bottom_channels:
                b, c, f, t = x.shape
                x = torch.reshape(x, (b, c, f * t))
                x = m.channel_upsampler(x)
                x = torch.reshape(x, (b, c, f, t))
                xt = m.channel_upsampler_t(xt)
            x, xt = m.crosstransformer(x, xt)
            if m.bottom_channels:
                b, c, f, t = x.shape
                x = torch.reshape(x, (b, c, f * t))
                x = m.channel_downsampler(x)
                x = torch.reshape(x, (b, c, f, t))
                xt = m.channel_downsampler_t(xt)

        for idx, decode in enumerate(m.decoder):
            skip = saved.pop(-1)
            x, pre = decode(x, skip, lengths.pop(-1))
            offset = m.depth - len(m.tdecoder)
            if idx >= offset:
                tdec = m.tdecoder[idx - offset]
                length_t = lengths_t.pop(-1)
                if tdec.empty:
                    pre = pre[:, :, 0]
                    xt, _ = tdec(pre, None, length_t)
                else:
                    skip = saved_t.pop(-1)
                    xt, _ = tdec(xt, skip, length_t)

        S = len(m.sources)
        x = x.view(B, S, -1, Fq, T)
        x = x * std[:, None] + mean[:, None]
        return x


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    m, kw = load(CKPT)
    m.eval()
    for mod in m.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0

    seg = float(kw["segment"])
    sr = int(kw["samplerate"])
    training_length = int(round(seg * sr))
    mix = reference_clip(sr, 1.5)
    length = mix.shape[-1]
    mix_p = torch.nn.functional.pad(mix, (0, training_length - length)) if length < training_length else mix

    with torch.no_grad():
        z = m._spec(mix_p)
        mag = m._magnitude(z)

    # float64 statistics, then float32 for the graph
    mean64 = mag.to(torch.float64).mean(dim=(1, 2, 3), keepdim=True)
    std64 = mag.to(torch.float64).std(dim=(1, 2, 3), keepdim=True)
    mean32 = mean64.float()
    std32 = std64.float()
    print("mean %.9f std %.9f (float64)" % (float(mean64), float(std64)), flush=True)

    core_ref = Core(m).eval()
    with torch.no_grad():
        mask_orig = core_ref(mix_p, mag)          # the reference implementation today

    ext = CoreExt(m).eval()
    with torch.no_grad():
        mask_ext = ext(mix_p, mag, mean32, std32)  # same math, statistics passed in

    torch.onnx.export(
        ext, (mix_p, mag, mean32, std32), OUT,
        input_names=["mix", "mag", "mean", "std"], output_names=["mask"],
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    print("onnx %s bytes=%d" % (OUT, os.path.getsize(OUT)), flush=True)

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(OUT, so, providers=["CPUExecutionProvider"])
    mask_onnx = sess.run(None, {"mix": mix_p.numpy(), "mag": mag.numpy(),
                               "mean": mean32.numpy(), "std": std32.numpy()})[0]

    a = mask_onnx.astype(np.float64)
    b = mask_ext.numpy().astype(np.float64)
    c = mask_orig.numpy().astype(np.float64)

    def stats(x, y):
        d = np.abs(x - y)
        return {"max": float(d.max()), "mean": float(d.mean()),
                "rel": float(d.max() / max(float(np.abs(y).max()), 1e-12))}

    fixed = stats(a, b)
    vs_orig = stats(a, c)
    print("onnx(external norm) vs torch(same external norm): max=%.3e mean=%.3e rel=%.3e"
          % (fixed["max"], fixed["mean"], fixed["rel"]), flush=True)
    print("onnx(external norm) vs torch(original in-graph norm): max=%.3e mean=%.3e rel=%.3e"
          % (vs_orig["max"], vs_orig["mean"], vs_orig["rel"]), flush=True)

    out = {"onnx_bytes": os.path.getsize(OUT),
           "onnx_sha256": hashlib.sha256(open(OUT, "rb").read()).hexdigest(),
           "mean_float64": float(mean64), "std_float64": float(std64),
           "fixed_vs_torch_same_norm": fixed,
           "fixed_vs_original_torch": vs_orig,
           "mask_shape": list(a.shape),
           "mask_rms_torch": float(np.sqrt((c ** 2).mean())),
           "client_requirement": ("the app must compute mean and std itself, in float64 over the whole "
                                  "magnitude tensor along dims (1,2,3) with keepdim, then cast both to "
                                  "float32 and pass them as the mean/std inputs; the graph no longer "
                                  "computes them")}
    os.makedirs("ci-results-demucs", exist_ok=True)
    with open("ci-results-demucs/norm_outside.txt", "w") as f:
        json.dump(out, f, indent=1)
    print("wrote ci-results-demucs/norm_outside.txt", flush=True)


main()
