"""Export htdemucs_6s as ONNX with no complex tensors in the graph.

The network's own forward runs a complex STFT, keeps the complex spectrogram
through the Wiener masking and inverts it. ONNX has no complex tensors, so the
graph carries the part that is real arithmetic only:

    mag [1, 2C, Fr, T]  (the complex spectrogram seen as re/im channels)
    mix [1, 2, L]       (the waveform, for the time branch)
 -> mask [1, S, 2C, Fr, T]

The client does the STFT, the complex masking, the Wiener iterations and the
iSTFT, which is what this script verifies against demucs' own output.
"""
import json
import math
import os
import sys

import numpy as np
import torch

CKPT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/htdemucs_6s.th"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/tmp/htdemucs_6s_core.onnx"

from demucs.htdemucs import HTDemucs
from demucs.spec import spectro, ispectro


class Core(torch.nn.Module):
    """HTDemucs.forward from `x = mag` to the denormalised mask estimate."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, mix, mag):
        m = self.m
        x = mag
        B, C, Fq, T = x.shape
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = x.std(dim=(1, 2, 3), keepdim=True)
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


def load(ckpt=CKPT):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = HTDemucs(**ck["kwargs"])
    m.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    m.eval()
    return m, ck["kwargs"]


def reference_clip(sr=44100, seconds=1.5):
    """A real stereo clip: two detuned sines plus shaped noise, deterministic."""
    n = int(sr * seconds)
    t = np.arange(n) / sr
    rng = np.random.default_rng(0)
    left = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 660 * t)
    right = 0.3 * np.sin(2 * np.pi * 221 * t) + 0.1 * np.sin(2 * np.pi * 663 * t)
    noise = rng.standard_normal((2, n)).astype(np.float32) * 0.01
    x = np.stack([left, right]).astype(np.float32) + noise
    x /= np.abs(x).max() + 1e-9
    x *= 0.8
    return torch.from_numpy(x)[None]


def main():
    m, kw = load()
    core = Core(m).eval()
    seg = float(kw["segment"])
    sr = int(kw["samplerate"])
    L = int(round(seg * sr))
    print(f"segment {seg} s = {L} samples at {sr} Hz, sources {kw['sources']}")

    # a full segment is what Windows runs; 1.5 s is enough to compare the maths
    # and keeps the CPU run inside the runner's time budget
    mix = reference_clip(sr, 1.5)
    length = mix.shape[-1]
    training_length = int(round(seg * sr))
    # HTDemucs.forward pads a short input up to the training segment before it
    # builds the spectrogram, so the reference run has to do the same or the
    # transformer sees a different length and the outputs differ.
    if length < training_length:
        mix_p = torch.nn.functional.pad(mix, (0, training_length - length))
    else:
        mix_p = mix
        training_length = length
    captured = {}
    orig_mask = m._mask

    def capture(z, x):
        captured["x"] = x.detach().clone()
        return orig_mask(z, x)

    m._mask = capture
    with torch.no_grad():
        y_ref = m(mix)[..., :length]
    m._mask = orig_mask
    x_fwd = captured.pop("x")

    core = Core(m).eval()
    with torch.no_grad():
        z = m._spec(mix_p)
        mag = m._magnitude(z)
        x_core = core(mix_p, mag)
    md_core = float((x_core - x_fwd).abs().max())
    print(f"core vs forward mask maxdiff {md_core:.3e}  shape {tuple(x_core.shape)}")
    assert md_core == 0.0, md_core

    class Export(torch.nn.Module):
        def __init__(self, c):
            super().__init__()
            self.c = c

        def forward(self, mix, mag):
            return self.c(mix, mag)

    e = Export(core).eval()
    torch.onnx.export(
        e, (mix_p, mag), OUT,
        input_names=["mix", "mag"], output_names=["mask"],
        # static shapes on purpose: the segment is fixed at 7.8 s, and a dynamic
        # axis here made onnxruntime disagree with torch by 3.3e-2 on the mask
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    size = os.path.getsize(OUT)
    print(f"onnx {OUT} {size:,} bytes")

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(OUT, so, providers=["CPUExecutionProvider"])
    mask_onnx = sess.run(None, {"mix": mix_p.numpy(), "mag": mag.numpy()})[0]
    md = float(np.abs(mask_onnx - x_core.numpy()).max())
    print(f"onnx vs torch mask maxdiff {md:.3e}")
    assert md < 1e-4, md

    # the whole model, with the ONNX mask fed into demucs' own masking and iSTFT
    def inject(z, x):
        return orig_mask(z, torch.from_numpy(mask_onnx))

    m._mask = inject
    with torch.no_grad():
        y_onnx = m(mix)[..., :length]
    m._mask = orig_mask
    a = y_ref.numpy().ravel().astype(np.float64)
    b = y_onnx.numpy().ravel().astype(np.float64)
    maxdiff = float(np.abs(a - b).max())
    corr = float(np.corrcoef(a, b)[0, 1])
    ratio = float(np.sqrt((b ** 2).mean() / (a ** 2).mean()))
    print(f"onnx pipeline vs demucs: maxdiff {maxdiff:.3e} corr {corr:.9f} ratio {ratio:.9f}")
    assert corr > 0.999999, corr

    with open("/tmp/demucs_report.txt", "w") as f:
        f.write(json.dumps({
            "segment_seconds": seg, "segment_samples": L, "samplerate": sr,
            "sources": kw["sources"], "shift": 1,
            "params": sum(p.numel() for p in m.parameters()),
            "onnx_bytes": size,
            "core_mask_maxdiff": md_core,
            "onnx_pipeline_maxdiff": maxdiff, "onnx_pipeline_corr": corr, "onnx_pipeline_ratio": ratio,
            "onnx_mask_maxdiff": md,
            "inputs": {"mix": list(mix_p.shape), "mag": list(mag.shape)},
            "output": {"mask": list(x_core.shape)},
        }, indent=2))
    print("wrote /tmp/demucs_report.txt")


main()
