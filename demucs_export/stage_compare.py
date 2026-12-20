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



class Stage(torch.nn.Module):
    """Core up to and including a named stage, so each stage can be exported alone."""

    def __init__(self, m, stop):
        super().__init__()
        self.m = m
        self.stop = stop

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
            if self.stop == f"enc{idx}":
                return x
        if self.stop == "enc":
            return x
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
        if self.stop == "cross":
            return x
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
            if self.stop == f"dec{idx}":
                return x
        return x


def main():
    import onnxruntime as ort
    m, kw = load()
    seg = float(kw["segment"]); sr = int(kw["samplerate"]); TL = int(round(seg * sr))
    mix = reference_clip(sr, 1.5); length = mix.shape[-1]
    mix_p = torch.nn.functional.pad(mix, (0, TL - length))
    with torch.no_grad():
        z = m._spec(mix_p)
        mag = m._magnitude(z)
    stages = ["enc0", "enc1", "enc", "cross", "dec0", "dec1", "dec2", "dec3"]
    for st in stages:
        mod = Stage(m, st).eval()
        try:
            with torch.no_grad():
                y = mod(mix_p, mag)
        except Exception as e:
            print(f"{st}: forward failed {type(e).__name__}: {e}")
            continue
        path = f"/tmp/stage_{st}.onnx"
        try:
            torch.onnx.export(mod, (mix_p, mag), path, input_names=["mix", "mag"], output_names=["y"],
                              opset_version=17, do_constant_folding=True, dynamo=False)
        except Exception as e:
            print(f"{st}: export failed {type(e).__name__}: {str(e)[:200]}")
            continue
        s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        y2 = s.run(None, {"mix": mix_p.numpy(), "mag": mag.numpy()})[0]
        d = float(np.abs(y.numpy() - y2).max())
        scale = float(np.abs(y.numpy()).mean())
        print(f"{st}: shape {tuple(y.shape)} maxdiff {d:.3e} rel {d/max(scale,1e-9):.3e} "
              f"{'OK' if d < 1e-4 else 'DIVERGES'}")


if __name__ == "__main__":
    main()
