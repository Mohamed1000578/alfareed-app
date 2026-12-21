#!/usr/bin/env python3
"""Why does band_split turn an 86 dB input difference into a 14 dB output difference?

Two questions, answered with numbers:
  - which frequency bins carry the conv-vs-torch STFT difference, and how big is it per bin;
  - how much gain each band's MLP has, so it is clear whether band_split is amplifying noise
    or whether the inputs differ in a way that matters.
"""
import argparse
import math
import struct
import sys

import numpy as np
import torch


def read_wav(path, length):
    d = open(path, "rb").read()
    i, ch, data = 12, 2, b""
    while i < len(d) - 8:
        cid = d[i:i + 4]
        sz = struct.unpack("<I", d[i + 4:i + 8])[0]
        if cid == b"fmt ":
            tag, ch, sr, _br, _ba, bits = struct.unpack("<HHIIHH", d[i + 8:i + 24])
        elif cid == b"data":
            data = d[i + 8:i + 8 + sz]
            break
        i += 8 + sz + (sz & 1)
    a = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    x = a.reshape(-1, ch).T[:, :length]
    if x.shape[1] < length:
        x = np.pad(x, ((0, 0), (0, length - x.shape[1])))
    return torch.from_numpy(x)[None]


def snr(a, b):
    a = a.detach().double().reshape(-1).numpy()
    b = b.detach().double().reshape(-1).numpy()
    d = a - b
    return 20 * math.log10(float(np.sqrt((a ** 2).mean())) / max(float(np.sqrt((d ** 2).mean())), 1e-20))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--length", type=int, default=88200)
    a = ap.parse_args()

    from export_onnx import ensure_msst, load_yaml
    msst = ensure_msst("")
    sys.path.insert(0, msst)
    from models.bs_roformer.bs_roformer import BSRoformer
    import inspect

    cfg = load_yaml(a.config)
    mc = dict(cfg["model"])
    mc["flash_attn"] = False
    sig = set(inspect.signature(BSRoformer.__init__).parameters)
    mc = {k: v for k, v in mc.items() if k in sig}
    model = BSRoformer(**mc).eval().float()
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True), strict=False)

    print("STFT_KWARGS %s" % (model.stft_kwargs,), flush=True)
    print("FLAGS stereo=%s zero_dc=%s skip_connection=%s audio_channels=%s"
          % (model.stereo, model.zero_dc, model.skip_connection, model.audio_channels), flush=True)
    di = [int(v) for v in model.band_split.dim_inputs]
    print("BAND dim_inputs=%s sum=%d" % (di, sum(di)), flush=True)

    n_fft = model.stft_kwargs["n_fft"]
    hop = model.stft_kwargs["hop_length"]
    win_len = model.stft_kwargs["win_length"]
    normalized = bool(model.stft_kwargs.get("normalized", False))
    K = n_fft // 2 + 1
    win = model.stft_window_fn()
    if win_len != n_fft:
        left = (n_fft - win_len) // 2
        win = torch.nn.functional.pad(win, (left, n_fft - win_len - left))
    idx = torch.arange(n_fft, dtype=torch.float32)
    kk = torch.arange(K, dtype=torch.float32)
    ang = (2.0 * math.pi / n_fft) * torch.outer(kk, idx)
    cos_f, sin_f = torch.cos(ang), torch.sin(ang)
    Wc = (cos_f * win.unsqueeze(0)).unsqueeze(1)
    Ws = (sin_f * win.unsqueeze(0)).unsqueeze(1)
    pad = n_fft // 2

    mix = read_wav(a.input, a.length)
    b, s, t = mix.shape
    with torch.no_grad():
        ref = torch.stft(mix.reshape(b * s, t), n_fft=n_fft, hop_length=hop, win_length=win_len,
                         window=win, center=True, normalized=normalized, return_complex=True)
    nf = ref.shape[-1]
    x = mix.reshape(b * s, t)
    xp = torch.cat([x[:, 1:pad + 1].flip(-1), x, x[:, -(pad + 1):-1].flip(-1)], dim=-1).unsqueeze(1)
    re = torch.nn.functional.conv1d(xp, Wc, stride=hop)
    im = -torch.nn.functional.conv1d(xp, Ws, stride=hop)
    if normalized:
        re = re / math.sqrt(n_fft)
        im = im / math.sqrt(n_fft)
    rre = ref.real.reshape(b * s, K, nf)
    rim = ref.imag.reshape(b * s, K, nf)
    print("SHAPE nf=%d K=%d" % (nf, K), flush=True)

    err = torch.maximum((re - rre).abs(), (im - rim).abs()).amax(dim=(0, 2))
    mag = torch.maximum(rre.abs(), rim.abs()).amax(dim=(0, 2))
    top = torch.argsort(err, descending=True)[:8].tolist()
    print("STFT worst bins by max abs error:", flush=True)
    for k in top:
        print("   bin %4d err=%.3e ref_mag=%.3e rel=%.3e" % (k, float(err[k]), float(mag[k]), float(err[k] / max(float(mag[k]), 1e-20))), flush=True)
    print("STFT median rel error across bins = %.3e" % float((err / mag.clamp(min=1e-20)).median()), flush=True)

    def pack(re_, im_):
        st = torch.stack([re_, im_], dim=-1)
        st = st.reshape(b, s, K, nf, 2).permute(0, 2, 1, 3, 4).reshape(b, K * s, nf, 2)
        return st.permute(0, 2, 1, 3).reshape(b, nf, (K * s) * 2)

    x_ref = pack(rre.reshape(b, s, K, nf), rim.reshape(b, s, K, nf))
    x_conv = pack(re.reshape(b, s, K, nf), im.reshape(b, s, K, nf))
    print("INPUT snr=%.3f dB" % snr(x_ref, x_conv), flush=True)

    with torch.no_grad():
        bs_ref = model.band_split(x_ref)
        bs_conv = model.band_split(x_conv)
    print("BAND_SPLIT snr=%.3f dB shape=%s" % (snr(bs_ref, bs_conv), tuple(bs_ref.shape)), flush=True)

    # per-band gain: how much a small input perturbation grows
    bands = model.band_split.to_features
    print("BANDS n=%d" % len(bands), flush=True)
    for i, mlp in enumerate(bands):
        w = None
        for m in mlp.modules():
            if isinstance(m, torch.nn.Linear):
                w = m.weight if w is None else torch.cat([w, m.weight], dim=0)
        if w is not None:
            print("   band %d in=%d out=%d weight_absmax=%.3f weight_fro=%.1f"
                  % (i, w.shape[1], w.shape[0], float(w.abs().max()), float(w.norm())), flush=True)

    # and the same perturbation applied to a copy, to see the gain directly
    with torch.no_grad():
        perturbed = x_ref + torch.randn_like(x_ref) * (x_ref.std() * 4.5e-5)
        bs_p = model.band_split(perturbed)
    print("BAND_SPLIT gain test: input snr=%.3f dB -> output snr=%.3f dB"
          % (snr(x_ref, perturbed), snr(bs_ref, bs_p)), flush=True)

    # does the whole model agree when it is fed the conv STFT instead of doing its own?
    with torch.no_grad():
        out_ref = model(mix)
    out_ref = out_ref[0] if isinstance(out_ref, (list, tuple)) else out_ref
    print("MODEL rms=%.6e" % float(out_ref.double().pow(2).mean().sqrt()), flush=True)


main()
