#!/usr/bin/env python3
"""Where does the ONNX forward stop matching the model's own forward?

Both paths are re-implemented here with the same building blocks the export uses, stage by
stage, and each stage is compared against the torch-native one (torch.stft / torch.istft).
The first stage whose correlation drops is the one to fix.
"""
import argparse
import math
import struct
import sys

import numpy as np
import torch
from einops import pack, rearrange, unpack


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


def cmp(name, a, b):
    a = a.detach().double().reshape(-1).numpy()
    b = b.detach().double().reshape(-1).numpy()
    if a.shape != b.shape:
        print("STAGE %-22s SHAPE a=%s b=%s" % (name, a.shape, b.shape), flush=True)
        return
    d = a - b
    rms = float(np.sqrt((a ** 2).mean()))
    rmsd = float(np.sqrt((d ** 2).mean()))
    snr = 20 * math.log10(rms / max(rmsd, 1e-20))
    corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    print("STAGE %-22s snr=%9.3f dB corr=%.6f maxdiff=%.3e rms_a=%.6e rms_b=%.6e"
          % (name, snr, corr, float(np.abs(d).max()), rms, float(np.sqrt((b ** 2).mean()))), flush=True)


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
    cos_f, sin_f = torch.cos(ang), torch.sin(ang)
    wgt = torch.full((K,), 2.0 / n_fft)
    wgt[0] = 1.0 / n_fft
    wgt[-1] = 1.0 / n_fft
    Wc = (cos_f * win.unsqueeze(0)).unsqueeze(1)
    Ws = (sin_f * win.unsqueeze(0)).unsqueeze(1)
    Ic = (cos_f * wgt[:, None] * win.unsqueeze(0)).unsqueeze(1)
    Is = (sin_f * wgt[:, None] * win.unsqueeze(0)).unsqueeze(1)
    W2 = (win ** 2).reshape(1, 1, n_fft)
    pad = n_fft // 2
    print("CONF n_fft=%d hop=%d win=%d K=%d length=%d" % (n_fft, hop, win_len, K, a.length), flush=True)

    mix = read_wav(a.input, a.length)          # (1, 2, length)
    b, s, t = mix.shape

    # ---- torch-native reference path
    with torch.no_grad():
        ref_stft = torch.stft(mix.reshape(b * s, t), n_fft=n_fft, hop_length=hop,
                              win_length=win_len, window=win, center=True,
                              return_complex=True)          # (b*s, K, nf)
        nf = ref_stft.shape[-1]
        re_ref = ref_stft.real.reshape(b, s, K, nf)
        im_ref = ref_stft.imag.reshape(b, s, K, nf)

    # ---- conv-based path (what the export does)
    x = mix.reshape(b * s, t)
    left = x[:, 1:pad + 1].flip(-1)
    right = x[:, -(pad + 1):-1].flip(-1)
    xp = torch.cat([left, x, right], dim=-1).unsqueeze(1)
    re = torch.nn.functional.conv1d(xp, Wc, stride=hop)
    im = -torch.nn.functional.conv1d(xp, Ws, stride=hop)
    print("SHAPE conv nf=%d torch nf=%d" % (re.shape[-1], nf), flush=True)
    cmp("stft_re", re_ref.reshape(b * s, K, nf), re)
    cmp("stft_im", im_ref.reshape(b * s, K, nf), im)

    # ---- packing to the model input
    def pack_input(re_, im_):
        st = torch.stack([re_, im_], dim=-1)                    # (b*s, K, nf, 2)
        st = st.reshape(b, s, K, nf, 2).permute(0, 2, 1, 3, 4).reshape(b, K * s, nf, 2)
        return st, st.permute(0, 2, 1, 3).reshape(b, nf, (K * s) * 2)

    st_ref, x_ref = pack_input(re_ref, im_ref)
    st_conv, x_conv = pack_input(re.reshape(b, s, K, nf), im.reshape(b, s, K, nf))
    cmp("packed_input", x_ref, x_conv)

    with torch.no_grad():
        bs_ref = model.band_split(x_ref)
        bs_conv = model.band_split(x_conv)
    cmp("band_split", bs_ref, bs_conv)

    def run_layers(xin):
        out = xin
        for i, block in enumerate(model.layers):
            if len(block) == 3:
                linear_transformer, time_transformer, freq_transformer = block
                out, ft_ps = pack([out], "b * d")
                out = linear_transformer(out)
                out, = unpack(out, ft_ps, "b * d")
            else:
                time_transformer, freq_transformer = block
            out = rearrange(out, "b t f d -> b f t d")
            out, ps = pack([out], "* t d")
            out = time_transformer(out)
            out, = unpack(out, ps, "* t d")
            out = rearrange(out, "b f t d -> b t f d")
            out, ps = pack([out], "* f d")
            out = freq_transformer(out)
            out, = unpack(out, ps, "* f d")
        return out

    with torch.no_grad():
        y_ref = run_layers(bs_ref)
        y_conv = run_layers(bs_conv)
    cmp("layers", y_ref, y_conv)

    with torch.no_grad():
        fn_ref = model.final_norm(y_ref)
        fn_conv = model.final_norm(y_conv)
    cmp("final_norm", fn_ref, fn_conv)

    with torch.no_grad():
        m_ref = torch.stack([f(fn_ref) for f in model.mask_estimators], dim=1)
        m_conv = torch.stack([f(fn_conv) for f in model.mask_estimators], dim=1)
    cmp("mask", m_ref, m_conv)

    n = m_ref.shape[1]
    mask_ref = rearrange(m_ref, "b n t (f c) -> b n f t c", c=2)
    mask_conv = rearrange(m_conv, "b n t (f c) -> b n f t c", c=2)
    sr = rearrange(st_ref, "b f t c -> b 1 f t c")

    def istft_path(mask, stft):
        o_re = stft[..., 0] * mask[..., 0] - stft[..., 1] * mask[..., 1]
        o_im = stft[..., 0] * mask[..., 1] + stft[..., 1] * mask[..., 0]
        if model.zero_dc:
            o_re = torch.cat([torch.zeros_like(o_re[:, :, :1, :]), o_re[:, :, 1:, :]], dim=2)
            o_im = torch.cat([torch.zeros_like(o_im[:, :, :1, :]), o_im[:, :, 1:, :]], dim=2)
        return o_re, o_im

    o_re, o_im = istft_path(mask_ref, sr)
    print("SHAPE out_re %s" % (tuple(o_re.shape),), flush=True)

    # torch-native inverse on the same masked spectrum
    flat = torch.complex(o_re.reshape(b * n * s, K, nf), o_im.reshape(b * n * s, K, nf))
    with torch.no_grad():
        sig_ref = torch.istft(flat, n_fft=n_fft, hop_length=hop, win_length=win_len,
                              window=win, center=True, length=t)
    sig_conv = (torch.nn.functional.conv_transpose1d(
        o_re.reshape(b * n * s, K, nf), Ic, stride=hop)
        - torch.nn.functional.conv_transpose1d(o_im.reshape(b * n * s, K, nf), Is, stride=hop))
    env = torch.nn.functional.conv_transpose1d(torch.ones(1, 1, nf), W2, stride=hop)
    sig_conv = (sig_conv / env.clamp(min=1e-8))[:, 0, pad:pad + t]
    cmp("istft", sig_ref.reshape(-1), sig_conv.reshape(-1))

    # and the real model, for the record
    with torch.no_grad():
        out = model(mix)
    out = out[0] if isinstance(out, (list, tuple)) else out
    print("MODEL out %s rms=%.6e" % (tuple(out.shape), float(out.double().pow(2).mean().sqrt())), flush=True)
    print("CONV  out %s rms=%.6e" % (tuple(sig_conv.shape), float(sig_conv.double().pow(2).mean().sqrt())), flush=True)
    cmp("final_vs_model", out.reshape(-1), sig_conv.reshape(-1))


main()
