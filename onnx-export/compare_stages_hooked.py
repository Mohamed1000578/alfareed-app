#!/usr/bin/env python3
"""Compare the ONNX forward against the model's own forward, using the model itself as truth.

Every stage tensor comes from a hook on the real module while model(mix) runs, so nothing here
depends on a re-implementation of the pipeline. The conv path is then run stage by stage and
each tensor is compared with the captured one.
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
        print("STAGE %-18s SHAPE a=%s b=%s" % (name, a.shape, b.shape), flush=True)
        return
    d = a - b
    rms = float(np.sqrt((a ** 2).mean()))
    rmsd = float(np.sqrt((d ** 2).mean()))
    snr = 20 * math.log10(rms / max(rmsd, 1e-20))
    corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    print("STAGE %-18s snr=%9.3f dB corr=%.6f maxdiff=%.3e rms_model=%.6e rms_conv=%.6e"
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
    print("STFT_KWARGS %s" % (model.stft_kwargs,), flush=True)
    print("STEREO %s ZERO_DC %s SKIP %s" % (model.stereo, model.zero_dc, model.skip_connection), flush=True)

    cap = {}

    def hook(name):
        def fn(mod, inp, out):
            cap[name] = out.detach().clone()
        return fn

    model.band_split.register_forward_hook(hook("band_split"))
    for i, blk in enumerate(model.layers):
        for j, m in enumerate(blk):
            m.register_forward_hook(hook("layer%d.%d" % (i, j)))
    model.final_norm.register_forward_hook(hook("final_norm"))
    for i, m in enumerate(model.mask_estimators):
        m.register_forward_hook(hook("mask%d" % i))

    mix = read_wav(a.input, a.length)
    b, s, t = mix.shape
    with torch.no_grad():
        out_model = model(mix)
    out_model = out_model[0] if isinstance(out_model, (list, tuple)) else out_model
    print("CAPTURED %s" % (sorted(cap.keys())[:6] + ["...", "n=%d" % len(cap)],), flush=True)
    print("MODEL out %s rms=%.6e" % (tuple(out_model.shape), float(out_model.double().pow(2).mean().sqrt())), flush=True)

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
    wgt = torch.full((K,), 2.0 / n_fft)
    wgt[0] = 1.0 / n_fft
    wgt[-1] = 1.0 / n_fft
    Wc = (cos_f * win.unsqueeze(0)).unsqueeze(1)
    Ws = (sin_f * win.unsqueeze(0)).unsqueeze(1)
    Ic = (cos_f * wgt[:, None] * win.unsqueeze(0)).unsqueeze(1)
    Is = (sin_f * wgt[:, None] * win.unsqueeze(0)).unsqueeze(1)
    W2 = (win ** 2).reshape(1, 1, n_fft)
    pad = n_fft // 2
    print("CONF n_fft=%d hop=%d win=%d K=%d normalized=%s length=%d" % (n_fft, hop, win_len, K, normalized, a.length), flush=True)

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
    cmp("stft_re", ref.real.reshape(b * s, K, nf), re)
    cmp("stft_im", ref.imag.reshape(b * s, K, nf), im)

    st = torch.stack([re.reshape(b, s, K, nf), im.reshape(b, s, K, nf)], dim=-1)
    st = st.reshape(b, s, K, nf, 2).permute(0, 2, 1, 3, 4).reshape(b, K * s, nf, 2)
    x_in = st.permute(0, 2, 1, 3).reshape(b, nf, (K * s) * 2)

    with torch.no_grad():
        bs = model.band_split(x_in)
    cmp("band_split", cap["band_split"], bs)

    cur = bs
    store = [None] * len(model.layers)
    for i, blk in enumerate(model.layers):
        if len(blk) == 3:
            linear_transformer, time_transformer, freq_transformer = blk
            cur, ft_ps = pack([cur], "b * d")
            cur = linear_transformer(cur)
            cur, = unpack(cur, ft_ps, "b * d")
            cmp("layer%d.0" % i, cap["layer%d.0" % i], cur)
        else:
            time_transformer, freq_transformer = blk
        if model.skip_connection:
            for j in range(i):
                cur = cur + store[j]
        cur = rearrange(cur, "b t f d -> b f t d")
        cur, ps = pack([cur], "* t d")
        cur = time_transformer(cur)
        cur, = unpack(cur, ps, "* t d")
        cmp("layer%d.time" % i, cap["layer%d.%d" % (i, len(blk) - 2)], cur)
        cur = rearrange(cur, "b f t d -> b t f d")
        cur, ps = pack([cur], "* f d")
        cur = freq_transformer(cur)
        cur, = unpack(cur, ps, "* f d")
        if model.skip_connection:
            store[i] = cur
        cmp("layer%d.freq" % i, cap["layer%d.%d" % (i, len(blk) - 1)], cur)

    with torch.no_grad():
        fn = model.final_norm(cur)
    cmp("final_norm", cap["final_norm"], fn)

    with torch.no_grad():
        m0 = model.mask_estimators[0](fn)
    cmp("mask0", cap["mask0"], m0)

    print("DONE stages compared", flush=True)


main()
