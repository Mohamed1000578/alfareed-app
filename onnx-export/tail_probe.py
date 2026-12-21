#!/usr/bin/env python3
"""Does the tail of a file lose its audio when the last window is only partly filled?

Two runs of the same signal: the plain chunking (last window padded with zeros) and the same
chunking with the last window aligned to the end of the file, so it is full. Per-second output
rms for both, and the ratio in the last second. Backend is either the model itself (torch, the
Windows path) or an exported graph (onnxruntime, the Android path).
"""
import argparse
import struct

import numpy as np


def read_wav(path):
    d = open(path, "rb").read()
    i, ch, sr, bits, data = 12, 2, 44100, 16, b""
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
    return a.reshape(-1, ch).T, sr


def positions(total, window, overlap, align_end):
    step = window - overlap
    pos, out = 0, []
    while True:
        out.append(pos)
        if pos + window >= total:
            break
        pos += step
    if align_end and total > window:
        out[-1] = total - window
    return out


def aggregate(process, x, window, overlap, align_end):
    ch, total = x.shape
    acc = np.zeros((ch, total), dtype=np.float64)
    cnt = np.zeros(total, dtype=np.int32)
    pos_list = positions(total, window, overlap, align_end)
    for pos in pos_list:
        seg = np.zeros((1, ch, window), dtype=np.float32)
        take = min(window, total - pos)
        seg[0, :, :take] = x[:, pos:pos + take]
        y = process(seg)
        end = min(pos + window, total)
        acc[:, pos:end] += y[:, :end - pos]
        cnt[pos:end] += 1
    return acc / np.maximum(cnt, 1)[None, :], pos_list


def per_second(x, sr):
    out = []
    for s in range(0, x.shape[1], sr):
        seg = x[:, s:s + sr]
        out.append(float(np.sqrt((seg.astype(np.float64) ** 2).mean())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["torch", "ort"], required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--seconds", type=float, required=True)
    ap.add_argument("--window", type=int, required=True)
    ap.add_argument("--overlap", type=int, required=True)
    ap.add_argument("--onnx", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--config", default="")
    ap.add_argument("--roll-seconds", type=float, default=0.0,
                    help="rotate the mixture before tiling, so the vocal part lands where the "
                         "tail window covers it")
    ap.add_argument("--tag", default="TAIL")
    a = ap.parse_args()

    mix, sr = read_wav(a.input)
    if a.roll_seconds:
        mix = np.roll(mix, -int(round(a.roll_seconds * sr)), axis=1)
    total = int(round(a.seconds * sr))
    reps = int(np.ceil(total / mix.shape[1]))
    x = np.tile(mix, (1, reps))[:, :total].astype(np.float32)
    print("%s SIGNAL seconds=%.2f frames=%d window=%d overlap=%d step=%d"
          % (a.tag, a.seconds, total, a.window, a.overlap, a.window - a.overlap), flush=True)

    if a.backend == "ort":
        import onnxruntime as ort
        sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])

        def process(seg):
            y = sess.run(None, {sess.get_inputs()[0].name: seg})[0]
            return y.reshape(1, -1) if y.ndim <= 2 else y[0, 0]
    else:
        import inspect
        import sys

        import torch
        from export_onnx import ensure_msst, load_yaml

        msst = ensure_msst("")
        sys.path.insert(0, msst)
        from models.bs_roformer.bs_roformer import BSRoformer

        cfg = load_yaml(a.config)
        mc = dict(cfg["model"])
        mc["flash_attn"] = False
        sig = set(inspect.signature(BSRoformer.__init__).parameters)
        mc = {k: v for k, v in mc.items() if k in sig}
        model = BSRoformer(**mc).eval().float()
        model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True), strict=False)

        def process(seg):
            with torch.no_grad():
                y = model(torch.from_numpy(seg))
            y = y[0] if isinstance(y, (list, tuple)) else y
            y = y.numpy()
            return y[0, 0] if y.ndim == 4 else y[0]

    plain, pos_plain = aggregate(process, x, a.window, a.overlap, False)
    aligned, pos_aligned = aggregate(process, x, a.window, a.overlap, True)
    print("%s POSITIONS plain=%s aligned=%s" % (a.tag, pos_plain, pos_aligned), flush=True)

    ins = per_second(x, sr)
    ps = per_second(plain, sr)
    als = per_second(aligned, sr)
    for i in range(len(ins)):
        print("%s SEC %02d in=%.6e plain=%.6e aligned=%.6e ratio=%.3f"
              % (a.tag, i, ins[i], ps[i], als[i], (ps[i] / als[i]) if als[i] > 0 else float("nan")),
              flush=True)
    print("%s TOTAL plain_rms=%.6e aligned_rms=%.6e" %
          (a.tag, float(np.sqrt((plain ** 2).mean())), float(np.sqrt((aligned ** 2).mean()))), flush=True)


main()
