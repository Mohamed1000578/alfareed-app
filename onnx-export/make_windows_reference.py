#!/usr/bin/env python3
"""The Windows reference: the model's own forward, chunked the way the Windows build does.

chunk 881,559 samples, overlap 44,077 (step 837,482), batch 1, cpu, float32, one output
("vocals"). Aggregation is the plain average the Windows code uses: a running sum and a
counter, the tail chunk zero-padded, and the counter dividing those samples like any other.
"""
import argparse
import hashlib
import struct
import sys

import numpy as np


def read_wav(path):
    d = open(path, "rb").read()
    i, ch, sr, bits, data = 12, 2, 44100, 16, b""
    while i < len(d) - 8:
        cid = d[i:i + 4]
        sz = struct.unpack("<I", d[i + 4:i + 8])[0]
        if cid == b"fmt ":
            tag, ch, sr, _br, _ba, bits = struct.unpack("<HHIIHH", d[i + 8:i + 24])
            if tag != 1 or bits != 16:
                raise SystemExit("expected 16-bit PCM, got tag=%d bits=%d" % (tag, bits))
        elif cid == b"data":
            data = d[i + 8:i + 8 + sz]
            break
        i += 8 + sz + (sz & 1)
    a = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    return a.reshape(-1, ch).T, sr


def write_wav_f32(path, x, sr=44100):
    ch, n = x.shape
    body = x.T.astype("<f4").tobytes()
    hdr = b"RIFF" + struct.pack("<I", 36 + len(body)) + b"WAVE"
    hdr += b"fmt " + struct.pack("<IHHIIHH", 16, 3, ch, sr, sr * ch * 4, ch * 4, 32)
    hdr += b"data" + struct.pack("<I", len(body))
    open(path, "wb").write(hdr + body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--chunk", type=int, default=881559)
    ap.add_argument("--overlap", type=int, default=44077)
    ap.add_argument("--msst-dir", default="")
    a = ap.parse_args()

    import torch
    from export_onnx import ensure_msst, load_yaml

    msst = ensure_msst(a.msst_dir)
    sys.path.insert(0, msst)
    from models.bs_roformer.bs_roformer import BSRoformer
    import inspect

    cfg = load_yaml(a.config)
    mc = dict(cfg["model"])
    mc["flash_attn"] = False
    sig = set(inspect.signature(BSRoformer.__init__).parameters)
    mc = {k: v for k, v in mc.items() if k in sig}
    model = BSRoformer(**mc).eval().float()
    state = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=False)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    mix, sr = read_wav(a.input)
    ch, total = mix.shape
    print("INPUT %s channels=%d rate=%d samples=%d (%.2f s)"
          % (a.input, ch, sr, total, total / sr), flush=True)

    step = a.chunk - a.overlap
    acc = np.zeros((1, ch, total), dtype=np.float64)
    cnt = np.zeros(total, dtype=np.int32)
    x = torch.from_numpy(mix)[None]
    pos = 0
    chunks = 0
    while True:
        seg = np.zeros((1, ch, a.chunk), dtype=np.float32)
        take = min(a.chunk, total - pos)
        seg[0, :, :take] = mix[:, pos:pos + take]
        with torch.no_grad():
            out = model(torch.from_numpy(seg))
        if isinstance(out, (list, tuple)):
            out = out[0]
        out = out.numpy()
        if out.ndim == 4:      # (batch, stems, channels, samples)
            out = out[0, 0]
        elif out.ndim == 3:
            out = out[0]
        end = min(pos + a.chunk, total)
        acc[0, :, pos:end] += out[:, :end - pos]
        cnt[pos:end] += 1
        chunks += 1
        print("CHUNK %d pos=%d take=%d rms=%.6e peak=%.6f L_rms=%.6e R_rms=%.6e"
              % (chunks, pos, take,
                 float(np.sqrt((out[:, :end - pos].astype(np.float64) ** 2).mean())),
                 float(np.abs(out[:, :end - pos]).max()),
                 float(np.sqrt((out[0, :end - pos].astype(np.float64) ** 2).mean())),
                 float(np.sqrt((out[1, :end - pos].astype(np.float64) ** 2).mean()))), flush=True)
        if pos + a.chunk >= total:
            break
        pos += step

    out = (acc[0] / np.maximum(cnt, 1)[None, :]).astype(np.float32)
    write_wav_f32(a.output, out, sr)
    data = open(a.output, "rb").read()
    print("OUTPUT %s bytes=%d chunks=%d sha256=%s"
          % (a.output, len(data), chunks, hashlib.sha256(data).hexdigest()), flush=True)
    print("OUTPUT rms=%.6e peak=%.6f L_rms=%.6e R_rms=%.6e" % (
        float(np.sqrt((out.astype(np.float64) ** 2).mean())), float(np.abs(out).max()),
        float(np.sqrt((out[0].astype(np.float64) ** 2).mean())),
        float(np.sqrt((out[1].astype(np.float64) ** 2).mean()))), flush=True)


main()
