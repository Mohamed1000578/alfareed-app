#!/usr/bin/env python3
"""Run an exported separation graph through onnxruntime with the app's own chunking.

chunk 220,500 / overlap 44,077 (step 176,423), batch 1, plain average, float32 stereo
output. The point is a desktop number for the same graph the device runs, so the device's
rms can be compared with something that did not come from the device.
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
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--chunk", type=int, default=220500, help="0 reads the length from the graph input")
    ap.add_argument("--overlap", type=int, default=44077, help="-1 means 20 percent of the chunk")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="ORT")
    a = ap.parse_args()

    import onnxruntime as ort
    print("%s onnxruntime=%s" % (a.tag, ort.__version__), flush=True)
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    sess = ort.InferenceSession(a.onnx, so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    out_meta = sess.get_outputs()[0]
    print("%s graph=%s input=%s%s output=%s%s"
          % (a.tag, a.onnx, inp.name, tuple(inp.shape), out_meta.name, tuple(out_meta.shape)), flush=True)

    chunk = a.chunk
    if chunk <= 0:
        dims = inp.shape
        chunk = int(dims[2]) if len(dims) == 3 else int(dims[3])
    overlap = a.overlap if a.overlap >= 0 else int(round(chunk * 0.2))
    print("%s PLAN chunk=%d overlap=%d step=%d" % (a.tag, chunk, overlap, chunk - overlap), flush=True)

    mix, sr = read_wav(a.input)
    ch, total = mix.shape
    print("%s INPUT channels=%d rate=%d frames=%d samples_total=%d (%.2f s)"
          % (a.tag, ch, sr, total, ch * total, total / sr), flush=True)

    step = chunk - overlap
    acc = np.zeros((ch, total), dtype=np.float64)
    cnt = np.zeros(total, dtype=np.int32)
    pos = 0
    chunks = 0
    while True:
        seg = np.zeros((1, ch, chunk), dtype=np.float32)
        take = min(chunk, total - pos)
        seg[0, :, :take] = mix[:, pos:pos + take]
        y = sess.run(None, {inp.name: seg})[0]
        if y.ndim == 4:
            y = y[0, 0]
        elif y.ndim == 3:
            y = y[0]
        end = min(pos + chunk, total)
        acc[:, pos:end] += y[:, :end - pos]
        cnt[pos:end] += 1
        chunks += 1
        print("%s CHUNK %d pos=%d take=%d rms=%.6e peak=%.6f"
              % (a.tag, chunks, pos, take,
                 float(np.sqrt((y[:, :end - pos].astype(np.float64) ** 2).mean())),
                 float(np.abs(y[:, :end - pos]).max())), flush=True)
        if pos + chunk >= total:
            break
        pos += step

    out = (acc / np.maximum(cnt, 1)[None, :]).astype(np.float32)
    write_wav_f32(a.output, out, sr)
    data = open(a.output, "rb").read()
    print("%s OUTPUT %s bytes=%d chunks=%d sha256=%s"
          % (a.tag, a.output, len(data), chunks, hashlib.sha256(data).hexdigest()), flush=True)
    print("%s RESULT rms=%.6e peak=%.6f frames=%d"
          % (a.tag, float(np.sqrt((out.astype(np.float64) ** 2).mean())),
             float(np.abs(out).max()), out.shape[1]), flush=True)
    for c in range(ch):
        print("%s CHANNEL %d rms=%.6e peak=%.6f"
              % (a.tag, c, float(np.sqrt((out[c].astype(np.float64) ** 2).mean())),
                 float(np.abs(out[c]).max())), flush=True)


main()
