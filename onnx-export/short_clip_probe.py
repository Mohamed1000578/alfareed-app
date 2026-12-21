#!/usr/bin/env python3
"""Does the 4 s graph return audio for a 3 s clip, or does the model itself go silent?

Three inputs, one graph, one window: the first 3 s of the real mixture (vocals are present
there), the same clip zero-padded as the app pads it, and a synthetic stereo tone pair like the
instrumented test uses. If the real 3 s clip also comes back at 1e-6, the silence is the model's
answer to a short window and not the app's.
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


def run(sess, x, tag, length):
    y = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    y = y.reshape(-1)
    print("%s out_rms=%.6e out_peak=%.6f" % (tag, float(np.sqrt((y.astype(np.float64) ** 2).mean())),
                                             float(np.abs(y).max())), flush=True)
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--audio", required=True)
    a = ap.parse_args()

    import onnxruntime as ort

    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    length = int(sess.get_inputs()[0].shape[2])
    print("GRAPH window=%d samples (%.2f s)" % (length, length / 44100.0), flush=True)
    mix, sr = read_wav(a.audio)
    short = 132300

    # 1. the first 3 s of the real mixture, zero padded the way the app pads
    seg = np.zeros((1, 2, length), dtype=np.float32)
    seg[0, :, :short] = mix[:, :short]
    print("REAL3S in_rms=%.6f" % float(np.sqrt((seg.astype(np.float64) ** 2).mean())), flush=True)
    run(sess, seg, "REAL3S", length)

    # 2. the same 3 s of real mixture, tiled over the whole window, so nothing is padding
    tiled = np.zeros((1, 2, length), dtype=np.float32)
    reps = int(np.ceil(length / short))
    tiled[0] = np.tile(mix[:, :short], (1, reps))[:, :length]
    print("TILED3S in_rms=%.6f" % float(np.sqrt((tiled.astype(np.float64) ** 2).mean())), flush=True)
    run(sess, tiled, "TILED3S", length)

    # 3. a synthetic stereo tone pair, like the instrumented test
    t = np.arange(short) / 44100.0
    tone = np.zeros((1, 2, length), dtype=np.float32)
    tone[0, 0, :short] = 0.25 * np.sin(2 * np.pi * 440.0 * t)
    tone[0, 1, :short] = 0.25 * np.sin(2 * np.pi * 660.0 * t)
    print("TONE3S in_rms=%.6f" % float(np.sqrt((tone.astype(np.float64) ** 2).mean())), flush=True)
    run(sess, tone, "TONE3S", length)

    # 4. the full 4 s window of the real mixture, for the reference level
    full = np.zeros((1, 2, length), dtype=np.float32)
    take = min(length, mix.shape[1])
    full[0, :, :take] = mix[:, :take]
    print("REAL4S in_rms=%.6f" % float(np.sqrt((full.astype(np.float64) ** 2).mean())), flush=True)
    run(sess, full, "REAL4S", length)


main()
