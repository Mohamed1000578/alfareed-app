#!/usr/bin/env python3
"""One graph, one inference, one number: SNR against a saved torch reference.

Runs in its own process so the memory peak belongs to onnxruntime alone. Session options are
the experiment: the default arena keeps freed blocks, which is the first suspect for a 20 s
graph that needs more memory than the samples it holds.
"""
import argparse
import resource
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
    return a.reshape(-1, ch).T


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--arena", choices=["on", "off"], default="on")
    ap.add_argument("--mem-pattern", choices=["on", "off"], default="on")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", default="ORT")
    a = ap.parse_args()

    import onnxruntime as ort
    ref = np.load(a.ref).astype(np.float64)
    length = ref.shape[-1]
    mix = read_wav(a.audio)
    x = np.zeros((1, mix.shape[0], length), dtype=np.float32)
    take = min(length, mix.shape[1])
    x[0, :, :take] = mix[:, :take]
    print("%s ref=%s length=%d input=%s audio_frames=%d" % (a.tag, a.ref, length, x.shape, mix.shape[1]), flush=True)

    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.enable_cpu_mem_arena = (a.arena == "on")
    so.enable_mem_pattern = (a.mem_pattern == "on")
    if a.arena == "off":
        so.add_session_config_entry("memory.enable_memory_arena_shrinkage", "cpu:0")
    sess = ort.InferenceSession(a.onnx, so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    print("%s session ready arena=%s mem_pattern=%s peak_mb=%.0f" % (a.tag, a.arena, a.mem_pattern, peak_mb()), flush=True)

    import time
    t0 = time.time()
    y = sess.run(None, {name: x})[0].astype(np.float64)
    infer = time.time() - t0
    r = ref.ravel()
    o = y.ravel()
    d = r - o
    rms = float(np.sqrt((r ** 2).mean()))
    rmsd = float(np.sqrt((d ** 2).mean()))
    snr = float(20 * np.log10(rms / max(rmsd, 1e-20)))
    corr = float(np.corrcoef(r, o)[0, 1])
    print("%s RESULT snr=%.3f dB maxdiff=%.3e corr=%.12f rms_ref=%.6e rms_onnx=%.6e peak_mb=%.0f seconds=%.1f"
          % (a.tag, snr, float(np.abs(d).max()), corr, rms, float(np.sqrt((o ** 2).mean())), peak_mb(), infer), flush=True)
    if snr < 55.0:
        print("%s BELOW THE 55 dB GATE" % a.tag, flush=True)


main()
