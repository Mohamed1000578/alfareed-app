#!/usr/bin/env python3
"""Measure the STFT the exported graph actually computes, against a float64 DFT.

The two Conv nodes of the ONNX forward are cut out into their own small model, so the number
belongs to the file that will ship rather than to a re-implementation of it.
"""
import argparse
import struct

import numpy as np
import onnx
import onnx.utils
import onnxruntime as ort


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--audio", default="mix.wav")
    a = ap.parse_args()

    m = onnx.load(a.onnx, load_external_data=False)
    convs = [n for n in m.graph.node if n.op_type == "Conv" and "stft" not in n.name]
    if len(convs) < 2:
        raise SystemExit("expected the two STFT convs, found %d" % len(convs))
    re_out = convs[0].output[0]
    # the imaginary part is the negative of its convolution, so the tap is the Neg node's
    # output, not the Conv's
    im_out = convs[1].output[0]
    for n in m.graph.node:
        if n.op_type == "Neg" and n.input[0] == im_out:
            im_out = n.output[0]
            break
    onnx.utils.extract_model(a.onnx, "/tmp/stft_sub.onnx", ["mix"], [re_out, im_out])

    mix = read_wav(a.audio)
    x = mix[:, :220500]
    sess = ort.InferenceSession("/tmp/stft_sub.onnx", providers=["CPUExecutionProvider"])
    re, im = sess.run(None, {"mix": x[None]})

    n_fft, hop = 2048, 512
    win = np.hanning(n_fft + 1)[:n_fft]
    pad = n_fft // 2
    xp = np.concatenate([x[0][1:pad + 1][::-1], x[0], x[0][-(pad + 1):-1][::-1]])
    nf = (len(xp) - n_fft) // hop + 1
    frames = np.stack([xp[j * hop:j * hop + n_fft] for j in range(nf)])
    ref = np.fft.rfft(frames * win, axis=-1)
    for c in range(re.shape[0]):
        got = re[c].T + 1j * im[c].T
        e = np.sum(np.abs(got - ref) ** 2)
        s = np.sum(np.abs(ref) ** 2)
        print("GRAPH_STFT channel=%d snr=%.2f dB maxdiff=%.3e frames=%d"
              % (c, 10 * np.log10(s / e), np.abs(got - ref).max(), nf), flush=True)


main()
