#!/usr/bin/env python3
"""Measure the STFT's own accuracy in onnxruntime, one construction at a time.

Same kernels, same frames, same signal: the only thing that changes between the variants is
how the 2048-tap dot product is laid out for the runtime.  The reference is the same windowed
frames transformed in float64.
"""
import argparse
import struct

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

N = 2048
H = 512
K = N // 2 + 1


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


def snr(a, b):
    return 10 * np.log10(np.sum(np.abs(b) ** 2) / np.sum(np.abs(a - b) ** 2))


def build(kind, Wc, Ws, nb, nf, dtype):
    """Graph: padded signal (1,1,Lp) -> re (nf,K), im (nf,K)."""
    Lp = nb * 512
    nodes, inits = [], []
    inp = helper.make_tensor_value_info("xp", TensorProto.FLOAT, [1, 1, Lp])
    out_re = helper.make_tensor_value_info("re", TensorProto.FLOAT, [nf, K])
    out_im = helper.make_tensor_value_info("im", TensorProto.FLOAT, [nf, K])
    npt = TensorProto.DOUBLE if dtype == np.float64 else TensorProto.FLOAT

    def emit(tag, mat, sgn):
        """one complex part; mat is (K, 2048)"""
        w = mat.astype(dtype)
        if kind == "conv":
            inits.append(numpy_helper.from_array(w.reshape(K, 1, N), "w" + tag))
            nodes.append(helper.make_node("Conv", ["xp", "w" + tag], ["c" + tag],
                                          strides=[H], kernel_shape=[N]))
            nodes.append(helper.make_node("Transpose", ["c" + tag], [tag + "_t"], perm=[0, 2, 1]))
            nodes.append(helper.make_node("Reshape", [tag + "_t", "shape_nfK"], [tag + "_r"]))
            return tag + "_r"
        if kind == "conv4":
            parts = []
            for q in range(4):
                inits.append(numpy_helper.from_array(w[:, q * 512:(q + 1) * 512].reshape(K, 1, 512),
                                                     "w%s%d" % (tag, q)))
                nodes.append(helper.make_node("Conv", ["xp", "w%s%d" % (tag, q)], ["c%s%d" % (tag, q)],
                                              strides=[H], kernel_shape=[512]))
                nodes.append(helper.make_node("Transpose", ["c%s%d" % (tag, q)], ["t%s%d" % (tag, q)], perm=[0, 2, 1]))
                nodes.append(helper.make_node("Slice", ["t%s%d" % (tag, q), "st%d" % q, "en%d" % q, "ax01"],
                                              ["s%s%d" % (tag, q)]))
                parts.append("s%s%d" % (tag, q))
            nodes.append(helper.make_node("Sum", parts, [tag + "_r"]))
            return tag + "_r"
        # block matmul
        src = "xp"
        if kind == "mm4d":
            nodes.append(helper.make_node("Cast", ["xp"], ["xp64"], to=TensorProto.DOUBLE))
            src = "xp64"
        nodes.append(helper.make_node("Reshape", [src, "shape_nb512"], ["B" + tag]))
        parts = []
        for q in range(4):
            inits.append(numpy_helper.from_array(w[:, q * 512:(q + 1) * 512].T.astype(dtype), "w%s%d" % (tag, q)))
            nodes.append(helper.make_node("MatMul", ["B" + tag, "w%s%d" % (tag, q)], ["m%s%d" % (tag, q)]))
            nodes.append(helper.make_node("Slice", ["m%s%d" % (tag, q), "st%d" % q, "en%d" % q, "ax01"],
                                          ["s%s%d" % (tag, q)]))
            parts.append("s%s%d" % (tag, q))
        nodes.append(helper.make_node("Sum", parts, [tag + "_s"]))
        if kind == "mm4d":
            nodes.append(helper.make_node("Cast", [tag + "_s"], [tag + "_r"], to=TensorProto.FLOAT))
            return tag + "_r"
        return tag + "_s"

    re = emit("re", Wc, 1.0)
    im = emit("im", -Ws, -1.0)
    inits.append(numpy_helper.from_array(np.array([nb, 512], dtype=np.int64), "shape_nb512"))
    inits.append(numpy_helper.from_array(np.array([nf, K], dtype=np.int64), "shape_nfK"))
    inits.append(numpy_helper.from_array(np.array([0, 1], dtype=np.int64), "ax01"))
    for q in range(4):
        inits.append(numpy_helper.from_array(np.array([q, 0], dtype=np.int64), "st%d" % q))
        inits.append(numpy_helper.from_array(np.array([q + nf, K], dtype=np.int64), "en%d" % q))
    g = helper.make_graph(nodes, "stft_" + kind, [inp],
                          [helper.make_tensor_value_info(re, TensorProto.FLOAT, [nf, K]),
                           helper.make_tensor_value_info(im, TensorProto.FLOAT, [nf, K])], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], producer_name="probe")
    m.ir_version = 8
    onnx.checker.check_model(m)
    return m.SerializeToString()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="mix.wav")
    a = ap.parse_args()

    mix = read_wav(a.input)
    x = mix[0].astype(np.float64)          # left channel, seconds 0..5
    t = 220500
    x = x[:t]
    win = np.hanning(N + 1)[:N]
    pad = N // 2
    xp = np.concatenate([x[1:pad + 1][::-1], x, x[-(pad + 1):-1][::-1]])
    nb = int(np.ceil(len(xp) / H))
    xp = np.concatenate([xp, np.zeros(nb * H - len(xp))])
    nf = (len(xp) - N) // H + 1
    frames = np.stack([xp[i * H:i * H + N] for i in range(nf)])
    ref = np.fft.rfft(frames * win, axis=-1)                  # float64 exact
    ref32 = ref.astype(np.complex64)                          # what a float32 FFT gives
    print("PROBE frames=%d bins=%d nb=%d padded=%d" % (nf, K, nb, len(xp)), flush=True)
    print("PROBE ref_vs_float32fft %.2f dB" % snr(ref32, ref), flush=True)

    idx = np.arange(N)
    kk = np.arange(K)
    ang = (2.0 * np.pi / N) * np.outer(kk, idx)
    Wc = np.cos(ang) * win
    Ws = np.sin(ang) * win

    inp = xp.reshape(1, 1, -1).astype(np.float32)
    for kind, dtype in [("conv", np.float32), ("conv4", np.float32),
                        ("mm4", np.float32), ("mm4d", np.float64)]:
        try:
            blob = build(kind, Wc, Ws, nb, nf, dtype)
            so = ort.SessionOptions()
            so.intra_op_num_threads = 4
            sess = ort.InferenceSession(blob, so, providers=["CPUExecutionProvider"])
            re, im = sess.run(None, {"xp": inp})
            got = (re.astype(np.float64) + 1j * im.astype(np.float64))
            rel = np.abs(got - ref32) / np.maximum(np.abs(ref32), 1e-12)
            print("PROBE %-6s vs_float32fft=%7.2f dB vs_exact=%7.2f dB median_rel=%.3e p99_rel=%.3e"
                  % (kind, snr(got, ref32), snr(got, ref), np.median(rel), np.percentile(rel, 99)), flush=True)
        except Exception as e:  # noqa: BLE001
            print("PROBE %-6s FAILED %s: %s" % (kind, type(e).__name__, e), flush=True)


main()
