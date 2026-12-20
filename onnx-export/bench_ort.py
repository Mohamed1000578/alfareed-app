#!/usr/bin/env python3
"""Measure one ONNX model in onnxruntime at one input length.

Run one length per process so the reported peak RSS belongs to that length
alone (ru_maxrss is a high-water mark for the whole process).
"""
import argparse
import resource
import sys
import time

import numpy as np
import onnxruntime as ort


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seconds", type=float, required=True)
    ap.add_argument("--sample-rate", type=int, default=44100)
    ap.add_argument("--runs", type=int, default=1)
    args = ap.parse_args()

    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    out = sess.get_outputs()[0]
    length = int(round(args.seconds * args.sample_rate))
    dtype = np.float16 if "float16" in inp.type else np.float32
    x = np.zeros((1, 2, length), dtype=dtype)
    try:
        y = sess.run(None, {inp.name: x})[0]
    except Exception as e:  # noqa: BLE001
        print("BENCH seconds=%.2f UNSUPPORTED %s: %s" % (args.seconds, type(e).__name__, e), flush=True)
        sys.exit(4)
    t0 = time.time()
    for _ in range(args.runs):
        y = sess.run(None, {inp.name: x})[0]
    dt = (time.time() - t0) / args.runs
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    print("BENCH model=%s seconds=%.2f samples=%d in=%s out=%s finite=%s "
          "infer_seconds=%.2f peak_rss_mb=%d"
          % (args.model, args.seconds, length, inp.shape, list(y.shape),
             bool(np.isfinite(y).all()), dt, peak_mb), flush=True)


if __name__ == "__main__":
    main()
