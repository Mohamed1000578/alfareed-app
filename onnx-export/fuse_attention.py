#!/usr/bin/env python3
"""Fuse the attention pattern in the separation graph and say what happened.

onnxruntime's transformer optimizer rewrites MatMul/Softmax attention into the
com.microsoft Attention / MultiHeadAttention kernels, which do not materialise the
full attention matrix. This runs it, counts what changed, and checks the fused
graph against the unfused one on the same input.
"""
import argparse
import collections
import json
import os
import resource
import subprocess
import sys

import numpy as np
import onnx
import onnxruntime as ort


def counts(path):
    m = onnx.load(path, load_external_data=False)
    return collections.Counter(n.op_type for n in m.graph.node)


def peak_run(path, n, threads=2):
    """One call in a fresh process; returns its peak RSS in KB."""
    code = r'''
import json, resource, sys
import numpy as np, onnxruntime as ort
path, n = sys.argv[1], int(sys.argv[2])
def peak(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
base = peak()
so = ort.SessionOptions(); so.intra_op_num_threads = 2; so.enable_cpu_mem_arena = False
s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
after_session = peak()
x = np.zeros([d if isinstance(d, int) else 1 for d in s.get_inputs()[0].shape], dtype=np.float32)
s.run(None, {s.get_inputs()[0].name: x})
print(json.dumps({"base_kb": base, "after_session_kb": after_session, "after_run_kb": peak()}))
'''
    open("/tmp/peak_run.py", "w").write(code)
    out = subprocess.run([sys.executable, "/tmp/peak_run.py", path, str(n)],
                         capture_output=True, text=True)
    if out.returncode != 0:
        return {"error": out.stderr.strip()[-300:]}
    return json.loads(out.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--hidden-size", type=int, default=256)
    ap.add_argument("--no-run", action="store_true",
                    help="only rewrite and report the op counts; never run the graphs, because the "
                         "unfused 20 s graph needs more memory than the runner has")
    a = ap.parse_args()

    before = counts(a.input)
    print("OPS before: %s" % dict(sorted(before.items())), flush=True)
    try:
        from onnxruntime.transformers.optimizer import optimize_model
        opt = optimize_model(a.input, model_type="bert", num_heads=a.num_heads,
                             hidden_size=a.hidden_size, opt_level=0,
                             use_gpu=False, only_onnxruntime=True)
        opt.save_model_to_file(a.output)
        print("FUSED model written: %s" % a.output, flush=True)
        fused = True
    except Exception as e:  # noqa: BLE001
        print("FUSE FAILED %s: %s" % (type(e).__name__, str(e)[:500]), flush=True)
        fused = False

    if not fused:
        json.dump({"fused": False}, open("fuse_report.json", "w"), indent=1)
        return

    after = counts(a.output)
    print("OPS after: %s" % dict(sorted(after.items())), flush=True)
    gained = {k: after[k] for k in ("Attention", "MultiHeadAttention", "QAttention",
                                    "MatMul", "Einsum", "Softmax") if k in after or k in before}
    print("ATTENTION before=%s after=%s"
          % ({k: before.get(k, 0) for k in ("Attention", "MultiHeadAttention", "MatMul", "Einsum", "Softmax")},
             {k: after.get(k, 0) for k in ("Attention", "MultiHeadAttention", "MatMul", "Einsum", "Softmax")}),
          flush=True)

    if a.no_run:
        json.dump({"fused": True, "ops_before": dict(before), "ops_after": dict(after)},
                  open("fuse_report.json", "w"), indent=1)
        print("rewrote only, no inference attempted", flush=True)
        return

    so = ort.SessionOptions(); so.intra_op_num_threads = 2
    s1 = ort.InferenceSession(a.input, so, providers=["CPUExecutionProvider"])
    s2 = ort.InferenceSession(a.output, so, providers=["CPUExecutionProvider"])
    n = s1.get_inputs()[0].shape[-1]
    x = np.random.RandomState(0).randn(1, 2, n).astype(np.float32) * 0.1
    y1 = s1.run(None, {s1.get_inputs()[0].name: x})[0]
    y2 = s2.run(None, {s2.get_inputs()[0].name: x})[0]
    a1 = y1.astype(np.float64); b1 = y2.astype(np.float64)
    d = np.abs(a1 - b1)
    rms = float(np.sqrt((a1 ** 2).mean())); rmsd = float(np.sqrt((d ** 2).mean()))
    snr = float(20 * np.log10(rms / max(rmsd, 1e-20)))
    print("FUSED-VS-ORIGINAL snr=%.3f dB maxdiff=%.3e" % (snr, float(d.max())), flush=True)

    pk_before = peak_run(a.input, n)
    pk_after = peak_run(a.output, n)
    print("PEAK before=%s after=%s" % (pk_before, pk_after), flush=True)
    json.dump({"fused": True, "snr_db": snr, "maxdiff": float(d.max()),
               "ops_before": dict(before), "ops_after": dict(after),
               "peak_before": pk_before, "peak_after": pk_after},
              open("fuse_report.json", "w"), indent=1)
    print("wrote fuse_report.json", flush=True)


main()
