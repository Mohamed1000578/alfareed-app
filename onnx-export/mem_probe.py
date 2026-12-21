#!/usr/bin/env python3
"""Where the peak actually goes: one graph, one inference, variants that isolate a suspect.

--quantize int8 rewrites the MatMul/Gemm weights (the only thing dynamic quantization touches).
--truncate-at NAME keeps the graph up to the first node whose name contains NAME, which shows
whether the peak grows with depth or is set by the big tensors.
--threads 1 removes the per-thread arenas, which is a candidate for several GB on its own.
"""
import argparse
import resource
import time

import numpy as np


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--length", type=int, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--arena", choices=["on", "off"], default="on")
    ap.add_argument("--mem-pattern", choices=["on", "off"], default="on")
    ap.add_argument("--quantize", action="store_true")
    ap.add_argument("--truncate-at", default="")
    ap.add_argument("--tag", default="PROBE")
    a = ap.parse_args()

    import onnx
    import onnx.utils
    import onnxruntime as ort

    path = a.onnx
    if a.truncate_at:
        m = onnx.load(path, load_external_data=False)
        cut = None
        for n in m.graph.node:
            if a.truncate_at in n.name and n.input:
                cut = n.input[0]
                print("%s CUT node=%s tensor=%s" % (a.tag, n.name, cut), flush=True)
                break
        if cut is None:
            raise SystemExit("no node matched %s" % a.truncate_at)
        path = "/tmp/trunc.onnx"
        onnx.utils.extract_model(a.onnx, path, ["mix"], [cut])

    if a.quantize:
        import os

        from onnxruntime.quantization import QuantType, quantize_dynamic
        from onnxruntime.quantization.shape_inference import quant_pre_process

        pre = "/tmp/pre.onnx"
        quant_pre_process(path, pre, skip_symbolic_shape=True)
        q = "/tmp/int8.onnx"
        quantize_dynamic(model_input=pre, model_output=q, weight_type=QuantType.QInt8,
                         per_channel=True, reduce_range=False,
                         op_types_to_quantize=["MatMul", "Gemm"],
                         extra_options={"MatMulConstBOnly": True})
        print("%s INT8 %.1f MB (was %.1f MB)"
              % (a.tag, os.path.getsize(q) / 1e6, os.path.getsize(path) / 1e6), flush=True)
        path = q

    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.enable_cpu_mem_arena = (a.arena == "on")
    so.enable_mem_pattern = (a.mem_pattern == "on")
    if a.arena == "off":
        so.add_session_config_entry("memory.enable_memory_arena_shrinkage", "cpu:0")
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    print("%s session peak_mb=%.0f threads=%d arena=%s"
          % (a.tag, peak_mb(), a.threads, a.arena), flush=True)
    x = np.zeros((1, 2, a.length), dtype=np.float32)
    t0 = time.time()
    y = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    secs = time.time() - t0
    print("%s RESULT out=%s rms=%.6e peak_mb=%.0f seconds=%.1f"
          % (a.tag, y.shape, float(np.sqrt((y.astype(np.float64) ** 2).mean())), peak_mb(), secs),
          flush=True)


main()
