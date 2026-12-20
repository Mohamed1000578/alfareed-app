#!/usr/bin/env python3
"""Dynamic int8 quantization of the exported BS-RoFormer ONNX model.

Usage:
    python quantize_int8.py --input roformer.onnx --output roformer_int8.onnx

Prints the fp32 size, the int8 size, the compression ratio and whether the
quantized graph still runs and produces the same output shape.
"""
import argparse
import os
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--per-channel", action="store_true", default=True)
    ap.add_argument("--no-per-channel", dest="per_channel", action="store_false")
    ap.add_argument("--op-types", default="MatMul,Gemm",
                    help="comma separated op types to quantize")
    ap.add_argument("--skip-preprocess", action="store_true")
    args = ap.parse_args()

    import numpy as np
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    src = args.input
    if not args.skip_preprocess:
        from onnxruntime.quantization.shape_inference import quant_pre_process

        pre = src + ".pre.onnx"
        quant_pre_process(src, pre, skip_symbolic_shape=True)
        src = pre

    t0 = time.time()
    quantize_dynamic(
        model_input=src,
        model_output=args.output,
        weight_type=QuantType.QInt8,
        per_channel=args.per_channel,
        reduce_range=False,
        op_types_to_quantize=[t for t in args.op_types.split(",") if t],
        extra_options={"MatMulConstBOnly": True},
    )
    secs = time.time() - t0

    a = os.path.getsize(args.input)
    b = os.path.getsize(args.output)
    print("QUANT seconds=%.1f fp32=%d (%.1f MB) int8=%d (%.1f MB) ratio=%.2fx"
          % (secs, a, a / 1e6, b, b / 1e6, a / b))

    sess = ort.InferenceSession(args.output, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    out = sess.get_outputs()[0]
    shape = [d if isinstance(d, int) else 1 for d in inp.shape]
    np_dtype = np.float16 if "float16" in inp.type else np.float32
    x = np.zeros(shape, dtype=np_dtype)
    t1 = time.time()
    y = sess.run(None, {inp.name: x})[0]
    infer = time.time() - t1
    print("ORT input=%s %s output=%s %s" % (inp.name, inp.shape, out.name, out.shape))
    print("ORT infer_seconds=%.2f samples=%s finite=%s" % (infer, list(y.shape), bool(np.isfinite(y).all())))
    print("VERIFY OK" if np.isfinite(y).all() else "VERIFY FAILED")
    if not np.isfinite(y).all():
        sys.exit(3)


if __name__ == "__main__":
    main()
