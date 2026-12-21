#!/usr/bin/env python3
"""The number that matters: the ONNX graph against the model Windows runs.

The Windows build runs this checkpoint through the BS-RoFormer model's own forward.
This loads the same checkpoint, runs that forward on a fixed input, runs the exported
graph on the same input through onnxruntime, and reports the SNR and max difference.
"""
import argparse
import json
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--length", type=int, default=881559)
    ap.add_argument("--msst-dir", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--audio", default="", help="optional .npy [2, length] float32 reference")
    a = ap.parse_args()

    import torch
    from export_onnx import build_onnx_forward, ensure_msst, load_yaml

    msst = ensure_msst(a.msst_dir)
    sys.path.insert(0, msst)
    from models.bs_roformer.bs_roformer import BSRoformer

    cfg = load_yaml(a.config)
    mc = dict(cfg["model"])
    mc["flash_attn"] = False
    import inspect
    sig = set(inspect.signature(BSRoformer.__init__).parameters)
    mc = {k: v for k, v in mc.items() if k in sig}
    model = BSRoformer(**mc).eval()
    state = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=False)

    if a.audio:
        mix = torch.from_numpy(np.load(a.audio)).float()[None]
    else:
        rs = np.random.RandomState(a.seed)
        t = np.arange(a.length) / 44100.0
        left = 0.25 * np.sin(2 * np.pi * 110 * t) + 0.15 * np.sin(2 * np.pi * 440 * t)
        right = 0.25 * np.sin(2 * np.pi * 111 * t) + 0.15 * np.sin(2 * np.pi * 660 * t)
        base = np.stack([left, right]).astype(np.float32)
        noise = (rs.randn(2, a.length) * 0.02).astype(np.float32)
        mix = torch.from_numpy(base + noise)[None]

    with torch.no_grad():
        y_torch = model(mix)
    if isinstance(y_torch, (list, tuple)):
        y_torch = y_torch[0]
    y_torch = y_torch.numpy()

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(a.onnx, so, providers=["CPUExecutionProvider"])
    y_onnx = sess.run(None, {sess.get_inputs()[0].name: mix.numpy()})[0]

    a1 = y_torch.astype(np.float64).ravel()
    b1 = y_onnx.astype(np.float64).ravel()
    d = a1 - b1
    rms = float(np.sqrt((a1 ** 2).mean()))
    rmsd = float(np.sqrt((d ** 2).mean()))
    snr = float(20 * np.log10(rms / max(rmsd, 1e-20)))
    corr = float(np.corrcoef(a1, b1)[0, 1])
    print("WINDOWS-VS-ONNX snr=%.3f dB maxdiff=%.3e corr=%.12f"
          % (snr, float(np.abs(d).max()), corr), flush=True)
    print("SHAPES torch=%s onnx=%s" % (tuple(y_torch.shape), tuple(y_onnx.shape)), flush=True)
    report = {"snr_db": snr, "maxdiff": float(np.abs(d).max()), "corr": corr,
              "length": a.length, "onnx": os.path.basename(a.onnx),
              "torch_shape": list(y_torch.shape), "onnx_shape": list(y_onnx.shape)}
    json.dump(report, open("windows_vs_onnx.json", "w"), indent=1)
    print("wrote windows_vs_onnx.json", flush=True)
    if snr < 55.0:
        print("BELOW THE 55 dB GATE", flush=True)
        sys.exit(4)


main()
