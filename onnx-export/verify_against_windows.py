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
    ap.add_argument("--mode", choices=["both", "torch", "onnx"], default="both",
                    help="torch writes the reference array, onnx compares against it; separate "
                         "processes keep the two runtimes from sharing one memory peak")
    ap.add_argument("--ref", default="windows_ref.npy")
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
        if a.audio.endswith(".wav"):
            import struct
            d = open(a.audio, "rb").read()
            i, ch, data = 12, 2, b""
            while i < len(d) - 8:
                cid = d[i:i + 4]
                sz = struct.unpack("<I", d[i + 4:i + 8])[0]
                if cid == b"fmt ":
                    tag, ch, sr, _br, _ba, bits = struct.unpack("<HHIIHH", d[i + 8:i + 24])
                elif cid == b"data":
                    data = d[i + 8:i + 8 + sz]
                    break
                i += 8 + sz + (sz & 1)
            a16 = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
            mix = torch.from_numpy(a16.reshape(-1, ch).T)[None]
        else:
            mix = torch.from_numpy(np.load(a.audio)).float()[None]
        if mix.shape[-1] < a.length:
            mix = torch.nn.functional.pad(mix, (0, a.length - mix.shape[-1]))
        else:
            mix = mix[..., :a.length]
    else:
        rs = np.random.RandomState(a.seed)
        t = np.arange(a.length) / 44100.0
        left = 0.25 * np.sin(2 * np.pi * 110 * t) + 0.15 * np.sin(2 * np.pi * 440 * t)
        right = 0.25 * np.sin(2 * np.pi * 111 * t) + 0.15 * np.sin(2 * np.pi * 660 * t)
        base = np.stack([left, right]).astype(np.float32)
        noise = (rs.randn(2, a.length) * 0.02).astype(np.float32)
        mix = torch.from_numpy(base + noise)[None]

    if a.mode == "onnx":
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        sess = ort.InferenceSession(a.onnx, so, providers=["CPUExecutionProvider"])
        y_onnx = sess.run(None, {sess.get_inputs()[0].name: mix.numpy()})[0]
        y_torch = np.load(a.ref)
        a1 = y_torch.astype(np.float64).ravel()
        b1 = y_onnx.astype(np.float64).ravel()
        d = a1 - b1
        rms = float(np.sqrt((a1 ** 2).mean()))
        rmsd = float(np.sqrt((d ** 2).mean()))
        snr = float(20 * np.log10(rms / max(rmsd, 1e-20)))
        corr = float(np.corrcoef(a1, b1)[0, 1])
        print("WINDOWS-VS-ONNX snr=%.3f dB maxdiff=%.3e corr=%.12f"
              % (snr, float(np.abs(d).max()), corr), flush=True)
        print("RMS torch=%.6e onnx=%.6e input=%.6e"
              % (rms, float(np.sqrt((b1 ** 2).mean())),
                 float(np.sqrt((mix.numpy().astype(np.float64) ** 2).mean()))), flush=True)
        report = {"snr_db": snr, "maxdiff": float(np.abs(d).max()), "corr": corr,
                  "length": a.length, "onnx": os.path.basename(a.onnx),
                  "rms_torch": rms, "rms_onnx": float(np.sqrt((b1 ** 2).mean()))}
        json.dump(report, open("windows_vs_%s.json" % os.path.basename(a.onnx).replace(".onnx", ""), "w"), indent=1)
        print("wrote the report", flush=True)
        if snr < 55.0:
            print("BELOW THE 55 dB GATE", flush=True)
        return

    with torch.no_grad():
        y_torch = model(mix)
    if a.mode == "torch":
        np.save(a.ref, y_torch.numpy() if hasattr(y_torch, "numpy") else np.asarray(y_torch))
        print("wrote %s %s" % (a.ref, np.load(a.ref).shape), flush=True)
        return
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
    print("RMS torch=%.6e onnx=%.6e input=%.6e"
          % (float(np.sqrt((a1 ** 2).mean())), float(np.sqrt((b1 ** 2).mean())),
             float(np.sqrt((mix.numpy().astype(np.float64) ** 2).mean()))), flush=True)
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
