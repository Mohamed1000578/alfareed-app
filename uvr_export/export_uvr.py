#!/usr/bin/env python3
"""Export the two Windows UVR models (echo, breath) to ONNX and measure them.

Both are UVR "VR" networks from the same family, so one script handles both:

  echo   : UVR-DeEcho-DeReverb.pth                     55.80M params, bins  672
  breath : UVR_De-Breathe_1band_sr44100_hl1024_Sucial  14.74M params, bins 1024

The network code is GPL-3.0 from Anjok07/ultimatevocalremovergui and is fetched
at run time at a pinned commit into /tmp; it is not vendored into this repo.

Prints tensor counts, missing/unexpected keys, the ONNX size, an onnxruntime run
on ONE thread with the peak RSS, and VERIFY OK / VERIFY FAILED at the end.
"""
import argparse
import os
import resource
import sys
import tempfile
import time
import urllib.request

VR_COMMIT = "d086c9dc388dc563a7555ce1f46a1dbefa44c3d7"
VR_RAW = ("https://raw.githubusercontent.com/Anjok07/ultimatevocalremovergui/"
          "%s/uvr6/archs/vr_network/" % VR_COMMIT)
VR_FILES = ("__init__.py", "layers.py", "layers_new.py", "nets_new.py")

RELEASE = "https://github.com/Mohamed1000578/alfareed-app/releases/download/models-1/"
MODELS = {
    "echo": {
        "pth": RELEASE + "UVR-DeEcho-DeReverb.pth",
        "pth_size": 223650277,
        "bins": 672,
        "arch": 218409,
        "channels": 2,
        "window": 512,
    },
    "breath": {
        "pth": RELEASE + "UVR_De-Breathe_1band_sr44100_hl1024_Sucial_v1.pth",
        "pth_size": 59320997,
        "bins": 1024,
        "arch": 56817,
        "channels": 2,
        "window": 512,
    },
}


def fetch_vr_network():
    root = os.path.join(tempfile.gettempdir(), "uvr_vr")
    pkg = os.path.join(root, "vr_network")
    os.makedirs(pkg, exist_ok=True)
    for name in VR_FILES:
        dest = os.path.join(pkg, name)
        if os.path.exists(dest):
            continue
        urllib.request.urlretrieve(VR_RAW + name, dest)
        print("VR file %s bytes=%d" % (name, os.path.getsize(dest)), flush=True)
    print("VR source Anjok07/ultimatevocalremovergui @ %s (GPL-3.0, fetched at run time)"
          % VR_COMMIT[:12], flush=True)
    return root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=list(MODELS), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ort-runs", type=int, default=3)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    cfg = MODELS[args.which]

    import torch

    root = fetch_vr_network()
    sys.path.insert(0, root)
    from vr_network import nets_new

    pth = os.path.join(tempfile.gettempdir(), os.path.basename(cfg["pth"]))
    if not os.path.exists(pth) or os.path.getsize(pth) != cfg["pth_size"]:
        print("downloading", cfg["pth"], flush=True)
        urllib.request.urlretrieve(cfg["pth"], pth)
    print("MODEL file=%s bytes=%d expected=%d"
          % (os.path.basename(pth), os.path.getsize(pth), cfg["pth_size"]), flush=True)

    model = nets_new.CascadedNet(cfg["bins"] * 2, cfg["arch"], nout=32, nout_lstm=128)
    state = torch.load(pth, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    print("LOAD which=%s tensors=%d model_params=%.2fM missing=%d unexpected=%d"
          % (args.which, len(state), params / 1e6, len(missing), len(unexpected)), flush=True)
    if missing:
        print("  missing sample:", missing[:5], flush=True)
    if unexpected:
        print("  unexpected sample:", unexpected[:5], flush=True)

    dummy = torch.zeros(1, cfg["channels"], cfg["bins"], cfg["window"])
    print("EXPORT_MODE bins=%d window=%d dummy=%s"
          % (cfg["bins"], cfg["window"], tuple(dummy.shape)), flush=True)
    t0 = time.time()
    with torch.no_grad():
        torch.onnx.export(
            model, (dummy,), args.out,
            input_names=["spec"], output_names=["mask"],
            opset_version=args.opset, do_constant_folding=False, dynamo=False,
        )
    print("EXPORT seconds=%.1f" % (time.time() - t0), flush=True)
    onnx_size = os.path.getsize(args.out)
    print("SIZE %s bytes=%d (%.1f MB)" % (args.out, onnx_size, onnx_size / 1e6), flush=True)

    ok = len(missing) == 0 and len(unexpected) == 0
    try:
        import numpy as np
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(args.out, sess_options=so,
                                    providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        out = sess.get_outputs()[0]
        x = np.zeros(tuple(d if isinstance(d, int) else 1 for d in inp.shape), dtype=np.float32)
        sess.run(None, {inp.name: x})          # warm up
        times = []
        for _ in range(args.ort_runs):
            t1 = time.time()
            y = sess.run(None, {inp.name: x})[0]
            times.append(time.time() - t1)
        times.sort()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        print("ORT input=%s %s output=%s %s"
              % (inp.name, inp.shape, out.name, out.shape), flush=True)
        print("ORT threads=1 runs=%d median_seconds=%.3f min_seconds=%.3f peak_rss_mb=%.0f finite=%s"
              % (len(times), times[len(times) // 2], times[0], rss,
                 bool(np.isfinite(y).all())), flush=True)
        ok = ok and bool(np.isfinite(y).all())
    except Exception as e:  # noqa: BLE001
        ok = False
        print("ORT VERIFY FAILED:", type(e).__name__, e, flush=True)

    print("VERIFY OK" if ok else "VERIFY FAILED", flush=True)
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
