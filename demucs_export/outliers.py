"""Characterise the remaining mask difference after the normalisation moved outside the graph.

The mean difference fell to 2.2e-7 while the maximum stayed at 2.7e-2, so the error is
concentrated in a few elements. This counts them, locates them, and looks at the magnitude
and the mask value at those positions, which says whether it is a knife-edge region or a
structural mistake.
"""
import json
import os
import sys

import numpy as np
import torch

CKPT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/htdemucs_6s.th"
_src = open(os.path.join(os.path.dirname(__file__), "htdemucs_export.py")).read()
_ns = {}
exec(compile(_src.split("def main()")[0], "pfx", "exec"), _ns)
Core, load, reference_clip = _ns["Core"], _ns["load"], _ns["reference_clip"]
_ext_src = open(os.path.join(os.path.dirname(__file__), "norm_outside.py")).read()
_ns2 = {"__file__": os.path.join(os.path.dirname(os.path.abspath(__file__)), "norm_outside.py")}
exec(compile(_ext_src.split("\ndef main():")[0], "pfx2", "exec"), _ns2)
CoreExt = _ns2["CoreExt"]


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    m, kw = load(CKPT)
    m.eval()
    for mod in m.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    seg = float(kw["segment"])
    sr = int(kw["samplerate"])
    tl = int(round(seg * sr))
    mix = reference_clip(sr, 1.5)
    mix_p = torch.nn.functional.pad(mix, (0, tl - mix.shape[-1])) if mix.shape[-1] < tl else mix
    with torch.no_grad():
        mag = m._magnitude(m._spec(mix_p))
    mean64 = mag.to(torch.float64).mean(dim=(1, 2, 3), keepdim=True).float()
    std64 = mag.to(torch.float64).std(dim=(1, 2, 3), keepdim=True).float()

    ext = CoreExt(m).eval()
    with torch.no_grad():
        y_t = ext(mix_p, mag, mean64, std64).numpy().astype(np.float64)

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession("/tmp/htdemucs_normout.onnx", so, providers=["CPUExecutionProvider"])
    y_o = sess.run(None, {"mix": mix_p.numpy(), "mag": mag.numpy(),
                          "mean": mean64.numpy(), "std": std64.numpy()})[0].astype(np.float64)

    d = np.abs(y_t - y_o)
    n = d.size
    counts = {t: int((d > t).sum()) for t in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)}
    print("MASK elements=%d max=%.3e mean=%.3e" % (n, d.max(), d.mean()), flush=True)
    for t, c in counts.items():
        print("  over %.0e : %d elements (%.6f%%)" % (t, c, 100.0 * c / n), flush=True)

    flat = np.argsort(d.ravel())[::-1][:5]
    mags = mag.numpy().astype(np.float64)
    idx = []
    for f in flat:
        i = np.unravel_index(f, d.shape)
        idx.append({"index": [int(x) for x in i], "diff": float(d[i]),
                    "torch": float(y_t[i]), "onnx": float(y_o[i]),
                    "mag_at": float(mags[i[0], i[2], i[3], i[4]]),
                    "mask_abs_median": float(np.median(np.abs(y_t)))})
        print("TOP %s diff=%.3e torch=%.6f onnx=%.6f mag=%.6f"
              % (idx[-1]["index"], idx[-1]["diff"], idx[-1]["torch"], idx[-1]["onnx"],
                 idx[-1]["mag_at"]), flush=True)

    # Is the error where the mask is small? Compare against the mask magnitude at the same spots.
    small = d[np.abs(y_t) < 1e-3]
    print("mask |value|<1e-3: %d elements, max diff there %.3e" % (small.size, small.max() if small.size else 0.0), flush=True)
    big = d[np.abs(y_t) >= 1e-3]
    print("mask |value|>=1e-3: %d elements, max diff there %.3e" % (big.size, big.max() if big.size else 0.0), flush=True)

    out = {"elements": n, "max": float(d.max()), "mean": float(d.mean()),
           "counts": {("%.0e" % t): c for t, c in counts.items()},
           "top": idx,
           "mask_abs_median": float(np.median(np.abs(y_t))),
           "mask_abs_max": float(np.abs(y_t).max()),
           "mag_range": [float(mags.min()), float(mags.max())]}
    os.makedirs("ci-results-demucs", exist_ok=True)
    json.dump(out, open("ci-results-demucs/outliers.txt", "w"), indent=1)
    print("wrote ci-results-demucs/outliers.txt", flush=True)


main()
