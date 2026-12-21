#!/usr/bin/env python3
"""Compare the PyTorch model against the dynamic export and the published static graph.

The dynamic export differs from the published static graph by ~1.4e-3 at 1871 frames,
which is far above float noise. This decides which of the two graphs is the odd one
out by running the PyTorch module itself on the same inputs and diffing all three.
"""
import hashlib
import json
import os
import subprocess
import sys
import traceback
import types

import numpy as np
import torch

REPO = "/tmp/clearvoice"
COMMIT = "6b3774dc79c46ae8bed2a4fa5f706f0ac8c75c61"
CKPT_URL = "https://huggingface.co/alibabasglab/MossFormer2_SE_48K/resolve/main/last_best_checkpoint.pt"
DYN_URL = ("https://huggingface.co/alklaf-audio/alfareed-separation-onnx/resolve/main/"
           "mossformer2/mossformer2_se_48k_dynamic.onnx")
STATIC_URL = ("https://huggingface.co/alklaf-audio/alfareed-separation-onnx/resolve/main/"
              "mossformer2/mossformer2_se_48k.onnx")
BINS = 961
FEATS = 180
OUTDIR = "ci-results-moss"


def sh(cmd):
    print("RUN", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.stdout:
        print(r.stdout[-1500:], flush=True)
    if r.stderr:
        print("STDERR", r.stderr[-1500:], flush=True)
    return r


if not os.path.isdir(REPO):
    sh(["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout",
        "https://github.com/modelscope/ClearerVoice-Studio.git", REPO])
sh(["git", "-C", REPO, "checkout", "--quiet", COMMIT])

import importlib  # noqa: E402

_PKG_DIR = os.path.join(REPO, "clearvoice", "clearvoice", "models", "mossformer2_se")
_pkg = types.ModuleType("m2pkg")
_pkg.__path__ = [_PKG_DIR]
sys.modules["m2pkg"] = _pkg
MossFormer2_SE_48K = importlib.import_module("m2pkg.mossformer2_se_wrapper").MossFormer2_SE_48K

ckpt = "/tmp/moss_ckpt.pt"
if not os.path.exists(ckpt):
    sh(["curl", "-sL", "--retry", "3", "-o", ckpt, CKPT_URL])
print("CKPT bytes=%d" % os.path.getsize(ckpt), flush=True)

raw = torch.load(ckpt, map_location="cpu", weights_only=False)
if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
    state = raw["model"]
elif isinstance(raw, dict) and "state_dict" in raw:
    state = raw["state_dict"]
else:
    state = raw
state = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in state.items()}
if not any(k.startswith("model.") for k in state):
    state = {"model." + k: v for k, v in state.items()}

model = MossFormer2_SE_48K(None)
missing, unexpected = model.load_state_dict(state, strict=False)
model.eval()
print("LOAD missing=%d unexpected=%d" % (len(missing), len(unexpected)), flush=True)


def canon(y):
    if isinstance(y, (list, tuple)):
        y = y[-1]
    if y.dim() == 4:
        y = y[0]
    if y.dim() == 3 and y.shape[1] == BINS:
        y = y.transpose(1, 2)
    return y


class Wrap(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, features):
        return canon(self.net.model(features))


wrap = Wrap(model).eval()

import onnxruntime as ort  # noqa: E402

dyn = "/tmp/moss_dynamic_verify.onnx"
static = "/tmp/moss_static_verify.onnx"
for path, url in ((dyn, DYN_URL), (static, STATIC_URL)):
    if not os.path.exists(path):
        sh(["curl", "-sL", "--retry", "3", "-o", path, url])
    print("FILE %s bytes=%d sha256=%s" % (
        path, os.path.getsize(path),
        hashlib.sha256(open(path, "rb").read()).hexdigest()), flush=True)

so = ort.SessionOptions()
so.intra_op_num_threads = 4
sess_dyn = ort.InferenceSession(dyn, sess_options=so, providers=["CPUExecutionProvider"])
sess_static = ort.InferenceSession(static, sess_options=so, providers=["CPUExecutionProvider"])

report = {"commit": COMMIT, "dynamic": {"path": dyn, "bytes": os.path.getsize(dyn),
                                        "sha256": hashlib.sha256(open(dyn, "rb").read()).hexdigest()},
          "static": {"path": static, "bytes": os.path.getsize(static),
                     "sha256": hashlib.sha256(open(static, "rb").read()).hexdigest()},
          "runs": {}}


def diff(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    d = np.abs(a - b)
    scale = max(float(np.abs(a).max()), 1e-12)
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
            "max_rel": float(d.max() / scale), "ref_max": scale,
            "bitwise_equal": bool(np.array_equal(a, b))}


for T in (100, 371, 1871):
    rng = np.random.default_rng(7 + T)
    x = rng.standard_normal((1, T, FEATS), dtype=np.float32)
    entry = {}
    try:
        with torch.no_grad():
            y_t = wrap(torch.from_numpy(x)).numpy()
        entry["torch_shape"] = list(y_t.shape)
    except Exception:
        entry["torch_error"] = traceback.format_exc()
        traceback.print_exc()
        report["runs"]["T%d" % T] = entry
        continue
    try:
        y_d = sess_dyn.run(None, {"features": x})[0]
        entry["dyn_shape"] = list(y_d.shape)
        entry["torch_vs_dynamic"] = diff(y_t, y_d)
    except Exception:
        entry["dyn_error"] = traceback.format_exc()
        traceback.print_exc()
    try:
        y_s = sess_static.run(None, {"features": x})[0]
        entry["static_shape"] = list(y_s.shape)
        entry["torch_vs_static"] = diff(y_t, y_s)
        if "dyn_shape" in entry:
            entry["dynamic_vs_static"] = diff(y_d, y_s)
    except Exception as e:
        entry["static_error"] = "%s: %s" % (type(e).__name__, str(e).split("\n")[0][:300])
        print("STATIC REJECTED T=%d %s" % (T, entry["static_error"]), flush=True)
    # A gap between the two graphs can come from ORT fusing differently for a dynamic
    # axis. Re-run the dynamic graph with every optimisation off: if the gap collapses,
    # the graph is equivalent and the difference is fusion rounding, not a wrong graph.
    try:
        so_off = ort.SessionOptions()
        so_off.intra_op_num_threads = 4
        so_off.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess_off = ort.InferenceSession(dyn, sess_options=so_off, providers=["CPUExecutionProvider"])
        y_o = sess_off.run(None, {"features": x})[0]
        entry["dynamic_noopt_shape"] = list(y_o.shape)
        entry["torch_vs_dynamic_noopt"] = diff(y_t, y_o)
        entry["dynamic_opt_vs_noopt"] = diff(y_d, y_o)
    except Exception:
        entry["dynamic_noopt_error"] = traceback.format_exc()
        traceback.print_exc()
    # thread-count sensitivity: a single thread removes the parallel reduction order
    try:
        so_1 = ort.SessionOptions()
        so_1.intra_op_num_threads = 1
        sess_1 = ort.InferenceSession(dyn, sess_options=so_1, providers=["CPUExecutionProvider"])
        y_1 = sess_1.run(None, {"features": x})[0]
        entry["torch_vs_dynamic_1thread"] = diff(y_t, y_1)
    except Exception:
        entry["dynamic_1thread_error"] = traceback.format_exc()
        traceback.print_exc()
    for k in ("torch_vs_dynamic", "torch_vs_static", "dynamic_vs_static",
              "torch_vs_dynamic_noopt", "dynamic_opt_vs_noopt", "torch_vs_dynamic_1thread"):
        if k in entry:
            v = entry[k]
            print("VERIFY T=%d %s maxabs=%.3e meanabs=%.3e maxrel=%.3e"
                  % (T, k, v["max_abs"], v["mean_abs"], v["max_rel"]), flush=True)
    report["runs"]["T%d" % T] = entry

os.makedirs(OUTDIR, exist_ok=True)
json.dump(report, open(os.path.join(OUTDIR, "verify-torch.json"), "w"), indent=1)
print("DONE", flush=True)
