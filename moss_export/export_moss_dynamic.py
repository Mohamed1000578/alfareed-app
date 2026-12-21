#!/usr/bin/env python3
"""Re-export MossFormer2_SE_48K with a dynamic sequence axis.

The published graph was exported with a fixed 1871-frame axis, so it rejects any
other length. This builds the same network from ClearerVoice-Studio at a pinned
commit, exports with the time axis dynamic, and checks the result against the
published static graph on the same inputs.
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
OLD_URL = ("https://huggingface.co/alklaf-audio/alfareed-separation-onnx/resolve/main/"
           "mossformer2/mossformer2_se_48k.onnx")
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/moss_dynamic.onnx"
BINS = 961
FEATS = 180


def sh(cmd):
    print("RUN", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.stdout:
        print(r.stdout[-2000:], flush=True)
    if r.stderr:
        print("STDERR", r.stderr[-2000:], flush=True)
    return r


if not os.path.isdir(REPO):
    sh(["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout",
        "https://github.com/modelscope/ClearerVoice-Studio.git", REPO])
sh(["git", "-C", REPO, "checkout", "--quiet", COMMIT])
# Import the model package directly. `clearvoice/__init__.py` pulls the whole library
# (yamlargparse, torchinfo, modelscope ...), which the network itself does not need.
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
elif isinstance(raw, dict) and all(torch.is_tensor(v) for v in raw.values()):
    state = raw
else:
    state = raw
print("CKPT type=%s keys=%s" % (type(raw).__name__, list(raw)[:6] if isinstance(raw, dict) else "-"), flush=True)
state = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in state.items()}
# the checkpoint is the bare TestNet; the module holds it under `model`
if not any(k.startswith("model.") for k in state):
    state = {"model." + k: v for k, v in state.items()}
print("STATE tensors=%d first=%s" % (len(state), list(state)[:3]), flush=True)

model = MossFormer2_SE_48K(None)
missing, unexpected = model.load_state_dict(state, strict=False)
model.eval()
print("LOAD missing=%d unexpected=%d" % (len(missing), len(unexpected)), flush=True)
if missing:
    print("  missing sample", missing[:5], flush=True)
if unexpected:
    print("  unexpected sample", unexpected[:5], flush=True)


def canon(y):
    """Whatever the mask net returns, lay it out as [B, T, 961]."""
    if isinstance(y, (list, tuple)):
        y = y[-1]
    print("  raw mask shape", tuple(y.shape), flush=True)
    if y.dim() == 4:
        y = y[0]
    if y.dim() == 3 and y.shape[1] == BINS:
        y = y.transpose(1, 2)
    return y


class Wrap(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, features):                 # [B, T, 180]
        return canon(self.net.model(features))   # TestNet.transpose + mask net


wrap = Wrap(model).eval()
with torch.no_grad():
    probe = wrap(torch.zeros(1, 100, FEATS))
print("PROBE output shape", tuple(probe.shape), flush=True)
assert probe.shape == (1, 100, BINS), probe.shape

with torch.no_grad():
    torch.onnx.export(
        wrap, (torch.zeros(1, 371, FEATS),), OUT,
        input_names=["features"], output_names=["mask"],
        dynamic_axes={"features": {0: "batch", 1: "time"}, "mask": {0: "batch", 1: "time"}},
        opset_version=17, do_constant_folding=False, dynamo=False,
    )
size = os.path.getsize(OUT)
sha = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
print("SIZE %s bytes=%d sha256=%s" % (OUT, size, sha), flush=True)

# ------------------------------------------------------------------ verification
import onnxruntime as ort

old = "/tmp/moss_static.onnx"
if not os.path.exists(old):
    sh(["curl", "-sL", "--retry", "3", "-o", old, OLD_URL])
print("OLD bytes=%d" % os.path.getsize(old), flush=True)

so = ort.SessionOptions()
so.intra_op_num_threads = 4
sess_new = ort.InferenceSession(OUT, sess_options=so, providers=["CPUExecutionProvider"])
sess_old = ort.InferenceSession(old, sess_options=so, providers=["CPUExecutionProvider"])
report = {"file": OUT, "bytes": size, "sha256": sha, "commit": COMMIT}
# The published graph only accepts 1871 frames, so the numeric comparison can only be
# made there; the other lengths prove the new graph runs at any length.
for T in (1871, 371, 500, 100, 2500):
    rng = np.random.default_rng(7 + T)
    x = rng.standard_normal((1, T, FEATS), dtype=np.float32)
    try:
        y_new = sess_new.run(None, {"features": x})[0]
    except Exception:
        report["T%d" % T] = {"ok": False, "error": traceback.format_exc()}
        traceback.print_exc()
        continue
    entry = {"new_shape": list(y_new.shape), "ok": True,
             "new_rms": float(np.sqrt(np.mean(y_new ** 2)))}
    if T == 1871:
        y_old = sess_old.run(None, {"features": x})[0]
        d = np.abs(y_new.astype(np.float64) - y_old.astype(np.float64))
        entry.update({"old_shape": list(y_old.shape), "max_abs_diff": float(d.max()),
                      "mean_abs_diff": float(d.mean())})
        print("VERIFY T=%d new=%s old=%s maxdiff=%.3e meandiff=%.3e"
              % (T, y_new.shape, y_old.shape, d.max(), d.mean()), flush=True)
    else:
        print("VERIFY T=%d shape=%s ok (the published graph rejects this length)"
              % (T, y_new.shape), flush=True)
    report["T%d" % T] = entry
try:
    y100 = sess_new.run(None, {"features": np.zeros((1, 100, FEATS), np.float32)})[0]
    report["T100"] = {"shape": list(y100.shape), "ok": True}
    print("VERIFY T=100 shape=%s ok" % (y100.shape,), flush=True)
except Exception:
    report["T100"] = {"ok": False, "error": traceback.format_exc()}
    traceback.print_exc()
try:
    y500 = sess_new.run(None, {"features": np.zeros((1, 500, FEATS), np.float32)})[0]
    report["T500"] = {"shape": list(y500.shape), "ok": True}
    print("VERIFY T=500 (one decode block) shape=%s ok" % (y500.shape,), flush=True)
except Exception:
    report["T500"] = {"ok": False, "error": traceback.format_exc()}
    traceback.print_exc()

os.makedirs("ci-results-moss", exist_ok=True)
json.dump(report, open("ci-results-moss/report.json", "w"), indent=1)
print("DONE", flush=True)
