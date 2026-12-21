#!/usr/bin/env python3
"""The model's own forward on exactly one chunk, saved as .npy for ort_verify.

Same chunk length the graph was exported at, so the two are comparable sample for sample.
"""
import argparse
import resource
import struct
import sys

import numpy as np


def read_wav(path, length):
    d = open(path, "rb").read()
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
    a = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    x = a.reshape(-1, ch).T[:, :length]
    if x.shape[1] < length:
        x = np.pad(x, ((0, 0), (0, length - x.shape[1])))
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--length", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    from export_onnx import ensure_msst, load_yaml

    msst = ensure_msst("")
    sys.path.insert(0, msst)
    import inspect
    from models.bs_roformer.bs_roformer import BSRoformer

    cfg = load_yaml(a.config)
    mc = dict(cfg["model"])
    mc["flash_attn"] = False
    sig = set(inspect.signature(BSRoformer.__init__).parameters)
    mc = {k: v for k, v in mc.items() if k in sig}
    model = BSRoformer(**mc).eval().float()
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True), strict=False)

    x = read_wav(a.input, a.length)
    with torch.no_grad():
        out = model(torch.from_numpy(x)[None])
    out = out[0] if isinstance(out, (list, tuple)) else out
    y = out.double().numpy()
    np.save(a.out, y)
    print("TORCH_CHUNK length=%d shape=%s rms=%.6e peak=%.6f peak_rss_mb=%.0f"
          % (a.length, y.shape, float(np.sqrt((y ** 2).mean())), float(np.abs(y).max()),
             resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0), flush=True)


main()
