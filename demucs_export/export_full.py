"""Export the whole htdemucs_6s forward as one ONNX graph: waveform in, waveforms out.

Everything stays inside the graph: the two normalisations, the STFT, the network, the
complex reconstruction, the iSTFT and the sum of the frequency and time branches. The
client hands over a 352,800-sample stereo mix and gets six stereo stems back.

The shipped Windows app runs segment = 8 s (352,800 samples at 44,100), not the
checkpoint's default 39/5 s, so the export overrides the segment before tracing.
"""
import hashlib
import json
import os
import sys

import numpy as np
import torch

CKPT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/htdemucs_6s.th"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/tmp/htdemucs_6s_full.onnx"
CKPT_SHA_EXPECTED = "34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd"
SEGMENT_SECONDS = 8.0

from demucs.htdemucs import HTDemucs


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def reference_clip(sr, seconds):
    n = int(sr * seconds)
    t = np.arange(n) / sr
    rng = np.random.default_rng(0)
    left = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 660 * t)
    right = 0.3 * np.sin(2 * np.pi * 221 * t) + 0.1 * np.sin(2 * np.pi * 663 * t)
    noise = rng.standard_normal((2, n)).astype(np.float32) * 0.01
    x = np.stack([left, right]).astype(np.float32) + noise
    x /= np.abs(x).max() + 1e-9
    return torch.from_numpy(x * 0.8)[None]


class Full(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, mix):
        return self.m(mix)


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    ck_sha = sha256(CKPT)
    print("CKPT %s bytes=%d sha256=%s matches_windows=%s"
          % (CKPT, os.path.getsize(CKPT), ck_sha, ck_sha == CKPT_SHA_EXPECTED), flush=True)

    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    m = HTDemucs(**ck["kwargs"])
    m.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    m.eval()
    for mod in m.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    m.segment = SEGMENT_SECONDS
    m.use_train_segment = True
    sr = int(m.samplerate)
    L = int(round(SEGMENT_SECONDS * sr))
    print("SEGMENT %.1f s = %d samples at %d Hz, sources %s"
          % (SEGMENT_SECONDS, L, sr, m.sources), flush=True)

    mix = reference_clip(sr, 1.5)
    mix = torch.nn.functional.pad(mix, (0, L - mix.shape[-1]))
    print("INPUT shape=%s dtype=%s" % (tuple(mix.shape), mix.dtype), flush=True)

    with torch.no_grad():
        y = m(mix)
    print("TORCH out shape=%s" % (tuple(y.shape),), flush=True)

    f = Full(m).eval()
    # The legacy exporter cannot emit this graph: onnx::STFT refuses a complex result and
    # ONNX has no inverse-STFT operator at all, so the traced istft has no symbolic.
    # The dynamo exporter decomposes both transforms, so it is tried first and its exact
    # error is reported if it fails too.
    attempts = []
    for label, kwargs in (("dynamo_opset17", {"dynamo": True, "opset_version": 17}),
                          ("dynamo_opset18", {"dynamo": True, "opset_version": 18}),
                          ("legacy_opset17", {"dynamo": False, "opset_version": 17,
                                              "do_constant_folding": True})):
        try:
            torch.onnx.export(f, (mix,), OUT, input_names=["mix"], output_names=["stems"], **kwargs)
            print("EXPORT-OK via %s" % label, flush=True)
            attempts.append({"mode": label, "ok": True})
            break
        except Exception as e:
            msg = str(e).replace("\n", " ")[:800]
            print("EXPORT-FAILED via %s: %s: %s" % (label, type(e).__name__, msg), flush=True)
            attempts.append({"mode": label, "ok": False, "error": "%s: %s" % (type(e).__name__, msg)})
    else:
        os.makedirs("ci-results-demucs", exist_ok=True)
        json.dump({"checkpoint_sha256": ck_sha, "segment_samples": L, "attempts": attempts},
                  open("ci-results-demucs/full_export.txt", "w"), indent=1)
        print("ALL EXPORT MODES FAILED", flush=True)
        raise SystemExit(1)
    size = os.path.getsize(OUT)
    sha = sha256(OUT)
    print("EXPORT %s bytes=%d sha256=%s" % (OUT, size, sha), flush=True)

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(OUT, so, providers=["CPUExecutionProvider"])
    yo = sess.run(None, {"mix": mix.numpy()})[0]

    a = y.numpy().astype(np.float64)
    b = yo.astype(np.float64)
    d = np.abs(a - b)
    rms = float(np.sqrt((a ** 2).mean()))
    rmsd = float(np.sqrt((d ** 2).mean()))
    snr = float(20.0 * np.log10(rms / max(rmsd, 1e-20)))
    corr = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    print("VERIFY shape=%s maxdiff=%.3e snr=%.2f dB corr=%.12f"
          % (tuple(b.shape), float(d.max()), snr, corr), flush=True)

    per_source = []
    for i, name in enumerate(m.sources):
        ai, bi = a[0, i], b[0, i]
        di = np.abs(ai - bi)
        s = 20.0 * np.log10(float(np.sqrt((ai ** 2).mean())) / max(float(np.sqrt((di ** 2).mean())), 1e-20))
        per_source.append({"source": name, "maxdiff": float(di.max()), "snr_db": float(s)})
        print("  %-8s maxdiff=%.3e snr=%.2f dB" % (name, float(di.max()), s), flush=True)

    report = {
        "checkpoint": CKPT, "checkpoint_bytes": os.path.getsize(CKPT),
        "checkpoint_sha256": ck_sha, "checkpoint_matches_windows": ck_sha == CKPT_SHA_EXPECTED,
        "segment_seconds": SEGMENT_SECONDS, "segment_samples": L, "samplerate": sr,
        "sources": list(m.sources),
        "onnx_bytes": size, "onnx_sha256": sha,
        "input": {"name": "mix", "shape": list(mix.shape), "dtype": "float32"},
        "output": {"name": "stems", "shape": list(b.shape), "dtype": "float32"},
        "verify": {"maxdiff": float(d.max()), "snr_db": snr, "corr": corr, "per_source": per_source},
        "client_note": ("waveform in, waveform out; the two normalisations, the STFT, the "
                        "complex reconstruction, the iSTFT and the sum of the frequency and "
                        "time branches are all inside the graph. The client does nothing but "
                        "feed a 352,800-sample stereo float32 mix and read six stems."),
        "upload_limit_bytes": 200 * 1024 * 1024,
        "export_mode": attempts[-1],
    }
    os.makedirs("ci-results-demucs", exist_ok=True)
    json.dump(report, open("ci-results-demucs/full_export.txt", "w"), indent=1)
    print("wrote ci-results-demucs/full_export.txt", flush=True)


main()
