"""What the remaining mask difference does to the audio.

Feeds the ONNX mask into demucs' own masking and iSTFT and compares the separated
waveform against the one produced with torch's mask. This is the number that decides
whether the export is usable, because the mask difference alone does not say.
"""
import json
import os
import sys

import numpy as np
import torch

CKPT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/htdemucs_6s.th"
_dir = os.path.dirname(os.path.abspath(__file__))
_src = open(os.path.join(_dir, "htdemucs_export.py")).read()
_ns = {"__file__": os.path.join(_dir, "htdemucs_export.py")}
exec(compile(_src.split("\ndef main():")[0], "pfx", "exec"), _ns)
load, reference_clip = _ns["load"], _ns["reference_clip"]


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
    length = mix.shape[-1]
    mix_p = torch.nn.functional.pad(mix, (0, tl - length)) if length < tl else mix

    orig_mask = m._mask
    with torch.no_grad():
        y_ref = m(mix)[..., :length]

    with torch.no_grad():
        z = m._spec(mix_p)
        mag = m._magnitude(z)
    mean64 = mag.to(torch.float64).mean(dim=(1, 2, 3), keepdim=True).float()
    std64 = mag.to(torch.float64).std(dim=(1, 2, 3), keepdim=True).float()

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession("/tmp/htdemucs_normout.onnx", so, providers=["CPUExecutionProvider"])
    mask_onnx = sess.run(None, {"mix": mix_p.numpy(), "mag": mag.numpy(),
                                "mean": mean64.numpy(), "std": std64.numpy()})[0]

    def inject(z_, x_):
        return orig_mask(z_, torch.from_numpy(mask_onnx))

    m._mask = inject
    with torch.no_grad():
        y_onnx = m(mix)[..., :length]
    m._mask = orig_mask

    a = y_ref.numpy().astype(np.float64)
    b = y_onnx.numpy().astype(np.float64)
    d = np.abs(a - b)
    rms_a = float(np.sqrt((a ** 2).mean()))
    rms_d = float(np.sqrt((d ** 2).mean()))
    snr = float(20.0 * np.log10(rms_a / max(rms_d, 1e-20)))
    corr = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    print("AUDIO samples=%d maxdiff=%.3e rms_ref=%.6f rms_diff=%.3e snr=%.2f dB corr=%.12f"
          % (a.size, float(d.max()), rms_a, rms_d, snr, corr), flush=True)

    per_source = []
    sources = kw.get("sources") or []
    if a.shape[1] > 1:
        for i in range(a.shape[1]):
            ai, bi = a[:, i], b[:, i]
            di = np.abs(ai - bi)
            s = 20.0 * np.log10(float(np.sqrt((ai ** 2).mean())) / max(float(np.sqrt((di ** 2).mean())), 1e-20))
            name = sources[i] if i < len(sources) else "src%d" % i
            print("  source %-10s maxdiff=%.3e snr=%.2f dB" % (name, float(di.max()), s), flush=True)
            per_source.append({"source": name, "maxdiff": float(di.max()), "snr_db": s})

    out = {"samples": int(a.size), "maxdiff": float(d.max()), "rms_ref": rms_a,
           "rms_diff": rms_d, "snr_db": snr, "corr": corr, "per_source": per_source,
           "mask_bytes": os.path.getsize("/tmp/htdemucs_normout.onnx")}
    os.makedirs("ci-results-demucs", exist_ok=True)
    json.dump(out, open("ci-results-demucs/audio_check.txt", "w"), indent=1)
    print("wrote ci-results-demucs/audio_check.txt", flush=True)


main()
