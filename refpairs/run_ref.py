#!/usr/bin/env python3
"""Reference pair for one UVR model: run pymss itself, then dump the graph's inputs.

Usage: run_ref.py <catalog-name> <fallback1,fallback2> <release-pth-url> <outdir> <input.wav>

Step 1 runs the real CLI, so the stems are byte-for-byte what the Windows program
gets.  Step 2 loads the same model through the Python API, hooks the VR network and
records the spectrogram the network is fed and the raw mask it returns, for the
first two frames, plus the frame count.
"""
import json
import os
import subprocess
import sys
import traceback

import numpy as np

NAME = sys.argv[1]
FALLBACKS = [f for f in sys.argv[2].split(",") if f]
PTH_URL = sys.argv[3]
OUTDIR = sys.argv[4]
INPUT = sys.argv[5]
os.makedirs(OUTDIR, exist_ok=True)


def sh(cmd, **kw):
    print("RUN", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    print(r.stdout[-4000:] if r.stdout else "", flush=True)
    if r.stderr:
        print("STDERR", r.stderr[-4000:], flush=True)
    return r


def cli(*args):
    return sh([sys.executable, "-m", "pymss.cli", *args])


# ---------------------------------------------------------------- resolve the name
resolved = None
for cand in [NAME] + FALLBACKS:
    r = cli("info", cand)
    if r.returncode == 0:
        resolved = cand
        print("RESOLVED %s as %s" % (NAME, cand), flush=True)
        break

if resolved is None:
    print("NO CATALOG ENTRY for %s or its fallbacks; registering the release weights" % NAME, flush=True)
    pth = os.path.join(OUTDIR, os.path.basename(PTH_URL))
    if not os.path.exists(pth):
        sh(["curl", "-sL", "--retry", "3", "-o", pth, PTH_URL])
    print("weights %s bytes=%d" % (pth, os.path.getsize(pth) if os.path.exists(pth) else -1), flush=True)
    r = cli("register", NAME, "--type", "vr", "--model", pth, "--force")
    if r.returncode == 0:
        resolved = NAME
if resolved is None:
    print("FATAL could not resolve or register %s" % NAME, flush=True)
    sys.exit(3)
print("MODEL_NAME %s" % resolved, flush=True)

# ---------------------------------------------------------------- step 1: the CLI
r = cli("infer", resolved, "-i", INPUT, "-o", os.path.join(OUTDIR, "stems"),
        "--device", "cpu", "--format", "wav", "--source", "huggingface",
        "--param", "batch_size=1")
print("CLI_EXIT %d" % r.returncode, flush=True)
for f in sorted(os.listdir(os.path.join(OUTDIR, "stems"))) if os.path.isdir(os.path.join(OUTDIR, "stems")) else []:
    p = os.path.join(OUTDIR, "stems", f)
    print("STEM %s bytes=%d" % (f, os.path.getsize(p)), flush=True)

# ---------------------------------------------------------------- step 2: the dump
dump = {"model_requested": NAME, "model_resolved": resolved, "input": INPUT}
try:
    import soundfile as sf
    from pymss import MSSeparator
    import pymss.modules.vocal_remover.vr_separator as vrs

    mix, sr = sf.read(INPUT, dtype="float32", always_2d=True)
    mix = np.asfortranarray(mix.T)
    print("INPUT sr=%d shape=%s" % (sr, mix.shape), flush=True)

    cap = {}
    VR = None
    for k, v in vars(vrs).items():
        if isinstance(v, type) and hasattr(v, "inference_vr") and hasattr(v, "separate_array"):
            VR = v
            break
    print("VR_CLASS %s" % (VR.__name__ if VR else None), flush=True)
    orig_infer = VR.inference_vr

    def patched(self, x_spec, device, aggressiveness):
        cap["x_spec"] = np.array(x_spec, dtype=np.float32, copy=True)
        masks = []
        run = self.model_run
        orig_predict = run.predict_mask

        def predict(x_batch):
            pred = orig_predict(x_batch)
            masks.append(np.array(pred.detach().cpu().numpy() if hasattr(pred, "detach") else pred, copy=True))
            return pred

        run.predict_mask = predict
        try:
            out = orig_infer(self, x_spec, device, aggressiveness)
        finally:
            run.predict_mask = orig_predict
        if masks:
            cap["mask"] = np.concatenate(masks, axis=2)
        cap["y_spec"], cap["v_spec"] = out[0], out[1]
        return out

    VR.inference_vr = patched
    with MSSeparator.from_model_name(resolved, download=True, device="cpu", output_format="wav") as sep:
        info = {}
        for attr in ("model_type", "model_samplerate", "window_size", "batch_size", "aggressiveness",
                     "post_process", "enable_tta", "high_end_process", "device"):
            for holder in (sep, getattr(sep, "separator", None), getattr(sep, "module", None)):
                if holder is not None and hasattr(holder, attr):
                    info[attr] = getattr(holder, attr)
                    break
        dump["separator_settings"] = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                                      for k, v in info.items()}
        print("SETTINGS", json.dumps(dump["separator_settings"], ensure_ascii=False), flush=True)
        stems = None
        attempts = [
            ("sep.separate(mix)", lambda: sep.separate(mix)),
            ("sep.process_audio_tracks(path)", lambda: sep.process_audio_tracks(INPUT)),
            ("sep.process_folder(dir)", lambda: sep.process_folder(os.path.dirname(INPUT))),
        ]
        for label, call in attempts:
            try:
                out = call()
                print("REACHED the VR network through %s" % label, flush=True)
                if isinstance(out, dict):
                    stems = out
                break
            except Exception:
                print("attempt %s failed:" % label, flush=True)
                traceback.print_exc()
    VR.inference_vr = orig_infer

    xs = cap.get("x_spec")
    mk = cap.get("mask")
    if xs is None:
        raise RuntimeError("the VR network was never reached; captured keys=%s" % list(cap))
    dump["spectrogram_shape"] = list(xs.shape)
    dump["mask_shape"] = list(mk.shape) if mk is not None else None
    dump["frame_count"] = int(xs.shape[-1])
    dump["bin_count"] = int(xs.shape[1])
    dump["channels"] = int(xs.shape[0])
    # the graph is fed the magnitude (VR normalises |X|), so dump that; the raw complex
    # spectrogram goes alongside it for the multi-band front-end
    mag = np.abs(xs)
    dump["spec_mag_frames_0_1"] = np.round(mag[:, :, :2], 8).tolist()
    if np.iscomplexobj(xs):
        dump["spec_complex_frames_0_1"] = {"re": np.round(xs.real[:, :, :2], 8).tolist(),
                                           "im": np.round(xs.imag[:, :, :2], 8).tolist()}
    else:
        dump["spec_frames_0_1"] = np.round(xs[:, :, :2], 8).tolist()
    if mk is not None:
        dump["mask_frames_0_1"] = np.round(mk[:, :, :, :2], 8).tolist()   # (batch, ch, bins, 2 frames)
    if stems:
        levels = {}
        for k, v in stems.items():
            a = np.asarray(v, dtype=np.float32)
            levels[k] = {"shape": list(a.shape), "rms": float(np.sqrt(np.mean(a ** 2)))}
        dump["stems"] = levels
        dump["input_rms"] = float(np.sqrt(np.mean(np.asarray(mix, dtype=np.float32) ** 2)))
except Exception:
    dump["error"] = traceback.format_exc()
    traceback.print_exc()

with open(os.path.join(OUTDIR, "dump.json"), "w") as fh:
    json.dump(dump, fh, ensure_ascii=False)
print("FRAME_COUNT %s" % dump.get("frame_count"), flush=True)
print("SPEC_SHAPE %s" % dump.get("spectrogram_shape"), flush=True)
print("MASK_SHAPE %s" % dump.get("mask_shape"), flush=True)
print("DUMP_WRITTEN %s" % os.path.join(OUTDIR, "dump.json"), flush=True)
