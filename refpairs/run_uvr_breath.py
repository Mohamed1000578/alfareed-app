#!/usr/bin/env python3
"""The breath model through the real UVR code path, at the pinned commit.

The model UVR_De-Breathe_1band_sr44100_hl1024_Sucial_v1.pth is not in pymss's
whitelist, so this runs it from UVR's own source (Anjok07/ultimatevocalremovergui
at d086c9dc388dc563a7555ce1f46a1dbefa44c3d7): its params file, its band
spectrogram, its padding/patch layout, its mask arithmetic.

Prints the params file verbatim, then the measured shapes and the first two
frames of the spectrogram and the mask, and writes the two stems.
"""
import json
import os
import subprocess
import sys
import traceback

import numpy as np

REPO = "/tmp/uvr6src"
COMMIT = "d086c9dc388dc563a7555ce1f46a1dbefa44c3d7"
PTH = "https://github.com/Mohamed1000578/alfareed-app/releases/download/models-1/UVR_De-Breathe_1band_sr44100_hl1024_Sucial_v1.pth"
PTH_SIZE = 59320997
PARAMS = "1band_sr44100_hl1024.json"
BINS = 1024
ARCH = 56817
WINDOW = 512
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/refpairs/breath"
INPUT = sys.argv[2] if len(sys.argv) > 2 else "/tmp/refpairs/in/speech-3s-44k1-mono.wav"
os.makedirs(OUT, exist_ok=True)


def sh(cmd):
    print("RUN", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-3000:], flush=True)
    if r.stderr:
        print("STDERR", r.stderr[-3000:], flush=True)
    return r


if not os.path.isdir(REPO):
    sh(["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout",
        "https://github.com/Anjok07/ultimatevocalremovergui.git", REPO])
sh(["git", "-C", REPO, "checkout", "--quiet", COMMIT])
sys.path.insert(0, REPO)

params_path = os.path.join(REPO, "uvr6/archs/vr_network/modelparams", PARAMS)
print("PARAMS_FILE %s" % params_path, flush=True)
print(open(params_path).read(), flush=True)

dump = {"params_file": PARAMS, "params": json.load(open(params_path)), "input": INPUT}
try:
    import soundfile as sf
    import torch
    from uvr6.audio import spec_utils
    from uvr6.archs.vr_network import nets_new

    mp = type("MP", (), {})()
    mp.param = json.load(open(params_path))
    # UVR's ModelParameters keeps the bands under integer keys; json.load leaves them strings
    mp.param["band"] = {int(k): v for k, v in mp.param["band"].items()}

    pth = os.path.join(OUT, os.path.basename(PTH))
    if not os.path.exists(pth) or os.path.getsize(pth) != PTH_SIZE:
        sh(["curl", "-sL", "--retry", "3", "-o", pth, PTH])
    print("MODEL file=%s bytes=%d expected=%d" % (os.path.basename(pth), os.path.getsize(pth), PTH_SIZE), flush=True)

    model = nets_new.CascadedNet(BINS * 2, ARCH, nout=32, nout_lstm=128)
    state = torch.load(pth, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    model.eval()
    print("LOAD tensors=%d missing=%d unexpected=%d offset=%s"
          % (len(state), len(missing), len(unexpected), getattr(model, "offset", None)), flush=True)

    data, sr = sf.read(INPUT, dtype="float32", always_2d=True)
    wave = np.asfortranarray(data.T)
    if wave.shape[0] == 1:            # UVR's VR front-end always works on two channels
        wave = np.asfortranarray([wave[0], wave[0]])
    print("INPUT sr=%d shape=%s" % (sr, wave.shape), flush=True)

    bp = mp.param["band"][1]
    X_spec = spec_utils.wave_to_spectrogram(wave, bp["hl"], bp["n_fft"], mp, band=1, is_v51_model=True)
    X_spec = spec_utils.combine_spectrograms({1: X_spec}, mp, is_v51_model=True)
    X_mag, X_phase = spec_utils.preprocess(X_spec)
    n_frame = X_mag.shape[2]
    dump["combined_shape"] = list(X_spec.shape)
    dump["frame_count"] = int(n_frame)
    print("COMBINED spec=%s frames=%d" % (X_spec.shape, n_frame), flush=True)

    pad_l, pad_r, roi = spec_utils.make_padding(n_frame, WINDOW, model.offset)
    X_mag_pad = np.pad(X_mag, ((0, 0), (0, 0), (pad_l, pad_r)), mode="constant")
    X_mag_pad /= X_mag_pad.max()
    patches = (X_mag_pad.shape[2] - 2 * model.offset) // roi
    print("PAD left=%d right=%d roi=%d patches=%d padded=%s"
          % (pad_l, pad_r, roi, patches, X_mag_pad.shape), flush=True)
    dump["pad"] = {"left": int(pad_l), "right": int(pad_r), "roi": int(roi), "patches": int(patches)}

    masks = []
    with torch.no_grad():
        for i in range(patches):
            x = X_mag_pad[:, :, i * roi:i * roi + WINDOW]
            pred = model.predict_mask(torch.from_numpy(np.ascontiguousarray(x))[None].float()).numpy()
            masks.append(pred)
    mask = np.concatenate(masks, axis=3) if len(masks) > 1 else masks[0]
    mask = mask[:, :, :, :n_frame]
    print("MASK raw=%s trimmed=%s" % (masks[0].shape, mask.shape), flush=True)

    dump["spectrogram_shape"] = list(X_mag.shape)
    dump["mask_shape"] = list(mask.shape)
    dump["mask_raw_shape"] = list(masks[0].shape)
    dump["spec_frames_0_1"] = np.round(X_mag[:, :, :2], 8).tolist()
    dump["mask_frames_0_1"] = np.round(mask[:, :, :, :2], 8).tolist()   # (batch, ch, bins, 2 frames)
    dump["input_rms"] = float(np.sqrt(np.mean(wave ** 2)))

    # exactly the dict uvr6/inference/backends/base.py builds: aggression 5 = 0.05,
    # split_bin is the first band's crop_stop, and this params file has no aggr_correction
    aggressiveness = {"value": 0.05, "split_bin": bp["crop_stop"], "aggr_correction": mp.param.get("aggr_correction")}
    print("AGGRESSION %s" % aggressiveness, flush=True)
    aggr = spec_utils.adjust_aggr(mask[0], False, aggressiveness)
    phase = np.exp(1.j * X_phase)
    y_spec = aggr * X_mag * phase
    v_spec = (1 - aggr) * X_mag * phase
    y = spec_utils.spectrogram_to_wave(y_spec, hop_length=bp["hl"], mp=mp, band=1, is_v51_model=True)
    v = spec_utils.spectrogram_to_wave(v_spec, hop_length=bp["hl"], mp=mp, band=1, is_v51_model=True)
    for name, w in (("No Breath", y), ("Breath", v)):
        p = os.path.join(OUT, "uvr_%s.wav" % name.replace(" ", "_"))
        sf.write(p, np.asarray(w, dtype=np.float32).T, sr, subtype="FLOAT")
        dump.setdefault("stems", {})[name] = {"path": p, "rms": float(np.sqrt(np.mean(w ** 2))),
                                              "frames": int(np.asarray(w).shape[-1])}
        print("STEM %s rms=%.8f frames=%d" % (p, dump["stems"][name]["rms"], dump["stems"][name]["frames"]), flush=True)
except Exception:
    dump["error"] = traceback.format_exc()
    traceback.print_exc()

with open(os.path.join(OUT, "dump_uvr_breath.json"), "w") as fh:
    json.dump(dump, fh, ensure_ascii=False)
print("FRAME_COUNT %s" % dump.get("frame_count"), flush=True)
print("SPEC_SHAPE %s" % dump.get("spectrogram_shape"), flush=True)
print("MASK_SHAPE %s" % dump.get("mask_shape"), flush=True)
