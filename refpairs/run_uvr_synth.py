#!/usr/bin/env python3
"""Analysis + reconstruction of the echo model's 4-band front-end, no network.

Runs the real UVR analysis (spec_utils.wave_to_spectrogram / combine_spectrograms at
the pinned commit), then reconstructs the same combined spectrogram three times:
with the module default wav_resolution (sinc_fastest on Windows/Linux), with
polyphase, and with soxr_hq.  Reports where in the file the difference sits.
"""
import json
import os
import subprocess
import sys
import traceback

import numpy as np

REPO = "/tmp/uvr6src"
COMMIT = "d086c9dc388dc563a7555ce1f46a1dbefa44c3d7"
PARAMS = "4band_v3.json"
INPUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/refpairs/in/speech-3s-44k1-mono.wav"

if not os.path.isdir(REPO):
    subprocess.run(["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout",
                    "https://github.com/Anjok07/ultimatevocalremovergui.git", REPO], check=True)
subprocess.run(["git", "-C", REPO, "checkout", "--quiet", COMMIT], check=True)
sys.path.insert(0, REPO)

report = {}
try:
    import librosa
    import soundfile as sf
    from uvr6.audio import spec_utils

    params_path = os.path.join(REPO, "uvr6/archs/vr_network/modelparams", PARAMS)
    mp = type("MP", (), {})()
    mp.param = json.load(open(params_path))
    mp.param["band"] = {int(k): v for k, v in mp.param["band"].items()}
    # the defaults UVR's ModelParameters fills in; wave_to_spectrogram indexes them directly
    for key in ("reverse", "mid_side", "mid_side_b2"):
        mp.param.setdefault(key, False)
    print("PARAMS %s bins=%s pre_filter=%s..%s" % (PARAMS, mp.param["bins"],
          mp.param["pre_filter_start"], mp.param["pre_filter_stop"]), flush=True)
    print("MODULE wav_resolution=%r float_resampling=%r"
          % (spec_utils.wav_resolution, spec_utils.wav_resolution_float_resampling), flush=True)

    data, sr = sf.read(INPUT, dtype="float32", always_2d=True)
    wave_in = np.asfortranarray(data.T)
    if wave_in.shape[0] == 1:
        wave_in = np.asfortranarray([wave_in[0], wave_in[0]])
    n_bands = len(mp.param["band"])

    # ---- analysis, exactly the loop of VRSeparator.loading_mix (Windows: bp["res_type"])
    x_wave, x_spec = {}, {}
    for d in range(n_bands, 0, -1):
        bp = mp.param["band"][d]
        if d == n_bands:
            x_wave[d] = wave_in
        else:
            x_wave[d] = librosa.resample(x_wave[d + 1], orig_sr=mp.param["band"][d + 1]["sr"],
                                         target_sr=bp["sr"], res_type=bp["res_type"])
        x_spec[d] = spec_utils.wave_to_spectrogram(x_wave[d], bp["hl"], bp["n_fft"], mp, band=d, is_v51_model=False)
        print("BAND %d wave=%s spec=%s" % (d, x_wave[d].shape, x_spec[d].shape), flush=True)
    X_spec = spec_utils.combine_spectrograms(x_spec, mp, is_v51_model=False)
    print("COMBINED %s" % (X_spec.shape,), flush=True)

    # ---- the scalar the network divides by, and how it compares to the time-domain peak
    X_mag = np.abs(X_spec)
    n_frame = X_mag.shape[2]
    pad_l, pad_r, roi = spec_utils.make_padding(n_frame, 512, 64)
    X_mag_pad = np.pad(X_mag, ((0, 0), (0, 0), (pad_l, pad_r)), mode="constant")
    report["mag"] = {
        "X_mag_max": float(X_mag.max()),
        "X_mag_pad_max": float(X_mag_pad.max()),
        "ch0_max": float(X_mag[0].max()), "ch1_max": float(X_mag[1].max()),
        "time_peak": float(np.abs(wave_in).max()),
        "pad": {"left": int(pad_l), "right": int(pad_r), "roi": int(roi)},
        "frames": int(n_frame),
    }
    print("NORM X_mag_max=%.8f X_mag_pad_max=%.8f ch0=%.8f ch1=%.8f time_peak=%.8f ratio_timepeak_over_magpad=%.6f"
          % (report["mag"]["X_mag_max"], report["mag"]["X_mag_pad_max"], report["mag"]["ch0_max"],
             report["mag"]["ch1_max"], report["mag"]["time_peak"],
             report["mag"]["time_peak"] / report["mag"]["X_mag_pad_max"]), flush=True)
    print("PAD left=%d right=%d roi=%d frames=%d" % (pad_l, pad_r, roi, n_frame), flush=True)

    # ---- three reconstructions of the same combined spectrogram
    outs = {}
    for label, res in (("sinc_fastest", "sinc_fastest"), ("polyphase", "polyphase"), ("soxr_hq", "soxr_hq")):
        spec_utils.wav_resolution = res
        w = spec_utils.cmb_spectrogram_to_wave(X_spec, mp, is_v51_model=False)
        outs[label] = np.asarray(w, dtype=np.float32)
        print("RECON %-12s shape=%s rms=%.8f peak=%.6f"
              % (label, outs[label].shape, float(np.sqrt(np.mean(outs[label] ** 2))),
                 float(np.abs(outs[label]).max())), flush=True)

    base = outs["sinc_fastest"]
    report["input_rms"] = float(np.sqrt(np.mean(wave_in ** 2)))
    report["input_frames"] = int(wave_in.shape[1])
    report["recon"] = {k: {"shape": list(v.shape), "rms": float(np.sqrt(np.mean(v ** 2)))} for k, v in outs.items()}
    for label in ("polyphase", "soxr_hq"):
        a, b = base, outs[label]
        n = min(a.shape[1], b.shape[1])
        d = a[:, :n] - b[:, :n]
        mx = float(np.abs(d).max())
        pos = int(np.abs(d).max(axis=0).argmax())
        report[label] = {
            "vs_sinc_rms_diff": float(np.sqrt(np.mean(d ** 2))),
            "vs_sinc_rms_ratio": float(np.sqrt(np.mean(b[:, :n] ** 2)) / np.sqrt(np.mean(a[:, :n] ** 2))),
            "max_abs_diff": mx,
            "max_abs_diff_sample": pos,
            "first16_sinc": [round(float(v), 6) for v in a[0, :16]],
            "first16_other": [round(float(v), 6) for v in b[0, :16]],
        }
        # where in the file: 100 ms blocks, rms of the difference per block
        blk = 4410
        blocks = []
        for s in range(0, n - blk + 1, blk):
            seg = d[:, s:s + blk]
            blocks.append(round(float(np.sqrt(np.mean(seg ** 2))), 8))
        report[label]["diff_rms_per_100ms"] = blocks
        print("DIFF %-12s rms=%.8e ratio=%.6f maxabs=%.3e at_sample=%d"
              % (label, report[label]["vs_sinc_rms_diff"], report[label]["vs_sinc_rms_ratio"], mx, pos), flush=True)
        print("DIFF %-12s per100ms=%s" % (label, blocks), flush=True)
except Exception:
    report["error"] = traceback.format_exc()
    traceback.print_exc()

os.makedirs("ci-results-synth", exist_ok=True)
json.dump(report, open("ci-results-synth/synth.json", "w"), indent=1)
open("ci-results-synth/report.txt", "w").write(json.dumps(
    {k: v for k, v in report.items() if k not in ("polyphase", "soxr_hq")}, indent=1) + "\n" +
    json.dumps({k: report.get(k) for k in ("polyphase", "soxr_hq")}, indent=1) + "\n")
print("DONE", flush=True)
