#!/usr/bin/env python3
"""Produce reference vectors from the official DeepFilterNet (libDF) implementation.

Input: a short 48 kHz mono speech wav.
Output:
  df-input.wav             the exact input the model saw (48 kHz mono)
  df-enhanced.wav          official enhanced output (enhance(), pad=True)
  feat_erb.npy             [1,1,frames,32]  float32   (libDF layout)
  feat_spec.npy            [1,2,frames,96]  float32   (re/im first, for the Kotlin front-end)
  feat_spec_libdf.npy      [1,1,frames,96,2] float32  (exactly what libDF returns)
  spec.npy                 [1,2,frames,481] float32   (full STFT, re/im first)
  constants.json, dump.txt
"""
import json
import os
import sys

import numpy as np


def main():
    src = sys.argv[1]
    outdir = sys.argv[2] if len(sys.argv) > 2 else "out"
    os.makedirs(outdir, exist_ok=True)

    from df.enhance import df_features, enhance, init_df, load_audio, save_audio
    from df.model import ModelParams
    from df.utils import get_norm_alpha
    from df.version import version as df_version

    model, df_state, suffix = init_df(log_level="ERROR")
    sr = df_state.sr()
    audio, meta = load_audio(src, sr=sr)
    if audio.dim() == 1:
        audio = audio.unsqueeze(0)
    audio = audio[:1]                      # mono
    n = audio.shape[-1]
    print("INPUT file=%s sr=%d channels=%d samples=%d seconds=%.3f model=%s"
          % (os.path.basename(src), sr, audio.shape[0], n, n / sr, suffix), flush=True)
    save_audio(os.path.join(outdir, "df-input.wav"), audio, sr)

    p = ModelParams()
    nb_df = int(getattr(model, "nb_df", getattr(model, "df_bins", p.nb_df)))
    spec, erb_feat, spec_feat = df_features(audio, df_state, nb_df)
    spec_raw = spec.numpy().astype(np.float32)          # (1,1,T,481,2)
    erb = erb_feat.numpy().astype(np.float32)           # (1,1,T,32)
    spc_raw = spec_feat.numpy().astype(np.float32)      # (1,1,T,96,2)
    # re/im first, the layout the Kotlin front-end expects
    spc = np.transpose(spc_raw[0, 0], (2, 0, 1))[None]  # (1,2,T,96)
    spec_reim = np.transpose(spec_raw[0, 0], (2, 0, 1))[None]  # (1,2,T,481)

    np.save(os.path.join(outdir, "feat_erb.npy"), erb)
    np.save(os.path.join(outdir, "feat_spec.npy"), spc)
    np.save(os.path.join(outdir, "feat_spec_libdf.npy"), spc_raw)
    np.save(os.path.join(outdir, "spec.npy"), spec_reim)
    print("SHAPES feat_erb=%s feat_spec=%s feat_spec_libdf=%s spec=%s frames=%d"
          % (tuple(erb.shape), tuple(spc.shape), tuple(spc_raw.shape), tuple(spec_reim.shape),
             erb.shape[2]), flush=True)

    enhanced = enhance(model, df_state, audio.clone())
    save_audio(os.path.join(outdir, "df-enhanced.wav"), enhanced, sr)
    e = enhanced.numpy()
    print("ENHANCED samples=%d peak=%.4f rms=%.5f input_rms=%.5f"
          % (e.shape[-1], float(np.max(np.abs(e))), float(np.sqrt(np.mean(e ** 2))),
             float(np.sqrt(np.mean(audio.numpy() ** 2)))), flush=True)

    widths = [int(w) for w in df_state.erb_widths()]
    consts = {
        "implementation": "DeepFilterNet %s, official python package using libdf" % df_version,
        "model": suffix,
        "sample_rate": int(sr),
        "fft_size": int(df_state.fft_size()),
        "hop_size": int(df_state.hop_size()),
        "bins": int(df_state.fft_size()) // 2 + 1,
        "nb_erb_bands": len(widths),
        "erb_widths": widths,
        "nb_deep_bins": nb_df,
        "norm_alpha_wnorm": float(get_norm_alpha(False)),
        "frames": int(erb.shape[2]),
        "input_samples": int(n),
        "input_seconds": n / sr,
        "frames_formula": "frames = samples // hop_size (no extra frame for this length)",
        "shapes": {
            "feat_erb": [1, 1, int(erb.shape[2]), 32],
            "feat_spec": [1, 2, int(spc.shape[2]), nb_df],
            "feat_spec_libdf": [1, 1, int(spc_raw.shape[2]), nb_df, 2],
            "spec": [1, 2, int(spec_reim.shape[2]), 481],
        },
        "layout": {
            "feat_erb": "[channel, 1, frame, 32] ERB band energies after erb_norm",
            "feat_spec": "[channel, re/im, frame, 96] low 96 bins after unit_norm; re at index 0",
            "feat_spec_libdf": "same numbers as libDF returns them: [channel, 1, frame, 96, re/im]",
            "spec": "[channel, re/im, frame, 481] full STFT, unnormalised",
        },
    }
    with open(os.path.join(outdir, "constants.json"), "w") as f:
        json.dump(consts, f, indent=2)

    lines = ["DeepFilterNet / libDF reference vectors", ""]
    for k, v in consts.items():
        lines.append("%-20s %s" % (k, v))
    lines.append("")
    lines.append("feat_erb first 3 frames, 32 bands each:")
    for t in range(min(3, erb.shape[2])):
        lines.append("  frame %d: %s" % (t, " ".join("%.6f" % x for x in erb[0, 0, t])))
    lines.append("")
    lines.append("feat_spec first 2 frames, 96 bins, re/im interleaved (192 numbers):")
    for t in range(min(2, spc.shape[2])):
        lines.append("  frame %d: %s" % (t, " ".join("%.6f" % x for x in spc[0, :, t].reshape(-1))))
    lines.append("")
    lines.append("spec first frame, 481 bins, re/im interleaved (962 numbers):")
    if spec_reim.shape[2] > 0:
        lines.append("  frame 0: %s" % " ".join("%.6f" % x for x in spec_reim[0, :, 0].reshape(-1)))
    step = sr // 4
    prof = []
    for i in range(0, min(n, e.shape[-1]), step):
        ai = float(np.sqrt(np.mean(audio.numpy()[0, i:i + step] ** 2)))
        ei = float(np.sqrt(np.mean(e[0, i:i + step] ** 2)))
        prof.append("%.2fs in %.4f out %.4f" % (i / sr, ai, ei))
    lines.append("")
    lines.append("input vs enhanced rms every 0.25 s:")
    lines.extend("  " + x for x in prof)
    with open(os.path.join(outdir, "dump.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("DUMP written", flush=True)
    print("OK", flush=True)


if __name__ == "__main__":
    main()
