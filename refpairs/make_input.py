#!/usr/bin/env python3
"""Cut the 3 s reference clip: public-domain LibriVox speech, 44.1 kHz mono, peak 0.89.

Source: archive.org item 3sciencefictionstoriesbylesterdelray_1603_librivox,
chapter 1, public domain (CC Public Domain Mark 1.0).  Same recording the
DeepFilterNet reference used, longer window and at the pipeline's 44.1 kHz.
"""
import subprocess
import sys

import numpy as np
import soundfile as sf

SRC = sys.argv[1]
OUT = sys.argv[2]
START = "96.90"
DUR = "3.0"

subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", START, "-t", DUR,
                "-i", SRC, "-ar", "44100", "-ac", "1", "-c:a", "pcm_f32le", "/tmp/refpairs_raw.wav"],
               check=True)
x, sr = sf.read("/tmp/refpairs_raw.wav", dtype="float32")
assert sr == 44100, sr
peak = float(np.abs(x).max())
x = x / max(1e-9, peak) * 0.89
sf.write(OUT, x, 44100, subtype="FLOAT")
info = sf.info(OUT)
print("INPUT %s sr=%d frames=%d dur=%.3fs peak=%.3f rms=%.6f subtype=%s"
      % (OUT, info.samplerate, info.frames, info.frames / info.samplerate,
         float(np.abs(x).max()), float(np.sqrt(np.mean(x ** 2))), info.subtype), flush=True)
