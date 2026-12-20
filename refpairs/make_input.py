#!/usr/bin/env python3
"""Cut the 3 s reference clip: public-domain LibriVox speech, 44.1 kHz mono, peak 0.89.

Source: archive.org item 3sciencefictionstoriesbylesterdelray_1603_librivox,
chapter 1, public domain (CC Public Domain Mark 1.0).  Same recording the
DeepFilterNet reference used, longer window and at the pipeline's 44.1 kHz.

Decoding: soundfile first (libsndfile reads mp3), ffmpeg only if that fails.
Resampling: soxr (the same library pymss uses).
"""
import subprocess
import sys

import numpy as np
import soundfile as sf

SRC = sys.argv[1]
OUT = sys.argv[2]
START = 96.90
DUR = 3.0
TARGET = 44100

x = None
try:
    data, sr = sf.read(SRC, dtype="float32", always_2d=True)
    x = data.mean(axis=1)
    print("decoded with soundfile sr=%d frames=%d" % (sr, len(x)), flush=True)
except Exception as exc:  # noqa: BLE001
    print("soundfile could not decode (%s); using ffmpeg" % exc, flush=True)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", SRC,
                    "-ar", str(TARGET), "-ac", "1", "-c:a", "pcm_f32le", "/tmp/refpairs_src.wav"],
                   check=True)
    x, sr = sf.read("/tmp/refpairs_src.wav", dtype="float32")
    print("decoded with ffmpeg sr=%d frames=%d" % (sr, len(x)), flush=True)

if sr != TARGET:
    import soxr
    x = soxr.resample(x, sr, TARGET).astype(np.float32)
    print("resampled %d -> %d" % (sr, TARGET), flush=True)

a = int(round(START * TARGET))
b = a + int(round(DUR * TARGET))
seg = np.asarray(x[a:b], dtype=np.float32)
assert len(seg) == int(round(DUR * TARGET)), len(seg)
seg = seg / max(1e-9, float(np.abs(seg).max())) * 0.89
sf.write(OUT, seg, TARGET, subtype="FLOAT")
info = sf.info(OUT)
print("INPUT %s sr=%d frames=%d dur=%.3fs peak=%.3f rms=%.6f subtype=%s"
      % (OUT, info.samplerate, info.frames, info.frames / info.samplerate,
         float(np.abs(seg).max()), float(np.sqrt(np.mean(seg ** 2))), info.subtype), flush=True)
