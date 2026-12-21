#!/usr/bin/env python3
"""Run the pack's own dereverb_engine.py on a 21 s and a 40 s clip.

The engine is the program's own file, downloaded from the release asset; nothing here
reproduces its decode loop. This script only builds the two input clips, calls the
engine exactly as the app does, and measures what came back.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import wave

import numpy as np

SR = 48000
PACK_URL = ("https://github.com/Mohamed1000578/alfareed-app/releases/download/"
            "extras-dereverb-7/alfareed-extras-dereverb-7.zip")
PACK_SHA = "967f9ab35760fbc838cc445629a693d8a88769fa3e0a5c3acba6f7f359f3bd0b"
SRC_URL = ("https://archive.org/download/3sciencefictionstoriesbylesterdelray_1603_librivox/"
           "3sciencefictionsstoriesbylesterdelray_01_delray_128kb.mp3")
CKPT_URL = "https://huggingface.co/alibabasglab/MossFormer2_SE_48K/resolve/main/last_best_checkpoint.pt"
OUTDIR = "ci-results-engine"
CLIPS = [21.0, 40.0]


def sh(cmd, **kw):
    print("RUN", " ".join(cmd) if isinstance(cmd, list) else cmd, flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.stdout:
        print(r.stdout[-3000:], flush=True)
    if r.stderr:
        print("STDERR", r.stderr[-2000:], flush=True)
    return r


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ the pack
pack_dir = "/tmp/pack"
zip_path = "/tmp/alfareed-extras-dereverb-7.zip"
if not os.path.exists(zip_path):
    sh(["curl", "-sL", "--retry", "3", "-o", zip_path, PACK_URL])
pack_sha = sha256(zip_path)
print("PACK bytes=%d sha256=%s" % (os.path.getsize(zip_path), pack_sha), flush=True)
assert pack_sha == PACK_SHA, "pack sha mismatch: %s" % pack_sha
shutil.rmtree(pack_dir, ignore_errors=True)
os.makedirs(pack_dir, exist_ok=True)
sh(["unzip", "-o", "-q", zip_path, "-d", pack_dir])
engine = os.path.join(pack_dir, "dereverb_engine.py")
assert os.path.exists(engine), engine
print("ENGINE sha256=%s bytes=%d" % (sha256(engine), os.path.getsize(engine)), flush=True)

ckpt = "/tmp/moss_ckpt.pt"
if not os.path.exists(ckpt):
    sh(["curl", "-sL", "--retry", "3", "-o", ckpt, CKPT_URL])
print("CKPT bytes=%d" % os.path.getsize(ckpt), flush=True)

# ------------------------------------------------------------------ source audio
mp3 = "/tmp/librivox128.mp3"
if not os.path.exists(mp3):
    sh(["curl", "-sL", "--retry", "3", "-o", mp3, SRC_URL])
print("MP3 bytes=%d" % os.path.getsize(mp3), flush=True)
import soundfile as sf  # noqa: E402

src_wav = "/tmp/src48.wav"
if not os.path.exists(src_wav):
    decoded = None
    try:
        data, sr0 = sf.read(mp3, dtype="float32", always_2d=False)
        data = np.asarray(data, dtype=np.float32)
        if data.ndim > 1:
            data = data.mean(axis=1)
        data = data.reshape(-1)
        if sr0 != SR:
            import librosa
            data = librosa.resample(data, orig_sr=sr0, target_sr=SR)
        sf.write(src_wav, data, SR, subtype="FLOAT")
        decoded = "soundfile sr_in=%d" % sr0
    except Exception as e:  # noqa: BLE001
        print("DECODE soundfile failed: %s: %s" % (type(e).__name__, str(e)[:200]), flush=True)
    if decoded is None:
        if not shutil.which("ffmpeg"):
            raise SystemExit("no mp3 decoder available")
        r = sh(["ffmpeg", "-v", "error", "-y", "-i", mp3, "-ac", "1", "-ar", str(SR),
                "-c:a", "pcm_f32le", src_wav])
        if r.returncode != 0:
            raise SystemExit("ffmpeg failed")
        decoded = "ffmpeg"
    print("DECODE %s" % decoded, flush=True)

src, sr = sf.read(src_wav, dtype="float32")
assert sr == SR, sr
src = np.asarray(src, dtype=np.float32).reshape(-1)
print("SOURCE samples=%d dur=%.3f s" % (src.shape[0], src.shape[0] / SR), flush=True)

# find the longest stretch of continuous speech so both clips are clean speech
hop = SR // 2
n_fr = src.shape[0] // hop
rms = np.sqrt(np.mean(src[: n_fr * hop].reshape(n_fr, hop) ** 2, axis=1))
speech = rms >= 0.02
best_start, best_len, cur_start, cur_len = 0, 0, None, 0
for i, s in enumerate(speech):
    if s:
        if cur_start is None:
            cur_start, cur_len = i, 0
        cur_len += 1
        if cur_len > best_len:
            best_len, best_start = cur_len, cur_start
    else:
        cur_start, cur_len = None, 0
start_s = best_start * 0.5 + 1.0
print("SPEECH-RUN start=%.1fs length=%.1fs (threshold rms>=0.02 over 0.5 s frames)"
      % (start_s, best_len * 0.5), flush=True)
if best_len * 0.5 < max(CLIPS) + 2:
    # fall back to the loudest 60 s window
    win = int(60 / 0.5)
    energy = np.convolve(rms, np.ones(win), "valid")
    start_s = float(np.argmax(energy)) * 0.5
    print("SPEECH-RUN too short, falling back to loudest window at %.1fs" % start_s, flush=True)

start = int(round(start_s * SR))
report = {"pack": {"url": PACK_URL, "bytes": os.path.getsize(zip_path), "sha256": pack_sha,
                   "engine_sha256": sha256(engine), "pack_version": open(
                       os.path.join(pack_dir, "alfareed_pack_version.txt")).read().strip()},
          "source": {"url": SRC_URL, "bytes": os.path.getsize(mp3), "clip_start_s": start_s},
          "sr": SR, "runs": {}}

# ------------------------------------------------------------------ the runs
for secs in CLIPS:
    tag = "%d" % int(secs)
    n = int(round(secs * SR))
    clip = np.ascontiguousarray(src[start:start + n], dtype=np.float32)
    assert clip.shape[0] == n, (clip.shape[0], n)
    in_wav = "/tmp/in_%s.wav" % tag
    out_wav = "/tmp/out_%s.wav" % tag
    sf.write(in_wav, clip, SR, subtype="FLOAT")
    print("CLIP %s s samples=%d in=%s" % (tag, n, in_wav), flush=True)
    r = subprocess.run([sys.executable, engine, "--in", in_wav, "--out", out_wav,
                        "--model", ckpt, "--pack", pack_dir],
                       capture_output=True, text=True)
    log = (r.stdout or "") + "\n--stderr--\n" + (r.stderr or "")
    open("/tmp/engine_%s.log" % tag, "w").write(log)
    print("ENGINE rc=%d" % r.returncode, flush=True)
    for line in (r.stdout or "").splitlines():
        if line.startswith(("START", "PACK", "STEP", "READY", "PROC", "TIME", "ERR", "PCT 100")):
            print("  ", line, flush=True)
    entry = {"in_samples": n, "in_seconds": n / SR, "engine_rc": r.returncode,
             "engine_log_tail": log.strip().splitlines()[-25:]}
    if r.returncode != 0 or not os.path.exists(out_wav):
        entry["error"] = "engine failed"
        report["runs"][tag] = entry
        continue
    out, osr = sf.read(out_wav, dtype="float32")
    out = np.asarray(out, dtype=np.float32).reshape(-1)
    n_out = out.shape[0]
    absx = np.abs(out)
    tails = {}
    for label, thr in (("exact_zero", 0.0), ("le_1e-6", 1e-6), ("le_1e-5", 1e-5),
                       ("le_1e-4", 1e-4), ("le_1e-3", 1e-3), ("le_0.01", 0.01)):
        if thr == 0.0:
            hit = absx <= 0.0
        else:
            hit = absx <= thr
        # trailing run only
        idx = n_out
        while idx > 0 and hit[idx - 1]:
            idx -= 1
        tails[label] = n_out - idx
    entry.update({
        "out_samples": n_out, "out_seconds": n_out / SR,
        "len_diff_samples": n_out - n, "len_diff_seconds": (n_out - n) / SR,
        "in_rms": float(np.sqrt(np.mean(clip ** 2))),
        "out_rms": float(np.sqrt(np.mean(out ** 2))),
        "in_peak": float(np.abs(clip).max()), "out_peak": float(absx.max()),
        "tail_silence_samples": tails,
        "tail_silence_seconds": {k: v / SR for k, v in tails.items()},
        "out_sha256": sha256(out_wav),
        "in_sha256": sha256(in_wav),
    })
    report["runs"][tag] = entry
    print("RESULT %ss in=%d out=%d diff=%d tail(<=1e-4)=%d samples (%.4f s) rms %.5f -> %.5f"
          % (tag, n, n_out, n_out - n, tails["le_1e-4"], tails["le_1e-4"] / SR,
             entry["in_rms"], entry["out_rms"]), flush=True)

os.makedirs(OUTDIR, exist_ok=True)
json.dump(report, open(os.path.join(OUTDIR, "report.json"), "w"), indent=1)
print("DONE", flush=True)
