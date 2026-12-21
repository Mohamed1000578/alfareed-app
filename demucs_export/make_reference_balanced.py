"""Find an 8 s window whose six demucs stems all carry signal, and save it as a reference.

The plain reference (demucs/ref) came from a track with no piano and no "other" layer, so
two of its six stems are silent and a device comparison only exercises four. This searches
several windows across two tracks and keeps the one where the weakest stem is strongest.

Source audio: Josh Woodward, album Sandcastles (CC BY 4.0), archive.org item
josh-woodward-sandcastles.
"""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf
import torch

CKPT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/htdemucs_6s.th"
SR = 44100
LENGTH = int(round(8.0 * SR))
TRACKS = [
    ("TheBox", "https://archive.org/download/josh-woodward-sandcastles/JoshWoodward-TheBox.mp3"),
    ("NewAgain", "https://archive.org/download/josh-woodward-sandcastles/JoshWoodward-NewAgain.mp3"),
    ("BetterDays", "https://archive.org/download/josh-woodward-sandcastles/JoshWoodward-BetterDays.mp3"),
]
CANDIDATES_PER_TRACK = 4
OUT = "/tmp/refb"

from demucs.htdemucs import HTDemucs


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(ckpt):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = HTDemucs(**ck["kwargs"])
    m.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    m.eval()
    for mod in m.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    m.segment = 8.0
    m.use_train_segment = True
    return m


def decode(name, url):
    path = "/tmp/src_%s.mp3" % name
    if not os.path.exists(path):
        subprocess.run(["curl", "-sSL", "--retry", "3", "-o", path, url], check=True)
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SR:
        import librosa
        audio = librosa.resample(audio.T, orig_sr=sr, target_sr=SR).T
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    audio = np.asarray(audio[:, :2], dtype=np.float32)
    print("TRACK %-10s sr=%d shape=%s" % (name, sr, audio.shape), flush=True)
    return audio


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    m = load(CKPT)
    best = None
    for name, url in TRACKS:
        audio = decode(name, url)
        total = audio.shape[0]
        starts = [int(total * f) for f in np.linspace(0.15, 0.85, CANDIDATES_PER_TRACK)]
        for st in starts:
            st = min(st, total - LENGTH - 1)
            mix = np.ascontiguousarray(audio[st:st + LENGTH].T)
            x = torch.from_numpy(mix)[None]
            with torch.no_grad():
                y = m(x).numpy()[0]
            rms = [float(np.sqrt((y[i] ** 2).mean())) for i in range(y.shape[0])]
            score = min(rms)
            print("CAND %-10s %.1fs min=%.5f rms=%s"
                  % (name, st / SR, score, " ".join("%.4f" % r for r in rms)), flush=True)
            if best is None or score > best["score"]:
                best = {"score": score, "track": name, "url": url, "start": st,
                        "mix": mix, "stems": y, "rms": rms}
    print("BEST track=%s start=%.1f s min_stem_rms=%.5f" % (best["track"], best["start"] / SR, best["score"]), flush=True)

    os.makedirs(OUT, exist_ok=True)
    sf.write(os.path.join(OUT, "mix.wav"), best["mix"].T, SR, subtype="FLOAT")
    files = {"mix": os.path.join(OUT, "mix.wav")}
    for i, sname in enumerate(m.sources):
        p = os.path.join(OUT, "%s.wav" % sname)
        sf.write(p, best["stems"][i].T, SR, subtype="FLOAT")
        files[sname] = p

    report = {"source_url": best["url"], "source_license": "CC BY 4.0 (Josh Woodward, Sandcastles)",
              "track": best["track"], "window_start_seconds": best["start"] / SR,
              "samplerate": SR, "samples": LENGTH, "sources": list(m.sources),
              "checkpoint_sha256": sha256(CKPT), "files": {}}
    for k, p in files.items():
        info = sf.info(p)
        arr, _ = sf.read(p, dtype="float32")
        rms = float(np.sqrt((arr ** 2).mean()))
        report["files"][k] = {"path": p, "bytes": os.path.getsize(p), "sha256": sha256(p),
                              "frames": info.frames, "channels": info.channels,
                              "subtype": info.subtype, "rms": rms}
        print("FILE %-7s bytes=%d frames=%d sha=%s rms=%.5f"
              % (k, os.path.getsize(p), info.frames, report["files"][k]["sha256"][:16], rms), flush=True)
    os.makedirs("ci-results-demucs", exist_ok=True)
    json.dump(report, open("ci-results-demucs/ref_balanced.txt", "w"), indent=1)
    print("wrote ci-results-demucs/ref_balanced.txt", flush=True)


main()
