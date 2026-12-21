"""Build a device-comparison reference: one 8 s mix and the six stems demucs makes of it.

The stems come from HTDemucs.forward on exactly 352,800 samples, which is the same path
the ONNX graph takes (one segment, no shift, no overlap), so a device run can be compared
against these files stem by stem.

Source audio: Josh Woodward, "The Box", from the album Sandcastles (CC BY 4.0),
archive.org item josh-woodward-sandcastles.
"""
import hashlib
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch

CKPT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/htdemucs_6s.th"
SRC_URL = "https://archive.org/download/josh-woodward-sandcastles/JoshWoodward-TheBox.mp3"
SEGMENT_SECONDS = 8.0
SR = 44100
LENGTH = int(round(SEGMENT_SECONDS * SR))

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
    m.segment = SEGMENT_SECONDS
    m.use_train_segment = True
    return m


def main():
    import subprocess
    src = "/tmp/ref_source.mp3"
    if not os.path.exists(src):
        subprocess.run(["curl", "-sSL", "--retry", "3", "-o", src, SRC_URL], check=True)
    print("SOURCE %s bytes=%d" % (src, os.path.getsize(src)), flush=True)

    audio, sr = sf.read(src, dtype="float32", always_2d=True)
    print("DECODED sr=%d shape=%s" % (sr, audio.shape), flush=True)
    if sr != SR:
        import librosa
        audio = librosa.resample(audio.T, orig_sr=sr, target_sr=SR).T
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]
    audio = np.asarray(audio, dtype=np.float32)

    # the loudest 8 s window: a section where every instrument is playing
    hop = SR
    n = (audio.shape[0] - LENGTH) // hop + 1
    rms = np.array([np.sqrt((audio[i * hop:i * hop + LENGTH] ** 2).mean()) for i in range(n)])
    start = int(np.argmax(rms)) * hop
    mix = np.ascontiguousarray(audio[start:start + LENGTH].T)          # [2, L]
    print("WINDOW start=%.2f s rms=%.5f shape=%s" % (start / SR, float(rms.max()), mix.shape), flush=True)

    os.makedirs("/tmp/ref", exist_ok=True)
    sf.write("/tmp/ref/mix.wav", mix.T, SR, subtype="FLOAT")

    torch.manual_seed(0)
    m = load(CKPT)
    x = torch.from_numpy(mix)[None]
    with torch.no_grad():
        stems = m(x)
    stems = stems.numpy()
    print("STEMS shape=%s" % (stems.shape,), flush=True)

    files = {"mix": "/tmp/ref/mix.wav"}
    for i, name in enumerate(m.sources):
        path = "/tmp/ref/%s.wav" % name
        sf.write(path, stems[0, i].T, SR, subtype="FLOAT")
        files[name] = path

    report = {"source_url": SRC_URL, "source_license": "CC BY 4.0 (Josh Woodward, Sandcastles)",
              "window_start_seconds": start / SR, "samplerate": SR, "samples": LENGTH,
              "sources": list(m.sources),
              "checkpoint_sha256": sha256(CKPT), "files": {}}
    for name, path in files.items():
        info = sf.info(path)
        rms = float(np.sqrt((sf.read(path, dtype="float32")[0] ** 2).mean()))
        report["files"][name] = {"path": path, "bytes": os.path.getsize(path),
                                 "sha256": sha256(path), "frames": info.frames,
                                 "channels": info.channels, "subtype": info.subtype, "rms": rms}
        print("FILE %-8s bytes=%d frames=%d sha=%s rms=%.5f"
              % (name, os.path.getsize(path), info.frames, report["files"][name]["sha256"][:16], rms),
              flush=True)

    os.makedirs("ci-results-demucs", exist_ok=True)
    json.dump(report, open("ci-results-demucs/ref_files.txt", "w"), indent=1)
    print("wrote ci-results-demucs/ref_files.txt", flush=True)


main()
