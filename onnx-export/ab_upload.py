#!/usr/bin/env python3
"""Upload the A/B files to a public Hugging Face repo."""
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

REPO = os.environ.get("HF_REPO", "alklaf-audio/alfareed-ab-test")
FILES = ("vocals-overlap50.wav", "vocals-overlap25.wav", "original.wav",
         "SOURCE-AND-LICENSE.txt", "report.txt", "sha256.txt")

token = os.environ.get("HF_TOKEN", "").strip()
if not token:
    print("HF_TOKEN is empty: skipping the upload")
    sys.exit(0)

os.chdir(os.environ.get("OUTDIR", "out"))
present = [f for f in FILES if Path(f).is_file()]
if not present:
    print("nothing to upload")
    sys.exit(1)

api = HfApi(token=token)
print("HF account:", api.whoami().get("name"))

target = REPO
prefix = ""
try:
    api.create_repo(repo_id=REPO, repo_type="model", private=False, exist_ok=True)
    print("HF repo ready: %s" % REPO)
except Exception as e:  # noqa: BLE001
    print("HF CREATE FAILED for %s: %s: %s" % (REPO, type(e).__name__, str(e)[:300]))
    target = os.environ.get("HF_FALLBACK_REPO", "alklaf-audio/alfareed-separation-onnx")
    prefix = os.environ.get("HF_FALLBACK_PREFIX", "ab-test/")
    print("HF FALLBACK: uploading to %s under %s" % (target, prefix))

for name in present:
    print("uploading %s -> %s%s (%d bytes)" % (name, prefix, name, Path(name).stat().st_size), flush=True)
    api.upload_file(path_or_fileobj=name, path_in_repo=prefix + name, repo_id=target,
                    repo_type="model", commit_message="Add %s%s" % (prefix, name))
    print("uploaded %s%s" % (prefix, name), flush=True)
info = api.model_info(target, files_metadata=True)
for sib in info.siblings:
    print("HF FILE %s size=%s" % (sib.rfilename, getattr(sib, "size", None)))
print("HF URL https://huggingface.co/%s" % target)
