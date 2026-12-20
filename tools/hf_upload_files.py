#!/usr/bin/env python3
"""Upload a list of files to a public Hugging Face repo, creating it if allowed.

Env:
  HF_FILES            comma separated local paths (required)
  HF_PREFIX           folder inside the repo (optional)
  HF_REPO             target repo (required)
  HF_FALLBACK_REPO    used when the token cannot create HF_REPO
  HF_FALLBACK_PREFIX  folder used with the fallback repo
  HF_TOKEN            write token
"""
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

token = os.environ.get("HF_TOKEN", "").strip()
if not token:
    print("HF_TOKEN is empty: skipping the upload")
    sys.exit(0)

files = [f.strip() for f in os.environ.get("HF_FILES", "").split(",") if f.strip()]
files = [f for f in files if Path(f).is_file()]
if not files:
    print("no files found to upload")
    sys.exit(1)

repo = os.environ.get("HF_REPO", "").strip()
prefix = os.environ.get("HF_PREFIX", "").strip()
if not repo:
    print("HF_REPO is empty")
    sys.exit(1)

api = HfApi(token=token)
print("HF account:", api.whoami().get("name"))

target, out_prefix = repo, prefix
try:
    api.create_repo(repo_id=repo, repo_type="model", private=False, exist_ok=True)
    print("HF repo ready: %s" % repo)
except Exception as e:  # noqa: BLE001
    print("HF CREATE FAILED for %s: %s: %s" % (repo, type(e).__name__, str(e)[:300]))
    target = os.environ.get("HF_FALLBACK_REPO", "alklaf-audio/alfareed-separation-onnx")
    out_prefix = os.environ.get("HF_FALLBACK_PREFIX", prefix)
    print("HF FALLBACK: uploading to %s under %s" % (target, out_prefix))

def _join(prefix, filename):
    """Prefix is a folder in the repo: join it with a real slash."""
    prefix = (prefix or "").strip().strip("/")
    return ("%s/%s" % (prefix, filename)) if prefix else filename


for f in files:
    name = _join(out_prefix, os.path.basename(f))
    print("uploading %s -> %s (%d bytes)" % (f, name, Path(f).stat().st_size), flush=True)
    api.upload_file(path_or_fileobj=f, path_in_repo=name, repo_id=target, repo_type="model",
                    commit_message="Add %s" % name)
    print("uploaded %s" % name, flush=True)

info = api.model_info(target, files_metadata=True)
for sib in info.siblings:
    print("HF FILE %s size=%s" % (sib.rfilename, getattr(sib, "size", None)))
print("HF URL https://huggingface.co/%s" % target)
