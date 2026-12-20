"""Upload the exported ONNX files to the Hugging Face model repo.

Runs inside GitHub Actions. The token comes from the HF_TOKEN secret and is
never printed. A missing token skips the upload instead of failing the run.
File names come from HF_FILES (comma separated), so a variant export can be
uploaded next to the canonical model without replacing it.
"""
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

REPO = os.environ.get("HF_REPO", "alklaf-audio/alfareed-separation-onnx")
FILES = tuple(f.strip() for f in os.environ.get(
    "HF_FILES", "model.onnx,model_int8.onnx,sha256.txt").split(",") if f.strip())

token = os.environ.get("HF_TOKEN", "").strip()
if not token:
    print("HF_TOKEN is empty: skipping the Hugging Face upload")
    sys.exit(0)

targets = []
for spec in FILES:
    local, _, remote = spec.partition(":")
    if Path(local).is_file():
        targets.append((local, remote or local))

if not targets:
    print("no model files found to upload")
    sys.exit(1)

api = HfApi(token=token)
who = api.whoami()
print("HF account:", who.get("name"))

api.create_repo(repo_id=REPO, repo_type="model", private=False, exist_ok=True)
for local, remote in targets:
    size = Path(local).stat().st_size
    print("uploading %s -> %s (%d bytes)" % (local, remote, size), flush=True)
    api.upload_file(
        path_or_fileobj=local,
        path_in_repo=remote,
        repo_id=REPO,
        repo_type="model",
        commit_message="Add %s from GitHub Actions" % remote,
    )
    print("uploaded %s" % remote, flush=True)

info = api.model_info(REPO, files_metadata=True)
for sib in info.siblings:
    print("HF FILE %s size=%s" % (sib.rfilename, getattr(sib, "size", None)))
print("HF URL https://huggingface.co/%s" % REPO)
