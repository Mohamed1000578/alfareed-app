"""Upload the exported ONNX files to the Hugging Face model repo.

Runs inside GitHub Actions. The token comes from the HF_TOKEN secret and is
never printed. A missing token skips the upload instead of failing the run.
File names come from HF_FILES (comma separated), so a variant export can be
uploaded next to the canonical model without replacing it.
"""
import hashlib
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

MERGE = os.environ.get("HF_SHA_MERGE", "").strip()
if MERGE:
    from huggingface_hub import hf_hub_download

    existing = ""
    try:
        local_existing = hf_hub_download(repo_id=REPO, filename=MERGE, repo_type="model", token=token)
        existing = Path(local_existing).read_text()
    except Exception as e:  # noqa: BLE001
        print("no existing %s (%s); creating it" % (MERGE, type(e).__name__))
    remote_names = {remote for _, remote in targets}
    kept = [l for l in existing.splitlines() if l.strip() and l.split()[-1] not in remote_names]
    fresh = []
    for local, remote in targets:
        if not local.endswith(".onnx"):
            continue
        h = hashlib.sha256()
        with open(local, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        fresh.append("%s  %s" % (h.hexdigest(), remote))
    merged = "\n".join(kept + fresh) + "\n"
    Path(MERGE).write_text(merged)
    print("MERGED %s:" % MERGE)
    print(merged, flush=True)
    api.upload_file(path_or_fileobj=MERGE, path_in_repo=MERGE, repo_id=REPO, repo_type="model",
                    commit_message="Update %s" % MERGE)
    print("uploaded %s" % MERGE, flush=True)

info = api.model_info(REPO, files_metadata=True)
for sib in info.siblings:
    print("HF FILE %s size=%s" % (sib.rfilename, getattr(sib, "size", None)))
print("HF URL https://huggingface.co/%s" % REPO)
