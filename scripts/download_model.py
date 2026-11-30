"""Unduh folder model dari Hugging Face Hub ke models/emotion-mt.

Model IndoBERT (~0,5 GB) melebihi batas 100 MB per file GitHub, sehingga disimpan di Hugging Face Hub.
Unggah sekali dari Colab:  huggingface-cli upload <user>/prdect-emotion-mt models/emotion-mt .
Unduh:                     HF_MODEL_REPO=<user>/prdect-emotion-mt python scripts/download_model.py
"""
import os
import sys

from huggingface_hub import snapshot_download

repo = os.getenv("HF_MODEL_REPO")
if not repo:
    sys.exit("Set environment variable HF_MODEL_REPO, contoh: HF_MODEL_REPO=nama-akun/prdect-emotion-mt")
path = snapshot_download(repo_id=repo, local_dir=os.getenv("MODEL_DIR", "models/emotion-mt"))
print("Model tersimpan di", path)
