from pathlib import Path
import subprocess
import sys
import tempfile

NAF_DIR = tempfile.mkdtemp(prefix="nafnet-")
repo = "https://github.com/borhanibarbod/NAFNet-Alpha.git"
revision = "386f11e2b01ee22b697da4104aff3bb06fe36ef1"
for command in (["init", "-q"], ["fetch", "--depth=1", repo, revision], ["checkout", "--detach", "FETCH_HEAD"]):
    subprocess.run(["git", "-C", NAF_DIR, *command], check=True)
sys.path.insert(0, NAF_DIR)
from src.weights import download, load_model
from src.model import run_model, collect_images, resize_for_inference
CKPT = download()

import torch
from PIL import Image
from google.colab import files

device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model(CKPT, device)
uploaded = files.upload()
if uploaded:
    with Image.open(next(iter(uploaded))) as img:
        run_model(model, img, alpha=0.2).save("/content/result.png")
    files.download("/content/result.png")
