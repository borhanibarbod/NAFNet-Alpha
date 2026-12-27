"""Fetch and verify the published Experiment B weights."""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from shutil import copyfileobj

import torch

from .model import NAFNetAlpha

NAME = "EXPB_FINAL_a0_42.60.pth"
URL = "https://github.com/borhanibarbod/NAFNet-Alpha/releases/download/v1.0/" + NAME
SHA256 = "8ab152dbe1ca677b5df7355cd8324eff24af5a12689fc38da24eae903bc1d6b8"
DEFAULT = Path(__file__).resolve().parents[1] / "checkpoints" / NAME


def verify(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError(f"Unexpected SHA-256 for {path}. Check the v1.0 asset.")


def download(path=DEFAULT):
    path = Path(path)
    if path.exists():
        verify(path)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        with urlopen(URL, timeout=90) as response, tmp.open("wb") as out:
            copyfileobj(response, out)
        verify(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def load_model(path=DEFAULT, device="cpu"):
    if Path(path).name == NAME:
        verify(path)
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = NAFNetAlpha(width=32)
    model.load_state_dict(data.get("model_state", data), strict=True)
    if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError("Non-finite model weights")
    return model.eval().to(device)


if __name__ == "__main__":
    print(download())
