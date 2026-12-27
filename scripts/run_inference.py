"""Denoise a single image with the released model or a compatible local checkpoint."""
import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model import run_model
from src.weights import DEFAULT, load_model


def run(input_path, output_path, checkpoint_path=DEFAULT, alpha=0.20, max_side=1600):
    output = Path(output_path)
    if output.resolve() in (Path(input_path).resolve(), Path(checkpoint_path).resolve()):
        raise ValueError("Choose a separate output path")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(checkpoint_path, device)
    with Image.open(input_path) as image:
        result = run_model(model, image, alpha, device, max_side)
        print(f"{device}: {image.size} -> {result.size}, alpha={alpha}")
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", default=DEFAULT)
    parser.add_argument("--alpha", type=float, default=0.20)
    parser.add_argument("--max-side", type=int, default=1600, help="Longest side in pixels, 0 for native resolution")
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1 or args.max_side < 0:
        parser.error("Expected alpha in [0, 1] and a nonnegative max-side")
    run(args.input, args.output, args.checkpoint, args.alpha, args.max_side)
