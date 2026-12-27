"""Portable fine-tuning and full-set evaluation on paired uint8 HWC patches."""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .weights import load_model


class Pairs(Dataset):
    def __init__(self, root, train=False):
        self.train = train
        self.root = Path(root)
        self.names = sorted(p.name for p in (self.root / "input").glob("*.npy"))
        if not self.names or self.names != sorted(p.name for p in (self.root / "target").glob("*.npy")):
            raise ValueError("Expected matching .npy filenames in input/ and target/")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        pair = []
        for folder in ("input", "target"):
            a = np.load(self.root / folder / self.names[index], allow_pickle=False)
            if a.dtype != np.uint8 or a.shape != (256, 256, 3):
                raise ValueError("Expected uint8 RGB patches of size 256 x 256")
            pair.append(torch.from_numpy(a).permute(2, 0, 1).float() / 255)
        if self.train:
            for axis in (2, 1):
                if random.random() < 0.5:
                    pair = [t.flip(axis) for t in pair]
            k = random.randrange(4)
            pair = [t.rot90(k, (1, 2)) for t in pair]
        return tuple(pair)


@torch.no_grad()
def evaluate(model, batches, device):
    model.eval()
    scores = {a: [] for a in (0., 0.5, 1.)}
    for noisy, clean in batches:
        noisy, clean = noisy.to(device), clean.to(device)
        for alpha, values in scores.items():
            y = model(noisy, noisy.new_full((len(noisy), 1), alpha))
            mse = (y - clean).square().mean((1, 2, 3))
            if not torch.isfinite(mse).all():
                raise ValueError("Non-finite model output")
            values.extend((-10 * mse.log10()).tolist())
    if not scores[0.]:
        raise ValueError("Empty evaluation set")
    return scores


def objective(model, teacher, noisy, clean, cap):
    alpha = torch.rand(len(noisy), 1, device=noisy.device)
    zero = torch.zeros_like(alpha)
    target = torch.lerp(clean, noisy, (cap * alpha).view(-1, 1, 1, 1))
    pred = model(noisy, alpha)
    with torch.no_grad():
        reference = teacher(noisy, zero)
    fft = torch.fft.rfft2(pred, norm="ortho") - torch.fft.rfft2(target, norm="ortho")
    return F.l1_loss(pred, target) + 0.01 * fft.abs().mean() + F.l1_loss(model(noisy, zero), reference)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val", type=Path, required=True)
    p.add_argument("--student", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stage", choices=["A", "B"])
    p.add_argument("--teacher")
    p.add_argument("--train", type=Path)
    p.add_argument("--batch", type=int, default=8)
    args = p.parse_args()
    if args.stage and (not args.teacher or not args.train or args.train.resolve() == args.val.resolve()):
        p.error("Training requires a teacher and a separate train directory")
    if not args.stage and (args.teacher or args.train):
        p.error("Specify --stage A or B for training")
    random.seed(42)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    val = Pairs(args.val)
    batches = DataLoader(val, batch_size=args.batch)
    model = load_model(args.student, device)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.stage:
        teacher = load_model(args.teacher, device).requires_grad_(False)
        train = DataLoader(Pairs(args.train, train=True), batch_size=args.batch, shuffle=True)
        epochs, cap, lr = (5, 0.30, 2e-5) if args.stage == "A" else (3, 0.45, 1e-5)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        for epoch in range(epochs):
            model.train()
            opt.param_groups[0]["lr"] = 1e-6 + (lr - 1e-6) * (1 + math.cos(math.pi * epoch / epochs)) / 2
            for noisy, clean in train:
                opt.zero_grad(set_to_none=True)
                loss = objective(model, teacher, noisy.to(device), clean.to(device), cap)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            torch.save({"model_state": model.state_dict()}, args.output / f"{args.stage}-{epoch+1}.pth")
    scores = evaluate(model, batches, device)
    if any(len(v) != len(val) for v in scores.values()):
        raise RuntimeError("Incomplete evaluation")
    def valid_number(x):
        return x if math.isfinite(x) else "Infinity"
    report = {"count": len(val), "files": val.names, "stage": args.stage,
              "mean_psnr_db": {a: valid_number(float(np.mean(v))) for a, v in scores.items()},
              "per_patch_db": {a: list(map(valid_number, v)) for a, v in scores.items()}}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report["count"], report["mean_psnr_db"])


if __name__ == "__main__":
    main()
