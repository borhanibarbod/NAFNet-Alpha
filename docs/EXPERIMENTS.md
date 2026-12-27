# Fine-tuning and evaluation

## Validation protocol

The validation loader grouped 1,000 patches into 125 batches of eight. Each epoch used the first 50 batches (400 patches) for validation. The final evaluation used the first 100 batches (800 patches). Both loaders applied random flips and rotations.

| Run | Epochs | Target noise cap | Initial learning rate | PSNR at 0 / 0.5 / 1 (dB) |
| --- | ---: | ---: | ---: | --- |
| A | 5 | 0.30 | 0.00002 | 42.58 / 40.46 / 37.13 |
| B | 3 | 0.45 | 0.00001 | 42.60 / 38.85 / 34.64 |

Experiment B started from the third epoch of A and used a fresh AdamW optimizer. The learning rate, training duration and noise cap all changed, so the results do not isolate the effect of the noise cap.

## Evaluate a compatible checkpoint

Follow [the data protocol](DATASET.md) and use a new output directory for every run.

```bash
python -m src.experiment --student checkpoints/EXPB_FINAL_a0_42.60.pth --val data/val --output outputs/eval
```

The script writes filenames, sample count, per-patch PSNR and mean PSNR to `metrics.json`. It evaluates every supplied pair without random transforms, so its results may differ from the table.

## Fine-tune from supplied weights

Supply a pretrained NAFNet-Alpha checkpoint as `teacher.pth` and prepare paired patches as described in [Data and evaluation](DATASET.md). The published weights cover Experiment B only. These commands start a new experiment with your own teacher and save one checkpoint per epoch.

```bash
python -m src.experiment --stage A --teacher teacher.pth --student teacher.pth --train data/train --val data/val --output outputs/a
python -m src.experiment --stage B --teacher teacher.pth --student outputs/a/A-3.pth --train data/train --val data/val --output outputs/b
```

Each batch samples alpha uniformly. The target mixes clean and noisy RGB using the stage cap times alpha. Training combines L1 loss, 0.01 times the mean absolute difference of orthonormal real FFTs, and L1 agreement with the frozen teacher at zero. The script uses full precision, paired augmentation, gradient clipping and a cosine learning rate schedule. The published experiments used CUDA mixed precision.

## Real-photo comparisons

In a fresh Colab runtime, run the demo setup first, then run these lines in separate cells.

```python
%pip install bm3d scikit-image scipy pandas requests
%run {NAF_DIR}/scripts/compare_all_models.py
```

The optional script uses BM3D and downloads third-party DnCNN weights from KAIR. Inspect the run log for skipped methods. Its PSNR and SSIM use the **noisy input** as reference, so higher values indicate similarity to the input. Do not rank restoration quality using these scores.
