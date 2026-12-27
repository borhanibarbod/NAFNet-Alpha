# Experiment notes and corrections

## What the original runs measured

The archived Colab run used 125 validation batches of eight. Epoch checks stopped after 50 batches (400 patches). Final checks stopped after 100 (800 patches). Both training and validation used random transformations. Earlier descriptions of 1,000 evaluated samples and augmentation-free validation were incorrect.

| Run | Epochs | Target noise cap | Initial learning rate | PSNR at 0 / 0.5 / 1 (dB) |
| --- | ---: | ---: | ---: | --- |
| A | 5 | 0.30 | 0.00002 | 42.58 / 40.46 / 37.13 |
| B | 3 | 0.45 | 0.00001 | 42.60 / 38.85 / 34.64 |

B started from A epoch 3, not A's final epoch. The recovered code initializes AdamW in both stages. The teacher log records 42.9879 dB, while the course report states 42.96 dB. The original teacher and evaluation inputs were unavailable to reconcile this difference. No precise teacher gap or single-factor causal effect is claimed.

## Evaluate a compatible checkpoint

Follow [the data protocol](DATASET.md) and use a new output directory for every run.

```bash
python -m src.experiment --student checkpoints/EXPB_FINAL_a0_42.60.pth --val data/val --output outputs/eval
```

The output includes filenames, counts and per-patch PSNR in metrics.json. New evaluations are separate from the historical scores.

## Fine-tune from supplied weights

This is a portable reconstruction of the A/B fine-tuning loop. It requires compatible starting weights, a frozen teacher and prepared pairs. The original teacher and intermediate A checkpoint are not distributed. The commands illustrate a new run, not exact reproduction of the release.

```bash
python -m src.experiment --stage A --teacher teacher.pth --student teacher.pth --train data/train --val data/val --output outputs/a
python -m src.experiment --stage B --teacher teacher.pth --student outputs/a/A-3.pth --train data/train --val data/val --output outputs/b
```

Each batch samples alpha uniformly. The target mixes clean and noisy RGB using the stage cap times alpha. Training combines L1 loss, 0.01 times the mean absolute difference of orthonormal real FFTs, and L1 agreement with the frozen teacher at zero. The reconstruction uses full precision, paired training augmentation, fresh AdamW per stage, gradient clipping and a cosine learning rate. The original used CUDA mixed precision. Stage 1 pretraining is outside this implementation.

## Real-photo comparisons

In a fresh Colab runtime, run the demo setup first, then run these lines in separate cells.

```python
%pip install bm3d scikit-image scipy pandas requests
%run {NAF_DIR}/scripts/compare_all_models.py
```

The optional script uses BM3D and downloads third-party DnCNN weights from KAIR. Inspect the run log for skipped methods. Its PSNR and SSIM use the **noisy input** as reference, so higher values indicate similarity to the input. Do not rank restoration quality using these scores.
