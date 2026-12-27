# NAFNet-Alpha

Control how much grain remains in a smartphone photo with one parameter. The same PyTorch model can produce a smoother image or retain more of the texture in the original.

[Open in Colab](https://colab.research.google.com/github/borhanibarbod/NAFNet-Alpha/blob/f05051b762dfd0485196d02671d2ed0c235bd397/notebooks/NAFNet_Alpha_Demo.ipynb) · [Download weights](https://github.com/borhanibarbod/NAFNet-Alpha/releases/tag/v1.0) · [Model card](MODEL_CARD.md) · [Experiment notes](docs/EXPERIMENTS.md)

![Detail from a phone photo alongside two denoising settings](results/samples/50_02_key_comparison.png)

## Try it locally

Use Python 3.12 in a fresh virtual environment. From the repository root, the following commands install the dependencies, fetch the 78 MiB checkpoint and verify its SHA-256 before loading.

```bash
git clone -b review/nafnet-reliability https://github.com/borhanibarbod/NAFNet-Alpha.git
cd NAFNet-Alpha
python -m pip install -r requirements.txt
python -m src.weights
python scripts/run_inference.py --input photo.jpg --output outputs/clean.png --alpha 0.2
```

Replace `photo.jpg` with your image path. The CLI uses CUDA when available and otherwise runs on CPU. It applies EXIF orientation and limits the longer side to 1,600 pixels. Use `--max-side 0` for native resolution if memory allows. Start with small images on CPU.

| Alpha | Suggested use |
| ---: | --- |
| 0.00 | Strongest denoising |
| 0.20 | Starting point for phone photos |
| 0.50 | Keep more grain |
| 1.00 | Most grain retained, still processed |

## Results

Historical Experiment B evaluated **800 patches** from a 1,000-patch internal SIDD validation set. The original run used random transforms. These are historical measurements, not official SIDD benchmark scores.

| Alpha | Mean PSNR against clean reference |
| ---: | ---: |
| 0.00 | 42.60 dB |
| 0.50 | 38.85 dB |
| 1.00 | 34.64 dB |

Retaining grain deliberately moves the output away from the clean reference. The 7.96 dB spread measures that change, not a gain in image quality.

![Full-frame comparison](results/samples/50_01_full_comparison.png)

![Close-up from a second phone photo](results/samples/IMG_20260520_120324_03_crop_comparison.png)

## How it works

I added FiLM conditioning at the bottleneck and four decoder levels, plus a learned gate on each encoder skip connection. Alpha also scales the predicted residual before the final clamp.

```text
output = clamp(input - residual(input, alpha) * (1 - 0.8 * alpha), 0, 1)
```

[Model implementation](src/model.py) · [Data protocol](docs/DATASET.md) · [Fine-tuning and evaluation](docs/EXPERIMENTS.md)

## Tests and demos

Run `python -m unittest discover -s tests -v`. Set `NAF_WEIGHTS` to the downloaded checkpoint path to include the release integration test. CI runs the offline tests on CPU.

The [single-image Colab script](scripts/colab_single_image.py) can also be pasted into a fresh Colab cell. For optional baseline comparisons, see [experiment notes](docs/EXPERIMENTS.md).

## Credits

Barbod Borhani · Bahçeşehir University · AIN3002 Deep Learning

Built on [NAFNet](https://github.com/megvii-research/NAFNet) and [FiLM](https://arxiv.org/abs/1709.07871). Training data from [SIDD](https://www.eecs.yorku.ca/~kamel/sidd/). The optional DnCNN comparison uses [KAIR](https://github.com/cszn/KAIR).

[MIT license](LICENSE)
