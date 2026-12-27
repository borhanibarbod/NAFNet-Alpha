# NAFNet-Alpha · Experiment B

**Intended use.** Research and visual exploration of adjustable grain retention in RGB smartphone photos. The model cannot reliably distinguish fine texture from sensor noise. Check details against the input before using a result.

**Architecture.** Width 32, 20,379,939 parameters. Four encoder and decoder scales, 12 middle blocks, five FiLM modules and four gated skip connections. The control is continuous over [0, 1]. At 1 the network still subtracts 20% of its predicted residual.

**Training.** Fine-tuned on paired SIDD crops, starting Experiment B from epoch 3 of Experiment A. A frozen teacher guides the clean endpoint. [Training notes](docs/EXPERIMENTS.md)

**Evidence.** Historical mean PSNR at alpha 0 / 0.5 / 1 was 42.60 / 38.85 / 34.64 dB on 800 internal patches. Random flips and rotations were enabled during validation. No official SIDD score or generalization guarantee is claimed. Phone photo comparisons lack clean references.

**Inputs and outputs.** The CLI converts to RGB, strips the alpha channel and returns an 8-bit image. The default size limit is 1,600 pixels on the long side. Very small inputs receive extra padding and are outside the training distribution. Full-resolution inference may exhaust memory. Keep original photos.

**Release.** [Weights and SHA-256](checkpoints/README.md). Use trusted checkpoints only. The released parameters are unchanged by the inference and evaluation updates.
