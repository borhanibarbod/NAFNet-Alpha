# NAFNet-Alpha · Experiment B

I built NAFNet-Alpha to give photographers control over grain in smartphone photos. Compare fine details with the original image, especially in low light. The model can smooth away texture along with noise.

**Architecture.** Width 32, 20,379,939 parameters. Four encoder and decoder scales, 12 middle blocks, five FiLM modules and four gated skip connections. The control is continuous over [0, 1]. At 1 the network still subtracts 20% of its predicted residual.

**Training.** I trained on pairs of noisy and clean SIDD patches. I started Experiment B from the third epoch of Experiment A and used a fixed teacher model to guide the output at alpha 0. [Training notes](docs/EXPERIMENTS.md)

**Evaluation.** Mean PSNR at alpha 0, 0.5 and 1 was 42.60 / 38.85 / 34.64 dB on 800 internal patches. Random flips and rotations were enabled during validation. Results may vary with the camera, lighting and noise pattern. I used phone photos for visual comparisons because they have no clean reference.

**Inputs and outputs.** The CLI converts to RGB, strips the alpha channel and returns an 8-bit image. The default size limit is 1,600 pixels on the long side. Very small inputs receive extra padding and are outside the training distribution. Full-resolution inference may exhaust memory. Keep original photos.

**Release.** [Weights and SHA-256](checkpoints/README.md).
