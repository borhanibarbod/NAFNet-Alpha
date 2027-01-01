# Course report and poster

These are the original June 2026 course documents for AIN3002 Deep Learning. I removed my student number and email address. The text, figures and results are unchanged.

- [Report](Controllable_Smartphone_Image_Denoising.pdf) (8 pages)
- [Poster](../poster/NAFNet-Alpha-Poster.pdf) ([image](../poster/NAFNet-Alpha-Poster.jpg))

Keep three points in mind when reading the results:

- The documents describe a validation set of 1,000 patches. The final scores of 42.60, 38.85 and 34.64 dB come from the first 800. See [Fine-tuning and evaluation](../docs/EXPERIMENTS.md).
- The tables of published methods use results from other papers, measured on different test data. They do not show that this model outperforms those methods.
- PSNR and SSIM for the phone photos use the noisy input as reference. They measure similarity to the input, not restoration quality.
