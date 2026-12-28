# Data and evaluation protocol

[Smartphone Image Denoising Dataset](https://www.eecs.yorku.ca/~kamel/sidd/) (Abdelhamed, Lin and Brown, CVPR 2018) provides noisy smartphone images and corresponding clean references. Obtain the source images under the dataset terms. This repository does not redistribute them.

I used 30,000 training patches and 1,000 validation patches. Each patch was a 256 × 256 RGB image. I calculated the final scores on 800 validation patches in batches of eight. Both loaders applied random flips and rotations. These are internal results. The saved records don’t establish whether the two sets shared source scenes.

For a fresh evaluation, split by original scene before cropping. Store the scene IDs, crop coordinates, transforms and seed alongside the run. Save aligned, unaugmented, uint8 HWC NumPy arrays as matching filenames in each split's `input/` (noisy) and `target/` (clean) folders. Keep all derivatives of a source scene in one split. The loader checks filenames and dimensions. Check scene IDs separately.

The evaluation command reads every supplied pair once in sorted order without random transforms. It computes PSNR for each RGB patch in [0, 1], then averages dB values separately for each alpha. Exact matches are recorded as "Infinity". See [commands](EXPERIMENTS.md).
