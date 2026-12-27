# Data and evaluation protocol

[Smartphone Image Denoising Dataset](https://www.eecs.yorku.ca/~kamel/sidd/) (Abdelhamed, Lin and Brown, CVPR 2018) provides noisy smartphone images and corresponding clean references. Obtain the source images under the dataset terms. This repository does not redistribute them.

The training run used 30,000 training patches and a pool of 1,000 validation patches, each 256 × 256 RGB. The final saved scores used the first 100 batches of eight. Both loaders shared random flips and rotations. The release excludes the cached crops and source-image split manifest. The patch counts alone cannot establish whether the training and validation sets share any source scenes.

For a fresh evaluation, split by original scene before cropping. Store the scene IDs, crop coordinates, transforms and seed alongside the run. Save aligned, unaugmented, uint8 HWC NumPy arrays as matching filenames in each split's `input/` (noisy) and `target/` (clean) folders. Keep all derivatives of a source scene in one split. The new loader checks filenames and shape, while the dataset preparer must verify scene separation.

The evaluation command reads every supplied pair once in sorted order without random transforms. It computes PSNR for each RGB patch in [0, 1], then averages dB values separately for each alpha. Exact matches are recorded as "Infinity". See [commands](EXPERIMENTS.md).
