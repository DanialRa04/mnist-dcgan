# MNIST DCGAN

This project trains a conditional deep convolutional GAN to generate a requested handwritten digit from random noise. It is a cleaned, GPU-trained version of an early GAN learning notebook.

## Dataset

The repository includes `data/mnist.pkl.gz`, the local MNIST pickle used by the original notebook. The saved run uses all 60,000 training images and evaluates on the 10,000-image test split. Images are reshaped to 28 by 28 grayscale and correctly scaled from integer pixels to `[-1, 1]`.

## Approach

- A generator combines 100-dimensional noise with a learned digit-label embedding.
- A conditional convolutional discriminator receives both the image and its requested label.
- Standard DCGAN initialization, decaying instance noise, and carefully balanced discriminator updates improve stability.
- A separate MNIST classifier measures generated-sample confidence, requested-label agreement, and class coverage.
- The saved run trained for 20 epochs on an NVIDIA GeForce GTX 1650 and retained the best measured checkpoint.

## Results

Epoch 10 was the strongest checkpoint in the saved run:

- Evaluator test accuracy: `98.79%`
- Generated-sample classifier confidence: `94.01%`
- Requested-label agreement: `92.40%`
- Normalized generated-class entropy: `0.9965`

The 1,000-sample evaluation covers every digit class with a near-balanced predicted distribution. The notebook includes training curves, checkpoint comparisons, and a reproducible generated-digit grid.

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook mnist-dcgan.ipynb
```

For the saved CUDA run on Windows, install the matching CUDA build of PyTorch when necessary:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

Run the cells from top to bottom. The notebook intentionally stops if CUDA is unavailable because its saved timing and results are GPU-specific.

## Limitations

The evaluator can reward classifier-friendly artifacts, so its score is a diagnostic rather than a substitute for FID or human review. Some generated digits remain rough, and the result comes from one fixed seed and one GPU. A stronger comparison would repeat training across seeds and report FID.
