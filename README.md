# MNIST DCGAN

This project trains a compact deep convolutional GAN to generate handwritten digits from random noise. It is a cleaned, reproducible version of an early GAN learning notebook.

## Dataset

The repository includes `data/mnist.pkl.gz`, the local MNIST pickle used by the original notebook. The notebook combines the training and validation portions, then selects a seeded 12,000-image subset containing all ten digits. Images are reshaped to 28×28 grayscale and scaled to `[-1, 1]`.

## Approach

- A generator maps 100-dimensional noise to 28×28 images with dense and transposed-convolution layers.
- A convolutional discriminator separates real MNIST digits from generated samples.
- Both networks use Adam with a GAN-friendly `beta_1=0.5` setting.
- The saved run trains for three epochs so it remains practical on CPU.

## Results

The saved three-epoch run finished with generator loss `0.8483`, discriminator loss `0.5854`, and mean pixel diversity `0.1669` across 16 fixed samples. The notebook also includes loss curves and a generated-image grid. Because this is a deliberately short run, the images are rough; the diversity value is only a simple collapse warning, not a claim of visual quality.

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook mnist-dcgan.ipynb
```

Run the cells from top to bottom. A CPU is sufficient, although training is faster with a supported GPU.

## Limitations

Three epochs and 12,000 images are enough to demonstrate the DCGAN workflow, not to produce polished digits. The notebook does not report FID, tune architectures, or save model checkpoints. GAN results can also vary slightly across hardware even with fixed seeds.
