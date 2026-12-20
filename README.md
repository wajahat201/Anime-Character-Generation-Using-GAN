# 🎨 Anime Character Generation using GAN (DCGAN)

A Deep Convolutional GAN (DCGAN) that learns from 20,000 anime faces and generates **brand new anime characters**. The full training was done **on CPU** in Google Colab.

## 📌 Project Overview
A GAN (Generative Adversarial Network) has two neural networks that compete with each other:
- **Generator (G):** takes random noise (100 numbers) and creates a fake anime face.
- **Discriminator (D):** looks at an image and predicts whether it is **real (1)** or **fake (0)**.

During training, G learns to fool D while D learns to tell real from fake, until G produces realistic anime faces.

## 📂 Dataset
- **Anime Face Dataset** (Kaggle: `splcher/animefacedataset`), ~63,565 images in total
- Downloaded directly into Colab with the `kagglehub` library
- **20,000 randomly selected images** were used for training

## ⚙️ Hyperparameters
| Setting | Value |
|---|---|
| Image size | 64 x 64 (RGB) |
| Batch size | 64 |
| Noise vector (z) | 100 |
| Epochs | 15 |
| Learning rate | 0.0002 |
| Optimizer | Adam (beta1 = 0.5) |
| Loss | Binary Cross Entropy (BCELoss) |
| Device | CPU |

## 🏗️ Model Architecture
**Generator (Inverse CNN)**
`Noise (100x1x1) → 4x4 → 8x8 → 16x16 → 32x32 → 64x64x3`
ConvTranspose2d + BatchNorm + ReLU, with a **Tanh** output layer (values in -1 to 1).

**Discriminator (CNN Classifier)**
`Image (3x64x64) → 32x32 → 16x16 → 8x8 → 4x4 → 1`
Conv2d + BatchNorm + LeakyReLU(0.2), with a **Sigmoid** output layer (real/fake probability).

## 🔄 Project Workflow
1. Import libraries and fix the random seed (reproducibility)
2. Set hyperparameters
3. Download the dataset from Kaggle
4. Preprocessing: Resize → CenterCrop → Tensor → Normalize to [-1, 1]
5. Weight initialization (DCGAN paper: mean 0, std 0.02)
6. Build the Generator and Discriminator
7. Define the loss function and optimizers
8. Training loop: for every batch, train D first, then train G
9. Results: loss graph, epoch-wise progress, real vs fake comparison
10. Generate new anime characters
11. Save the model and images
12. Bonus: latent space interpolation

## 📊 Results
- Training time: **~56 minutes** (15 epochs, CPU)
- **Loss graph:** D's loss stays low (~0.3) while G's loss fluctuates (~3–7). The spikes show G and D competing, and training did not collapse.
- **Epoch progress:** blurry blobs at epoch 1 → clear anime faces (eyes, hair, face shape) by the final epoch.
- **Interpolation:** smooth transitions between two faces show the model learned real patterns instead of memorizing images.

## 🚀 How to Run
1. Open the notebook in [Google Colab](https://colab.research.google.com)
2. Run all cells from top to bottom (`Shift + Enter`)
3. After training, the generated images and model are saved in the `gan_outputs/` folder

## 🛠️ Tech Stack
Python · PyTorch · Torchvision · NumPy · Matplotlib · Kagglehub · Google Colab

## 📚 Reference
Radford et al., *"Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks"* (DCGAN), 2015.

## 👤 Author
**Wajahat Bine Saif**
