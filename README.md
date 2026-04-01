# Real vs. AI-Generated Image Classification

A binary image classifier that distinguishes real photographs from AI-generated images using transfer learning on a pre-trained ResNet-18 model.

---

## Problem Statement

With the rapid rise of generative AI producing photorealistic content, detecting synthetically created images has become critical for trust and digital authenticity. This project tackles that problem using deep learning.

---

## Dataset

| Property | Details |
|---|---|
| Source | CIFAKE: Real and AI-Generated Images (Kaggle) |
| Size | 120,000 images (60K real, 60K fake) |
| Format | 32x32 JPEG |
| Classes | REAL, FAKE |
| Access | Downloaded via KaggleHub API — no manual download needed |

---

## Approach

- Fine-tuned a pre-trained **ResNet-18** model (ImageNet weights) for binary classification
- Frozen backbone with a trainable final fully connected layer
- Separate transforms for train (augmentation) and test (normalization only)

---

## Techniques Used

- Transfer learning (ResNet-18, ImageNet weights)
- Data augmentation (random crop, horizontal flip)
- Adam optimizer + CrossEntropyLoss
- GPU-accelerated training (CUDA T4, Google Colab)

---

## Results

| Metric | Value |
|---|---|
| Test Accuracy | ~82% |
| Best Epoch | Epoch 5 |

**Classification Report:**

| Class | Precision | Recall | F1-Score |
|---|---|---|---|
| REAL | 0.77 | 0.93 | 0.84 |
| FAKE | 0.91 | 0.72 | 0.80 |
| **Overall** | — | — | **0.82** |

---

## How to Run

1. Open the notebook in Google Colab
2. Run all cells — dataset downloads automatically via KaggleHub
3. GPU runtime recommended: `Runtime → Change runtime type → T4 GPU`

---

## Tech Stack

`Python` `PyTorch` `Torchvision` `KaggleHub` `Google Colab` `scikit-learn` `Matplotlib`

---

## References

- Bird, J.J. and Lotfi, A., 2024. CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images. *IEEE Access.*
- Krizhevsky, A., & Hinton, G. (2009). Learning multiple layers of features from tiny images.
