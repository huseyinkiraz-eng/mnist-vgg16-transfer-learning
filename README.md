# MNIST + VGG16 Transfer Learning

Classifying handwritten digits (MNIST) with an ImageNet-pretrained **VGG16** plus a custom classifier head, and comparing it with a small CNN trained from scratch and a fine-tuned VGG16.

## Results (test set, 10,000 images)

| Model | Description | Val acc | Test acc | Macro F1 | Trainable / total params | Train time |
|---|---|---|---|---|---|---|
| B1 | Small CNN from scratch (baseline) | 0.9875 | **0.9899** | 0.9898 | 60,362 / 60,362 | 193 s |
| M1 | VGG16 frozen + custom head | 0.9345 | 0.9421 | 0.9414 | 133,898 / 14,848,586 | 179 s |
| M2 | M1 + last conv block unfrozen (lr 1e-4) | 0.9847 | 0.9841 | 0.9840 | 7,213,322 / 14,848,586 | 95 s |
| Ablation | M1 with 64×64 input | 0.9757 | — | — | 527,114 / 15,241,802 | 329 s |

Trained on an RTX 4060 Laptop GPU (PyTorch 2.11, CUDA 12.8).

## Key findings

1. **A small CNN is enough for MNIST.** 60k parameters beat the frozen 14.8M-parameter VGG16.
2. **Frozen VGG16 underperforms** because (a) a 32×32 input collapses to 1×1 after VGG16's five pooling layers, losing spatial information, and (b) ImageNet features do not transfer perfectly to grayscale digits.
3. **Two experiments support this:** a 64×64 input raises val accuracy from 0.9345 to 0.9757 (ablation), and unfreezing the last block raises it to 0.9847 (M2).
4. **Errors are human-like:** most confusions are 4↔9 (13) and 2→7 (8); the weakest class is 6 (0.9791).

## Method

- **Data:** MNIST 60k train → stratified 54k train / 6k val (seed 42, zero overlap); 10k test used **once** at the end.
- **Preprocessing:** Resize 28→32, grayscale→3 channels, ImageNet mean/std normalization (same for all models).
- **Training:** Adam (lr 1e-3; 1e-4 for fine-tuning), cross-entropy, batch 128, 5 epochs (M2: 3). The best epoch on validation is saved and used for testing.
- **Evaluation:** accuracy, macro F1, confusion matrix, most confident mistakes.

## Figures

| Training curves | Confusion matrix (B1) |
|---|---|
| ![curves](figures/egriler.png) | ![cm](figures/confusion_matrix.png) |

Most confident mistakes (B1):

![mistakes](figures/en_emin_16_yanlis.png)

## Run

```bash
pip install -r requirements.txt
jupyter notebook mnist_vgg16.ipynb
```

Run the cells top to bottom. MNIST is downloaded automatically to `data/`. Model weights (`*.pt`) are created during training and are not stored in the repo.

Code comments are in Turkish.
