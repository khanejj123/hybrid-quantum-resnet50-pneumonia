# Hybrid Quantum–Classical ResNet-50 for Pneumonia Detection

Comparison of a **classical ResNet-50** and a **hybrid quantum–classical ResNet-50** (4-qubit variational circuit
built with PennyLane) for detecting pneumonia on chest X-rays.

Academic project, *Quantum Computing* course, Bachelor in Data Analytics & Business Intelligence (BADID), 2025–2026.
Authors: **Mohamed Khalil Nejjari** and **Ilyas Daoud El Asmi**.

![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c) ![PennyLane](https://img.shields.io/badge/PennyLane-quantum%20ML-6f42c1) ![Colab](https://img.shields.io/badge/Run%20on-Google%20Colab%20(T4)-f9ab00)

## Question

Can a small variational quantum circuit, inserted into a pretrained CNN, match a classical model on a real
medical imaging task?

## Dataset

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
(Kermany et al., 2018, CC BY 4.0). It is not included in this repository.

| Split | Images |
|---|---|
| Train | 4,339 |
| Validation | 16 |
| Test | 624 (234 NORMAL, 390 PNEUMONIA) |

Preprocessing: grayscale, 224×224, normalisation. Training augmentation: horizontal flip, ±15° rotation,
translation, brightness and contrast jitter.

![Samples](docs/figures/dataset_samples.png)

## Models

**Classical baseline**: ImageNet-pretrained ResNet-50 with a 1-channel first convolution, followed by a dense head.

**Hybrid quantum model** (`QuantumResNet50_CORRECTED`):

```
X-ray → ResNet-50 backbone (2048 features)
      → Linear 2048→128→4
      → Quantum layer: 4 qubits, RY angle encoding + 2 variational layers (RX/RY/RZ rotations + CNOT chain),
        Pauli-Z measurement (PennyLane default.qubit, parameter-shift gradients)
      → Linear 4→128→2048 → sigmoid → "quantum attention" weights applied to the CNN features
      → MLP classifier (512→256→128→2)
```

![Quantum circuit](docs/figures/quantum_circuit.png)

Training: AdamW (lr 1e-3, weight decay 1e-4), cosine annealing, mixed precision, cross-entropy, 15 epochs,
on a Google Colab Tesla T4 GPU.

## Results (test set, 624 images)

Numbers copied from the outputs saved in the notebook:

| Model | Accuracy | Precision (w) | Recall (w) | F1 (w) | AUC-ROC |
|---|---|---|---|---|---|
| Classical ResNet-50 | **0.8798** | **0.8810** | **0.8798** | **0.8777** | **0.9454** |
| Hybrid quantum ResNet-50 | 0.8702 | 0.8714 | 0.8702 | 0.8677 | 0.9360 |

Hybrid model per class: NORMAL recall 0.752, PNEUMONIA recall 0.941 (23 false negatives and 58 false positives
out of 624).

![Comparison](docs/figures/classical_vs_quantum_comparison.png)

**Takeaway**: on this task, the 4-qubit hybrid model reaches results **close to, but slightly below**, the
classical baseline (about −1 point of accuracy). It shows no quantum advantage.

## Limits

- **The validation set has 16 images**, the dataset's official split. Checkpoint selection on such a small set
  is very noisy: validation accuracy jumped between 0.50 and 0.75 from one epoch to the next.
- The notebook also evaluates **other quantum checkpoints** on the test set (accuracy 0.785 and 0.901).
  Picking the best of them by looking at the test set would be biased, so the table above uses the checkpoint
  from the main comparison.
- A third variant (`HybridResNet50`, frozen backbone + quantum head) **did not learn**: its validation accuracy
  stayed at 0.50 for 10 epochs.
- The quantum circuit is **simulated** on CPU/GPU. It never ran on real quantum hardware.
- A single training run per model, so there is no variance estimate.
- The saved log of the quantum training cell stops after epoch 1 (the output was not fully saved). The evaluated
  quantum checkpoints come from that run.

## Run it

The notebook is written for Google Colab with the dataset stored in Google Drive.

1. Download the Kaggle dataset and put the `chest_xray/` folder (`train/`, `val/`, `test/`) in your Drive.
2. Open `notebooks/quantum_vs_classical_resnet50_pneumonia.ipynb` in Colab and select a GPU runtime.
3. Set the dataset path in cell 2 (`data = "/content/drive/MyDrive/chest_xray"`) and run the cells in order.

To run locally instead: `pip install -r requirements.txt` and remove the `google.colab` cells.

Trained weights (`.pth`, about 100 MB each) are not versioned.

## Repository structure

```
notebooks/quantum_vs_classical_resnet50_pneumonia.ipynb   # full pipeline with saved outputs
docs/figures/                                             # figures exported from the notebook
requirements.txt
```
