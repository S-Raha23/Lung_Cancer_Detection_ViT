# Lung Cancer Detection (CNN + Transformer)

Predicts lung-cancer risk from a chest CT volume with a small 3D CNN + Transformer model, served by a Flask API with a React frontend.

**Live app:** https://lung-cancer-detection-vi-t.vercel.app

## Why
CT scans are 3D, but most beginner models look at one slice at a time. I wanted a model that reads a whole volume: a 3D CNN to compress local texture, then a Transformer to relate regions across the scan. It has to run on a CPU.

## How it works
```
DICOM (LIDC-IDRI, 100 patients)
  → keep CT series only → convert to Hounsfield units → lung window (center −600, width 1500)
  → resize to 48×96×96
  → 3× Conv3d (stride 2) → flatten to tokens → 2-layer TransformerEncoder (d=64, 4 heads) → mean-pool → 2 classes
```
| Folder | What's in it |
|---|---|
| `Notebooks/` | preprocessing (DICOM → HU → lung window), label mapping, training + validation (Colab) |
| `backend/` | `model.py` (the network), `inference.py` (accepts a slice or a volume), `app.py` (Flask: `POST /predict` with a `.npy` file), saved weights |
| `frontend/` | React app: upload a `.npy` file, show the probability and a risk label |

## Run it
```bash
cd backend && pip install -r requirements.txt && python app.py      # API on :10000
cd frontend && npm install && npm start                               # UI
```
`backend/slice_008.npy` is a sample input.

## Results (validation, 20 patients)
| AUC-ROC | Accuracy | Sensitivity | Specificity |
|---|---|---|---|
| 0.667 | 0.70 | 1.00 | 0.00 |

These numbers mean the model currently says "cancer" for every patient. 14 of the 20 validation patients are positive, so that alone scores 70% accuracy. The training loop only ran 5 epochs, as a check that the pipeline works end to end.

## What I'd do differently
- Fix the class imbalance with a weighted loss or balanced sampling, and train for longer. Report specificity next to accuracy every time.
- Use nodule-level labels and a patient-level split, plus more than 100 patients, before trusting any metric.
