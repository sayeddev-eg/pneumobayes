# PneumoBayes

Chest X-ray pneumonia decision support app combining DenseNet121 (Grad-CAM + temperature scaling) with sequential Bayesian updating over clinical symptoms, plus a Bias Lab for comparing manual estimates against the Bayesian posterior.

## Project Structure

```text
pneumobayes/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   └── routes.py                 # REST endpoints
│   │   ├── core/
│   │   │   ├── bayesian_engine.py        # Bayesian updater & bias delta
│   │   │   ├── decision_logic.py         # 1D decision boundary
│   │   │   ├── gradcam.py                # Grad-CAM heatmaps
│   │   │   └── model_loader.py           # DenseNet121 loader & scaling
│   │   ├── schemas/
│   │   │   └── diagnosis.py              # Pydantic schemas
│   │   ├── config.py                     # Paths, thresholds, E1-E5 table
│   │   └── main.py                       # FastAPI app entry
│   ├── sample_scans/                     # 4 test-set X-rays + manifest
│   ├── tests/                            # Unit and API tests
│   ├── weights/                          # Trained weights + model_meta.json
│   └── requirements.txt                  # Python dependencies
├── frontend/
│   ├── src/
│   │   ├── api/client.ts                 # Backend API client
│   │   ├── components/
│   │   │   ├── inspector/                # Gauge, symptoms, Bayes trace
│   │   │   ├── lab/BiasLabView.tsx       # Cognitive bias lab
│   │   │   ├── layout/TopBar.tsx         # Top navigation bar
│   │   │   └── viewport/XRayViewport.tsx # X-ray & Grad-CAM viewer
│   │   ├── types/diagnosis.ts            # TypeScript types
│   │   ├── App.tsx                       # Main app state & layout
│   │   ├── index.css                     # Fonts & Tailwind styles
│   │   └── main.tsx                      # React entry point
│   ├── package.json                      # Frontend dependencies
│   └── vite.config.ts                    # Vite & API proxy config
├── ml_training/
│   ├── evaluation_plots/                 # Confusion matrix, ROC, Grad-CAM
│   ├── calibration.py                    # Temperature scaling & ECE
│   └── train_pneumobayes.ipynb           # Google Colab training notebook
├── scripts/
│   ├── run_backend.ps1                   # Backend launcher
│   └── run_local.ps1                     # Full local launcher
├── .gitignore
├── LICENSE
└── README.md
```

## Model Training & Evaluation

Trained in [`ml_training/train_pneumobayes.ipynb`](ml_training/train_pneumobayes.ipynb) on Google Colab (T4 GPU) with `paultimothymooney/chest-xray-pneumonia`:
- Merged `train` + `val` into an 85/15 stratified split; kept the 624-image `test` set isolated.
- `DenseNet121` (`Dropout(0.3) -> Linear(1024, 1)`) with `BCEWithLogitsLoss(pos_weight)`, two-stage fine-tuning (`features.denseblock4` + `norm5`).
- Post-hoc temperature scaling (`T = 1.0144`), priors clamped to `[0.05, 0.95]`, Grad-CAM on `features.denseblock4`.

### Test Set Metrics (624 Images)

| Metric | Value |
| --- | --- |
| Recall (Sensitivity) | 96.15% |
| ROC-AUC | 0.9517 |
| Precision | 87.41% |
| Specificity | 76.92% |
| F1-Score | 91.58% |
| Accuracy | 88.94% |
| Calibrated ECE | 0.0573 |
| Temperature (`T`) | 1.0144 |

<p align="center">
  <img src="ml_training/evaluation_plots/confusion_matrix.png" alt="Confusion Matrix" width="48%" />
  <img src="ml_training/evaluation_plots/roc_curve.png" alt="ROC Curve" width="48%" />
</p>

<p align="center">
  <img src="ml_training/evaluation_plots/gradcam_samples.png" alt="Grad-CAM Samples" width="75%" />
</p>

## Bayesian Inference & Decision Threshold

The calibrated CNN output is treated as image evidence `E0` (`P(H | E0)`), which serves as the starting prior for sequential updates over symptoms `E1–E5` (assuming conditional independence given `H` and `H^c`; correlated clinical symptoms can overstate confidence):

```text
P(H | E0..En) = (P * LR) / (P * LR + (1 - P))
```

| ID | Symptom | `P(E \| H)` | `P(E \| H^c)` | `LR+` | `LR-` |
| --- | --- | --- | --- | --- | --- |
| `E1` | High Fever (> 38.5°C) | 0.82 | 0.15 | 5.47 | 0.21 |
| `E2` | Productive Cough (Sputum) | 0.78 | 0.20 | 3.90 | 0.28 |
| `E3` | Dyspnea / Tachypnea | 0.72 | 0.12 | 6.00 | 0.32 |
| `E4` | Hypoxemia (SpO2 < 94%) | 0.68 | 0.06 | 11.33 | 0.34 |
| `E5` | Pleuritic Chest Pain / Leukocytosis | 0.55 | 0.14 | 3.93 | 0.52 |

Decision rule (`backend/app/config.py`):
- `DECISION_MODE = "loss"` (default): minimum-risk threshold `p > C_false_alarm / (C_false_alarm + C_miss)` with a ±0.05 review band around it. Default 1:5 (`LOSS_COST_FALSE_ALARM = 1.0`, `LOSS_COST_MISS = 5.0`) gives `0.1667`; a 1:10 ratio gives `0.0909`. The cost ratio is a clinical sensitivity parameter.
- `DECISION_MODE = "fixed"`: reproduces the fixed `0.40 – 0.60` uncertainty band around `0.50`.

## API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/v1/health` | Model status, temperature, computed threshold & review band, evidence catalog |
| `GET` | `/api/v1/samples` | Bundled test-set sample scans |
| `POST` | `/api/v1/samples/{sample_id}/analyze` | DenseNet121 + Grad-CAM on sample scan (`503` if weights absent) |
| `POST` | `/api/v1/analyze` | DenseNet121 + Grad-CAM on uploaded JPEG/PNG (`503` if weights absent, `400` on OOD/invalid input) |
| `POST` | `/api/v1/bayes/update` | Sequential normative posterior & step trace from `p_h_given_e0` (alias `prior`) |
| `POST` | `/api/v1/bias/evaluate` | Manual or CSV estimate vs normative posterior given the stated likelihoods |

## Running Locally

### Backend
```bash
cd backend
python -m venv .venv
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

### Windows Launcher
```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_local.ps1
```

### Tests
```bash
cd backend
pytest -v
```
