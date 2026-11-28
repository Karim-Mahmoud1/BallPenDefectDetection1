# Ball-Pen Defect Detection — Vision



## Scenario

Imagine a ball-pen production line that assembles 12,000 pens/hour. A camera mounted above the conveyor belt photographs every pen. Currently, two human inspectors review a sample of these images and reject defective units. Their throughput is the bottleneck of the line and roughly 4% of defective pens still reach customers.

The goal is to **automate defect detection** with computer vision and put the model into a real production setting.

## What you will build

A small but realistic ML system covering:

1. **Data**: synthetic image generator that simulates the conveyor camera (5 classes: `ok`, `missing_cap`, `ink_leak`, `bent_body`, `broken_tip`).
2. **Training**: a CNN classifier with experiment tracking (MLflow) and config-driven runs (Hydra-style YAML).
3. **Serving**: a FastAPI inference service that loads the registered model and exposes a `/predict` endpoint.
4. **Quality gates**: unit tests, a data validation step, and a Dockerfile.
5. **CI**: a GitHub Actions workflow that lints, tests, and builds the image on every PR.
6. **Monitoring**: a drift detection script comparing live image statistics against a training reference.

## Repo layout

```
ballpen-defect-mlops/
├── EXERCISE.md              # <-- start here, contains all student tasks
├── README.md                # this file
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── .github/workflows/ci.yml
├── configs/default.yaml
├── data/
│   └── generate_synthetic_data.py
├── src/
│   ├── data/dataset.py
│   ├── models/classifier.py
│   ├── training/train.py
│   ├── inference/predict.py
│   ├── api/app.py
│   └── monitoring/drift.py
├── pipelines/train_pipeline.py
└── tests/
    ├── test_data.py
    ├── test_model.py
    └── test_api.py
```

## Quick start

### Note on NumPy Compatibility

The `requirements.txt` specifies `numpy<2` to ensure compatibility with PyTorch, torchvision, and scipy. Modules compiled with NumPy 1.x cannot run in NumPy 2.x. This constraint is already configured.

### Setup and Run (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# Expected: shell prompt changes to (.venv) prefix
```

```powershell
# 2. Install dependencies (numpy<2 is enforced)
pip install -r requirements.txt

# Expected: All packages installed successfully including:
# - torch==2.2.2
# - torchvision==0.17.2
# - numpy<2 (e.g., numpy-1.26.4)
```

```powershell
# 3. Generate synthetic dataset
python data/generate_synthetic_data.py --out data/raw --n-per-class 400

# Expected: Creates data/raw/{ok,missing_cap,ink_leak,bent_body,broken_tip}/ 
# directories with 400 synthetic PNG images each (2000 total)
```

```powershell
# 4. Start MLflow tracking server
# IMPORTANT: `mlflow ui` blocks the terminal and keeps running until you stop it
# (Ctrl+C), so run it in a NEW/separate PowerShell window — not the one you'll
# use for step 5 onward. Open that terminal in this project folder, activate
# the venv, then use the same SQLite database configured for training:
.\.venv\Scripts\Activate.ps1
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db

# Expected: MLflow UI available at http://localhost:5000
# Leave this window open and running, then continue with the next steps
# in your original terminal.
```

> **Troubleshooting: `mlflow : command not found`**
> Run MLflow through the active environment's Python instead of relying on the `mlflow.exe` PATH entry:
>
> If it still isn't found (e.g. you installed without a venv), either run it via Python directly:
> ```powershell
> python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
> ```

```powershell
# 5. Train the model
python -m src.training.train --config configs/default.yaml

# Expected output:
# Using device: cpu
# epoch 01  train_loss=1.5363  val_loss=1.5415  val_acc=0.3967
# epoch 02  train_loss=1.3767  val_loss=1.2711  val_acc=0.5200
# ...
```

```powershell
# 6. Start the FastAPI server (in a new terminal)
.venv\Scripts\uvicorn src.api.app:app --reload --port 8000

# Expected:
# INFO:     Uvicorn running on http://127.0.0.1:8000
# INFO:     Application startup complete
```

```powershell
# 7. Test the prediction endpoint (in a new terminal)
curl.exe -X POST -F "file=@data/raw/ok/0000.png" http://localhost:8000/predict

# Expected response:
# {"prediction":"ok","confidence":0.95}
```

## Makefile shortcuts

Instead of typing out the commands above, `Makefile` wraps the common
tasks: `install`, `data`, `train`, `test`, `lint`, `serve`, `docker`, `clean`.

```bash
make install   # python -m pip install -r requirements.txt
make data      # generate the synthetic dataset
make train     # train the model
make test      # run the test suite
make lint      # run ruff
make serve     # start the FastAPI server (reload, port 8000)
make docker    # docker build -t ballpen-defect-api .
make clean     # remove artifacts, MLflow data, and generated data
```

### Installing `make` on Windows

Windows doesn't ship with `make`, and it's **not** included by Git for
Windows' Git Bash either. Install it with [winget](https://learn.microsoft.com/windows/package-manager/winget/):

```powershell
winget install --id GnuWin32.Make -e
```

This installs `make.exe` under `C:\Program Files (x86)\GnuWin32\bin`. Add
that folder to your user `PATH` if the installer didn't do it for you.

**Important:** updating `PATH` only affects *new* processes — reloading the
VS Code window or just opening a new integrated terminal tab is **not**
enough, because VS Code's terminal still inherits the PATH the main VS Code
process started with. You must **fully quit VS Code (close all windows, or
File > Exit) and relaunch it** for `make` to be picked up in its terminal.

Confirm it worked in a fresh terminal:

```powershell
make --version
```

Alternatively, if you have WSL installed, `sudo apt install make` inside
your WSL distro works too — just run `make <target>` from the repo folder
mounted under `/mnt/c/...`.

## Production-line HMI with live vision QC

This project now includes the same Tkinter production-line HMI layout as the
production-line simulator, with an added **Vision Quality Control** panel. At
final QC, the HMI takes a synthetic camera frame from `data/raw`, sends it to
the trained model through this project's FastAPI `/predict` endpoint, and
shows the image, pen number, predicted class, confidence, and model version.
Green **OK** predictions pass the vision station; defect predictions appear
in red and are rejected. Each successful inspection is also saved to
`vision.db`. The HMI and API are separate processes; the HMI does not import
PyTorch or contact MLflow directly.

### Run the HMI and model

The model weights must exist at `artifacts/model.pt` and the generated camera
images must exist under `data/raw`. Start the API first, then launch the HMI
from this project folder:

```powershell
# Terminal 1 — from BallPenDefectDetection1, with .venv active
.\.venv\Scripts\uvicorn src.api.app:app --reload --port 8000

# Terminal 2 — same project folder, also with .venv active
python hmi.py
```

If needed, generate the sample camera images first:

```powershell
python data/generate_synthetic_data.py --out data/raw --n-per-class 400
```

The model server can be checked at `http://127.0.0.1:8000/health`; the API
reference is at `http://127.0.0.1:8000/docs`. Keep the API terminal running
while using the HMI. If the API is unavailable, the panel displays **VISION
OFFLINE** and the affected pen is held instead of being shipped.

### Verify saved inspection data

After pressing **START** and allowing pens to reach final QC, inspect the most
recent HMI/model results with:

```powershell
python -c "import sqlite3; c=sqlite3.connect('vision.db'); print(c.execute('SELECT pen_serial, predicted_label, confidence, model_version, created_at FROM vision_inspections ORDER BY id DESC LIMIT 5').fetchall())"
```

The camera frames are sampled from the generated five-class dataset. This is a
repeatable classroom demonstration of the trained model in the production
flow, not a physical camera feed.

## Deliverables

Read `EXERCISE.md` for the full list of tasks, deliverable checkpoints, and the grading rubric.
