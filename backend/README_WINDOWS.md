# Running RoadLabel ADAS Locally on Windows (VS Code + NVIDIA RTX 2050 4GB GPU)

This guide runs the entire **100% open-source, zero-paid-API** RoadLabel ADAS stack locally on Windows 10/11 inside VS Code.

---

## 1. Prerequisites

1. **Node.js 20+** (`node -v`)
2. **Python 3.11** (recommended for PyTorch + RF-DETR + SAM 2 wheel compatibility)
3. **NVIDIA Driver + CUDA 12.x** (for your RTX 2050 4GB GPU — verify with `nvidia-smi`)
4. **Optional Redis / Valkey** (for Celery distributed background workers & Redis cache):
   - Fastest on Windows: Docker Desktop (`docker run -d --name roadlabel-redis -p 6379:6379 valkey/valkey:8`) or WSL2 (`sudo apt install redis-server && sudo service redis-server start`).
   - *If Redis is not running, RoadLabel ADAS automatically uses its built-in SQLite prediction cache and bounded multi-threaded async job queue.*

---

## 2. One-Time Setup in VS Code Terminal (PowerShell)

Open the project folder in **VS Code**, press `` Ctrl + ` `` to open PowerShell, and run:

```powershell
# 1. Install Node.js frontend + Express proxy dependencies
npm install

# 2. Create Python 3.11 virtual environment for the AI backend
py -3.11 -m venv backend\.venv
.\backend\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 3. Install PyTorch with CUDA 12.4 for NVIDIA RTX 2050 4GB GPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 4. Install FastAPI, OpenCV, RF-DETR Nano (Apache-2.0), ONNX Runtime, Celery, Redis
pip install -r backend\requirements.txt

# 5. Swap CPU ONNX Runtime for GPU ONNX Runtime (CUDA 12)
pip uninstall -y onnxruntime
pip install onnxruntime-gpu

# 6. (Optional) Install Meta SAM 2.1 Hiera Tiny (Apache-2.0) for mask-guided box tightening
# Set SAM2_BUILD_CUDA=0 on Windows if you do not have Visual Studio C++ Build Tools installed:
$env:SAM2_BUILD_CUDA = "0"
pip install "git+https://github.com/facebookresearch/sam2.git"
```

### Optional: Export RF-DETR Nano to ONNX for Fastest Local Inference

```powershell
.\backend\.venv\Scripts\python.exe backend\scripts\export_onnx.py
```

This creates `backend\models\rfdetr_nano_coco.onnx` which FastAPI automatically loads in ONNX Runtime (`CUDAExecutionProvider` with a 2 GB VRAM cap for RTX 2050 4GB stability).

---

## 3. Running Everything in VS Code

### Option A: One-Command PowerShell Launcher

```powershell
.\start-windows.ps1
```

### Option B: VS Code Tasks (`Ctrl + Shift + P` → `Tasks: Run Task`)

Run **`RoadLabel ADAS: Start Full Stack`** (defined in `.vscode/tasks.json`) to launch:
1. **FastAPI AI Backend** on `http://127.0.0.1:8001`
2. **React + Express Workstation** on `http://localhost:3000`
3. *(Optional)* **Celery Worker** (`RoadLabel ADAS: Start Celery Worker (Redis)`) if Redis/Valkey is running on port `6379`.

### Option C: Manual Split Terminals in VS Code

- **Terminal 1 (FastAPI AI Server)**:
  ```powershell
  .\backend\.venv\Scripts\uvicorn.exe app.main:app --app-dir backend --host 127.0.0.1 --port 8001
  ```
- **Terminal 2 (Optional Celery Worker — Windows threads pool)**:
  ```powershell
  .\backend\.venv\Scripts\celery.exe -A app.celery_app:celery_app worker --workdir backend --pool=threads --concurrency=2 --loglevel=info
  ```
- **Terminal 3 (Frontend + Express Proxy)**:
  ```powershell
  npm run dev
  ```

Open **`http://localhost:3000`** in your browser.

---

## 4. RTX 2050 4GB VRAM Optimization Notes

- **FP16 Mixed Precision (`AI_USE_FP16=true`)** and **Low-VRAM Mode (`AI_LOW_VRAM_MODE=true`)** are enabled by default in `backend/app/config.py`.
- **SAM 2.1 Hiera Tiny (`facebook/sam2.1-hiera-tiny`)** uses ~155 MB weights and automatically releases GPU memory after refining boxes (`SAM2_UNLOAD_AFTER_USE=true`), preventing CUDA Out-of-Memory errors on 4 GB cards.
- **Custom 10-Class Training** defaults to `resolution=384`, `batchSize=2`, `gradAccumSteps=4` (effective batch size 8), and `num_workers=0` on Windows so fine-tuning on your reviewed Indian road scenes fits cleanly inside 4 GB VRAM.
