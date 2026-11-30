# Deploying RoadLabel ADAS AI Backend on Render

This guide deploys the **FastAPI + RF-DETR Nano** inference backend on Render and connects it to your already-deployed Render frontend without breaking local development or requiring any paid API keys.

---

## 1. Instance Sizing (Important)

Render web services are **CPU-only** (no NVIDIA GPU).

| Render Plan | RAM | Suitability |
| :--- | :--- | :--- |
| Free | 512 MB | **Too small for PyTorch + RF-DETR Nano.** `/health` will pass, but first `/detect` inference may hit OOM. |
| Starter | 512 MB | **Tight.** Only viable with an exported INT8/FP32 ONNX model (`AI_RUNTIME=onnx`) and `AI_PRELOAD_ON_STARTUP=false`. |
| **Standard (Recommended)** | **2 GB** | **Recommended minimum** for reliable CPU PyTorch + RF-DETR Nano (`rf-detr-nano.pth`) and ONNX Runtime inference. |

---

## 2. Option A — Deploy FastAPI Backend as a Native Python Web Service

1. Open the Render Dashboard → **New +** → **Web Service** → select your GitHub repository.
2. Configure the service settings:
   - **Name**: `roadlabel-adas-ai`
   - **Runtime**: `Python 3`
   - **Root Directory**: `backend`
   - **Build Command**:
     ```bash
     pip install --upgrade pip && pip install -r requirements-render.txt
     ```
   - **Start Command**:
     ```bash
     uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1
     ```
   - **Health Check Path**: `/health`
3. Add the Environment Variables listed in Section 4 below.
4. *(Optional but recommended)* Add a **Persistent Disk** (5 GB) mounted at:
   - `/opt/render/project/src/backend/models`
   This prevents re-downloading `rf-detr-nano.pth` (~120 MB) after every redeploy and stores custom fine-tuned weights safely.

---

## 3. Option B — Deploy via Docker

If you prefer Docker over Render's native Python buildpack:

1. Create a **New Web Service** → **Runtime: Docker**.
2. Set:
   - **Root Directory**: *(leave blank — repository root)*
   - **Dockerfile Path**: `backend/Dockerfile`
   - **Health Check Path**: `/health`
3. Add the same Environment Variables from Section 4.

---

## 4. Exact Render Environment Variables

### A. On the FastAPI AI Backend Service (`roadlabel-adas-ai`)

> **Do NOT manually set `PORT`** — Render injects `PORT` automatically and `backend/app/config.py` reads it first.

| Variable | Value on Render | Notes |
| :--- | :--- | :--- |
| `PYTHON_VERSION` | `3.11.11` | Ensures prebuilt wheels for PyTorch, OpenCV, and ONNX Runtime |
| `AI_BACKEND_HOST` | `0.0.0.0` | Required so Render's router can reach Uvicorn |
| `AI_DEVICE` | `cpu` | Render has no GPU; avoids CUDA lookup overhead |
| `AI_RUNTIME` | `auto` | Uses ONNX if `RFDETR_ONNX_PATH` exists, else PyTorch CPU |
| `AI_USE_FP16` | `false` | Never enable FP16 on CPU |
| `AI_LOW_VRAM_MODE` | `true` | Clamps PyTorch CPU threads and frees memory aggressively |
| `AI_INPUT_RESOLUTION` | `384` | Balanced speed/accuracy for CPU (`384` or `448`; must be multiple of 32) |
| `AI_DEFAULT_CONFIDENCE` | `0.35` | Default detection confidence threshold |
| `AI_MAX_WORKERS` | `1` | Keeps peak RAM low on CPU instances |
| `AI_PRELOAD_ON_STARTUP` | `false` | Lets `/health` respond in <5 ms before weights are loaded |
| `RFDETR_CUSTOM_WEIGHTS` | *(empty)* | Set to `/opt/render/project/src/backend/models/custom/best.pth` once trained |
| `RFDETR_ONNX_PATH` | *(empty)* | Set to `/opt/render/project/src/backend/models/rfdetr_nano.onnx` if exported |
| `SAM2_ENABLED` | `false` | Keep `false` on Render CPU (SAM 2 requires significant RAM/GPU) |
| `SAM2_MODEL_ID` | `facebook/sam2.1-hiera-tiny` | Unused while `SAM2_ENABLED=false` |
| `SAM2_UNLOAD_AFTER_USE` | `true` | Frees memory immediately after refinement if ever enabled |
| `CELERY_ENABLED` | `false` | Standalone mode (no worker required) |
| `REDIS_URL` | *(empty)* | Leave blank unless you provision a Render Key Value instance |
| `CORS_ORIGINS` | `https://<your-frontend>.onrender.com` | Replace with your actual Render frontend URL |
| `AI_LOG_LEVEL` | `INFO` | Structured request/inference logs |

### B. On Your Already-Deployed Render Frontend Service

How you connect depends on how your frontend is hosted on Render:

1. **If your frontend is a Render Node Web Service** (running `server.ts`, recommended):
   - Set **Environment Variable**:
     ```
     AI_BACKEND_URL=https://roadlabel-adas-ai.onrender.com
     ```
   - `server.ts` proxies all `/api/ai/*` requests to your FastAPI service server-side. No CORS issues and no rebuild required beyond restarting the service.
2. **If your frontend is a Render Static Site** (only serving Vite's `dist/` without `server.ts`):
   - Set **Build Environment Variable**:
     ```
     VITE_AI_BACKEND_URL=https://roadlabel-adas-ai.onrender.com
     ```
   - Make sure `CORS_ORIGINS` on the FastAPI backend includes your exact Static Site URL (e.g., `https://your-frontend.onrender.com`), then trigger a **Manual Deploy → Clear build cache & deploy** on the Static Site.

---

## 5. Optional: Adding Render Key Value (Redis) + Celery Worker

Only needed if you want shared multi-instance prediction caching or distributed background batch jobs:

1. In Render Dashboard → **New +** → **Key Value** (Redis-compatible).
2. Copy the **Internal Connection URL** (`redis://red-xxxxx:6379`) into `REDIS_URL` on `roadlabel-adas-ai`.
3. Optionally create a **Background Worker** from the same repo (`Root Directory: backend`, `Start Command: celery -A app.celery_app.celery_app worker --loglevel=info --concurrency=1`) and set `CELERY_ENABLED=true` on both services.

---

## 6. Post-Deploy Verification

```bash
# 1. Verify health check
curl https://roadlabel-adas-ai.onrender.com/health

# 2. Verify model telemetry
curl https://roadlabel-adas-ai.onrender.com/models/status

# 3. Test multipart object detection with a sample Indian road image
curl -X POST https://roadlabel-adas-ai.onrender.com/detect/upload \
  -F "file=@src/assets/images/indian_road_day_junction_1796054205695.jpg" \
  -F "confidenceThreshold=0.35"
```
