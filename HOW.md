# How WombCare-AI Is Deployed (Separate Frontend & Backend, Minimum Budget)

This document explains how **WombCare-AI** was deployed in production with **separate GitHub repositories and hosting** for the frontend and backend, **zero changes to internal application logic**, **minimum ongoing cost**, and **no disruption to existing services**.

---

## 1. Live Production Endpoints & Repositories

| Component | Repository | Live Host / Platform | Live URL |
| :--- | :--- | :--- | :--- |
| **Frontend** | https://github.com/nitin-580/Wombcare-ai | **Vercel** (`nitin-580s-projects/wombcare-ai`, static CDN + edge rewrites) | https://wombcare-ai.vercel.app |
| **Backend** | https://github.com/nitin-580/Wombcare-ai-backend | **Google Cloud Run** (`womb-care` project, `asia-south1`, service `wombcare-ai-backend`) | https://wombcare-ai-backend-76858014616.asia-south1.run.app |

> **Isolation guarantee:** `wombcare-ai-backend` is a brand-new, standalone Cloud Run service in `asia-south1`, and `wombcare-ai` is a brand-new Vercel project. No existing services (`womb-care-backend`, `wombcare-b2b-api`, `ultrasound-moe-service`, `device-punar-backend`, `wombcare.in`, etc.) were modified or disrupted.

---

## 2. Architecture Overview

```text
User Browser (https://wombcare-ai.vercel.app)
   │
   ├── Static Pages & Assets (/, /analyzer.html, /style.css, /script.js, /logo.png)
   │     └──► Served directly from Vercel Global Edge CDN ($0/mo)
   │
   └── API Routes (/health, /analyze, /reset, /chat, /session/*, /docs, /openapi.json)
         └──► Proxied via vercel.json rewrites (same origin, zero script.js changes)
               └──► Google Cloud Run: wombcare-ai-backend (asia-south1)
                     ├── FastAPI + Uvicorn (--workers 1)
                     ├── Pipeline 1 (OpenCV / Pillow frame & cine-loop ingestion)
                     ├── Pipeline 2 (Local SQLite FTS5 kb.sqlite + FAISS image_vectors.npy)
                     ├── Pipeline 3 (OpenAI GPT-4o Vision 3-stage clinical pipeline)
                     └── Secret Manager: WOMBCARE_AI_OPENAI_API_KEY
```

### Why This Design Works Without Changing Internal Code
1. **`frontend/script.js` stays 100% untouched:** `script.js` calls relative same-origin endpoints (`/health`, `/analyze`, `/reset`). Using `vercel.json` edge rewrites routes those paths to Cloud Run while keeping everything on `https://wombcare-ai.vercel.app` from the browser's perspective (zero CORS issues, zero JS edits).
2. **`api.py` stays 100% untouched:** `api.py` checks `if FRONTEND_DIR.exists():` before mounting static files. Because `frontend/` is excluded from the backend repository and container, `api.py` automatically runs as a pure REST API.
3. **Single-worker / single-instance execution (`--workers 1`, `--max-instances 1`):**
   - `api.py` stores multi-turn sessions in an in-memory `_sessions` dictionary.
   - `excel_logger.py` writes to `Model sheet for output.xlsx` using an in-process `threading.Lock()`.
   - Running 1 container instance (`--max-instances 1`) with 1 Uvicorn worker (`--workers 1`) and `--concurrency 10` preserves session continuity and safe Excel locking while handling concurrent requests via FastAPI's threadpool.

---

## 3. Minimum-Budget & Efficiency Choices

| Choice | How It Saves Money Without Losing Efficiency |
| :--- | :--- |
| **Vercel Static Hosting (`$0/mo`)** | All 7 HTML pages, CSS, JS, and logos (~225 KB total) are served from Vercel's CDN at zero cost. |
| **Cloud Run Scale-to-Zero (`--min-instances 0`)** | Zero idle compute charges when no scans are being analyzed (uses GCP free tier: 180k vCPU-s & 360k GiB-s/month). |
| **`--cpu-boost` + `--cpu 2 --memory 2Gi`** | Speeds up cold-start imports (`cv2`, `numpy`, `faiss`) and runs Stage 2's 3 parallel GPT-4o Vision threads smoothly without OOM errors. |
| **`.dockerignore` excludes `rag-only/images/`** | `rag-only/images/` (76 MB of reference figures) is preserved in GitHub (`Wombcare-ai-backend`) but excluded from the Docker image because `api.py` and `pipeline2_rag.py` use `rag-only/indexes/image_vectors.npy` (190 KB) and `kb.sqlite` (5.8 MB) at runtime. This shrinks the container and accelerates cold starts. |
| **Local Pre-Built RAG (`kb.sqlite` + `image_vectors.npy`)** | Zero OpenAI Vector Store hosting fees and zero startup re-indexing costs. |
| **`GPT_MODEL=gpt-4o`** | Explicitly configured in Cloud Run (instead of the code's `gpt-4o-mini` fallback) so clinical accuracy matches `README.md` / `env.example`. |

---

## 4. Step-by-Step Deployment Commands Executed

### Step 1: Store `OPENAI_API_KEY` in Google Secret Manager
The secret was stored securely in GCP Secret Manager (project `womb-care`, project number `76858014616`) and granted to the Cloud Run compute service account:

```bash
printf '%s' "$OPENAI_API_KEY" | gcloud secrets create WOMBCARE_AI_OPENAI_API_KEY \
  --project=womb-care \
  --replication-policy=automatic \
  --data-file=-

gcloud secrets add-iam-policy-binding WOMBCARE_AI_OPENAI_API_KEY \
  --project=womb-care \
  --member="serviceAccount:76858014616-compute@developer.gserviceaccount.com" \
  --role="roles/secretmanager.secretAccessor"
```

### Step 2: Prepare & Push the Backend Repository (`nitin-580/Wombcare-ai-backend`)
Included only backend files (`api.py`, `aman_config.py`, `excel_logger.py`, `index_rag.py`, `pipeline1_ingestion.py`, `pipeline2_rag.py`, `pipeline3_fusion.py`, `requirements.txt`, `env.example`, `README.md`, `aman/`, `rag-only/`), plus:

**`Dockerfile`**:
```dockerfile
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api.py aman_config.py excel_logger.py index_rag.py \
     pipeline1_ingestion.py pipeline2_rag.py pipeline3_fusion.py ./
COPY aman/ ./aman/
COPY rag-only/ ./rag-only/

EXPOSE 8080

CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1 --timeout-keep-alive 180"]
```

**`.dockerignore`**:
```text
.git/
.gitignore
__pycache__/
*.py[cod]
*.log
.env
.DS_Store
README.md
HOW.md
rag-only/images/
```

Pushed to `git@github.com:nitin-580/Wombcare-ai-backend.git` (`main`).

### Step 3: Deploy Backend Container to Google Cloud Run
```bash
gcloud run deploy wombcare-ai-backend \
  --source . \
  --project womb-care \
  --region asia-south1 \
  --platform managed \
  --allow-unauthenticated \
  --port=8080 \
  --cpu=2 \
  --memory=2Gi \
  --cpu-boost \
  --min-instances=0 \
  --max-instances=1 \
  --concurrency=10 \
  --timeout=300 \
  --set-env-vars="GPT_MODEL=gpt-4o,DEFAULT_K_FRAMES=8" \
  --set-secrets="OPENAI_API_KEY=WOMBCARE_AI_OPENAI_API_KEY:latest" \
  --quiet
```
Live backend URL: `https://wombcare-ai-backend-76858014616.asia-south1.run.app`

### Step 4: Prepare & Push the Frontend Repository (`nitin-580/Wombcare-ai`)
Copied the contents of `frontend/` to the root of `Wombcare-ai` and added `vercel.json` to proxy API routes to Cloud Run without changing `script.js`:

**`vercel.json`**:
```json
{
  "rewrites": [
    { "source": "/health", "destination": "https://wombcare-ai-backend-76858014616.asia-south1.run.app/health" },
    { "source": "/analyze", "destination": "https://wombcare-ai-backend-76858014616.asia-south1.run.app/analyze" },
    { "source": "/reset", "destination": "https://wombcare-ai-backend-76858014616.asia-south1.run.app/reset" },
    { "source": "/chat", "destination": "https://wombcare-ai-backend-76858014616.asia-south1.run.app/chat" },
    { "source": "/session/:path*", "destination": "https://wombcare-ai-backend-76858014616.asia-south1.run.app/session/:path*" },
    { "source": "/docs", "destination": "https://wombcare-ai-backend-76858014616.asia-south1.run.app/docs" },
    { "source": "/openapi.json", "destination": "https://wombcare-ai-backend-76858014616.asia-south1.run.app/openapi.json" }
  ]
}
```
Pushed to `git@github.com:nitin-580/Wombcare-ai.git` (`main`).

### Step 5: Deploy Frontend to Vercel
```bash
vercel --prod --yes
```
Vercel created project `wombcare-ai`, connected it to `nitin-580/Wombcare-ai`, and aliased production to `https://wombcare-ai.vercel.app`.

---

## 5. Verification Results

Verified live after deployment:
* `GET https://wombcare-ai.vercel.app/` → `HTTP 200`
* `GET https://wombcare-ai.vercel.app/analyzer.html` → `HTTP 200`
* `GET https://wombcare-ai.vercel.app/health` → `HTTP 200` (`{"status":"ok"}`)
* `POST https://wombcare-ai.vercel.app/reset` → `HTTP 200` (`{"status":"cleared","cleared_sessions":0}`)
* `POST https://wombcare-ai.vercel.app/analyze` (text query) → `HTTP 200` (returned RAG-grounded clinical output from `kb.sqlite` + `gpt-4o` and `excel_status.saved = true`)

---

## 6. Operational Notes & Known Limits

1. **Vercel Rewrite Timeout & Body Limit (Hobby Plan):** Because `script.js` was kept completely untouched using `vercel.json` rewrites, requests going through `wombcare-ai.vercel.app/analyze` are subject to Vercel's external rewrite proxy timeout (~60s on Hobby). If multi-image or cine-loop `/analyze` calls take 60–90s and hit a Vercel 504 timeout, you can either:
   - Point `script.js` directly to `https://wombcare-ai-backend-76858014616.asia-south1.run.app` (Cloud Run allows up to **300s**, and CORS is already open in `api.py`), or
   - Upgrade/front with a reverse proxy with a 300s timeout.
2. **Ephemeral Container Disk (`Model sheet for output.xlsx`):** Cloud Run uses ephemeral container storage when scaling to zero (`--min-instances 0`). `Model sheet for output.xlsx` works during active container uptime, and resets whenever the container scales down and restarts.
3. **Redeploying Updates:**
   - **Frontend:** Push to `nitin-580/Wombcare-ai` (`main`) → Vercel auto-redeploys.
   - **Backend:** Push to `nitin-580/Wombcare-ai-backend` (`main`) and run the `gcloud run deploy wombcare-ai-backend ...` command above.
