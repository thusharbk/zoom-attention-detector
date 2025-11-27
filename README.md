# Facial Expression–Based Attention Detection (Starter Kit)

This starter packs a real-time pipeline that estimates an **attention score (0–100)** from the webcam using:
- **Emotion probabilities** (DeepFace)
- **Eye openness + simple blink proxy** (MediaPipe Face Mesh landmarks)
- **Coarse head orientation** (yaw/pitch approximation)

> ⚠️ This is an educational baseline. For research or production, validate thoroughly and follow privacy/consent laws.

---

## Quick Start (Local)

**1) Create a virtual env and install deps**
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

**2) Run the Streamlit dashboard**
```bash
streamlit run app/streamlit_app.py
```
Then open the printed local URL in your browser.

**Alternative:**  
```bash
bash scripts/run_local.sh
```

---

## Quick Start (Google Colab)

1. Upload this zip to Colab or clone your GitHub repo containing it.  
2. In Colab, run:
```python
!pip install -r requirements.txt
!streamlit run app/streamlit_app.py & npx localtunnel --port 8501
```
3. Click the tunnel URL to access the dashboard.

> Tip: If Colab blocks webcam in Streamlit, test using a **sample video file**: change `VIDEO_SOURCE` in `app/streamlit_app.py` to your file path.

---

## Quick Start (AWS SageMaker Studio)

SageMaker is great for training and packaging. For **real‑time webcam**, you typically run the dashboard locally or on an EC2/Studio app with a browser-accessible endpoint.

**Suggested flow:**
1. Open a **Studio Image** with system packages, then:
```bash
pip install -r requirements.txt
```
2. For dashboard access, either:
   - Use **Studio Web App Ports** (expose Streamlit 8501), or
   - Run Streamlit on an EC2 instance and connect via SSH tunnel / ALB.
3. For model training at scale, adapt `notebooks/01_quickstart.ipynb` and move training into a SageMaker Training Job.

---

## Files

- `src/attention_score.py` — Combines signals into a 0–100 attention score.
- `src/vision_pipeline.py` — Face/landmarks via MediaPipe; utils for eye aspect ratio and yaw/pitch heuristics.
- `app/streamlit_app.py` — Real-time dashboard showing frame, top emotions, and attention score.
- `notebooks/01_quickstart.ipynb` — A walk-through notebook to try pieces step-by-step.
- `scripts/run_local.sh` — One-liner local run helper.
- `requirements.txt` — Python dependencies.

---

## Roadmap Ideas

- Replace DeepFace with a custom fine-tuned emotion model (AffectNet/FER2013).
- Better **head pose** via solvePnP with stable 3D landmark mapping.
- Eye-gaze direction and blink detection with temporal smoothing (Kalman/EMA).
- Aggregate per-user stats when fed multi-person frames (gallery view / Zoom SDK).

---

## Ethics & Privacy

- **Get explicit consent** from participants.
- **Do not store** raw video; if needed, store anonymized metrics only.
- Provide an **opt‑out**. Use locally (edge) where possible.
