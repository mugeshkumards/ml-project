# House Price Prediction — End-to-End ML Deployment

A complete ML pipeline from training to production: predicts California house prices using a Random Forest model, served via FastAPI with a Streamlit frontend and Prometheus monitoring.

## Project Structure

| Path | Purpose |
|------|---------|
| `training/train.py` | Trains Ridge, RandomForest & GradientBoosting on California Housing data; logs experiments to MLflow; saves best model |
| `app/api.py` | FastAPI server — `/predict` (single), `/predict/batch` (CSV), `/metrics` (Prometheus), `/info`, `/health` |
| `app/frontend.py` | Streamlit UI — single prediction form, batch CSV upload, feature analysis |
| `app/schemas.py` | Pydantic request/response models with validation |
| `monitoring/monitor.py` | Prediction logging (JSONL), error tracking, drift stats summary |
| `run.py` | Launches training → API → UI in one command |
| `requirements.txt` | Python dependencies |

## Quick Start

```powershell
pip install -r requirements.txt
python training\train.py          # train model
uvicorn app.api:app --port 8000   # start API
streamlit run app\frontend.py     # start UI
```

Or all at once:
```powershell
python run.py --train
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Health check |
| GET | `/info` | Model metadata (name, RMSE, features) |
| GET | `/metrics` | Prometheus metrics (request count, latency) |
| POST | `/predict` | Single house price prediction |
| POST | `/predict/batch` | Batch prediction (array of instances) |

## Tech Stack

Python, scikit-learn, FastAPI, Streamlit, MLflow, Prometheus, joblib, Pydantic
