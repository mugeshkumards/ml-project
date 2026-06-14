import time
import json
import os
import logging
from datetime import datetime
from collections import defaultdict
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

LOG_DIR = Path(__file__).parent / "logs"
LOG_DIR.mkdir(exist_ok=True)
PREDICTION_LOG = LOG_DIR / "predictions.jsonl"
METRICS_LOG = LOG_DIR / "metrics.json"


class PredictionMonitor:
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.recent_predictions: list[dict] = []
        self.stats: dict = {
            "total_predictions": 0,
            "total_api_calls": 0,
            "avg_prediction_value": 0.0,
            "min_prediction": float("inf"),
            "max_prediction": float("-inf"),
            "error_count": 0,
        }

    def log_prediction(self, input_data: dict, prediction: float, latency_ms: float):
        record = {
            "timestamp": datetime.now().isoformat(),
            "input": input_data,
            "prediction": prediction,
            "latency_ms": round(latency_ms, 2),
        }
        with open(PREDICTION_LOG, "a") as f:
            f.write(json.dumps(record) + "\n")

        self.recent_predictions.append(prediction)
        if len(self.recent_predictions) > self.window_size:
            self.recent_predictions.pop(0)

        self.stats["total_predictions"] += 1
        self.stats["avg_prediction_value"] = sum(self.recent_predictions) / max(len(self.recent_predictions), 1)
        self.stats["min_prediction"] = min(self.stats["min_prediction"], prediction)
        self.stats["max_prediction"] = max(self.stats["max_prediction"], prediction)

    def log_api_call(self, endpoint: str, status: int, latency_ms: float):
        self.stats["total_api_calls"] += 1
        if status >= 400:
            self.stats["error_count"] += 1

    def log_error(self, error: str):
        record = {
            "timestamp": datetime.now().isoformat(),
            "error": str(error),
        }
        with open(Path(LOG_DIR) / "errors.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
        self.stats["error_count"] += 1

    def save_metrics(self):
        metrics = {
            **self.stats,
            "last_updated": datetime.now().isoformat(),
            "recent_window_size": len(self.recent_predictions),
        }
        with open(METRICS_LOG, "w") as f:
            json.dump(metrics, f, indent=2)

    def get_summary(self) -> dict:
        return {
            "total_predictions": self.stats["total_predictions"],
            "total_errors": self.stats["error_count"],
            "error_rate": round(
                self.stats["error_count"] / max(self.stats["total_api_calls"], 1) * 100,
                2,
            ),
            "avg_prediction_value": round(self.stats["avg_prediction_value"], 4),
            "prediction_range": [
                round(self.stats["min_prediction"], 4),
                round(self.stats["max_prediction"], 4),
            ],
        }


monitor = PredictionMonitor()

if __name__ == "__main__":
    import sys

    cmd = sys.argv[1] if len(sys.argv) > 1 else "summary"

    if cmd == "summary":
        print(json.dumps(monitor.get_summary(), indent=2))
    elif cmd == "tail":
        if PREDICTION_LOG.exists():
            with open(PREDICTION_LOG) as f:
                lines = f.readlines()
            for line in lines[-20:]:
                print(line.strip())
        else:
            print("No predictions logged yet.")
    elif cmd == "errors":
        error_log = LOG_DIR / "errors.jsonl"
        if error_log.exists():
            with open(error_log) as f:
                lines = f.readlines()
            for line in lines[-20:]:
                print(json.dumps(json.loads(line), indent=2))
        else:
            print("No errors logged yet.")
    else:
        print("Usage: python monitor.py [summary|tail|errors]")
