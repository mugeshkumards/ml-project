import subprocess
import sys
import os
import signal
import time
import argparse

PROCESSES = []


def cleanup(signum=None, frame=None):
    print("\nShutting down...")
    for proc in PROCESSES:
        proc.terminate()
    for proc in PROCESSES:
        proc.wait(timeout=5)
    sys.exit(0)


signal.signal(signal.SIGINT, cleanup)
signal.signal(signal.SIGTERM, cleanup)


def main():
    parser = argparse.ArgumentParser(description="Run the ML pipeline")
    parser.add_argument("--train", action="store_true", help="Train model first")
    parser.add_argument("--no-api", action="store_true", help="Skip API server")
    parser.add_argument("--no-ui", action="store_true", help="Skip Streamlit UI")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))

    if args.train:
        print("=" * 50)
        print("Training model...")
        print("=" * 50)
        result = subprocess.run(
            [sys.executable, "-m", "training.train"],
            cwd=base_dir,
        )
        if result.returncode != 0:
            print("Training failed!")
            sys.exit(1)
        print("Training complete!\n")

    api_proc = None
    ui_proc = None

    if not args.no_api:
        print("Starting FastAPI server on port 8000...")
        api_proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000", "--reload"],
            cwd=base_dir,
        )
        PROCESSES.append(api_proc)
        time.sleep(2)

    if not args.no_ui:
        print("Starting Streamlit UI...")
        ui_proc = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", "app/frontend.py", "--server.port", "8501"],
            cwd=base_dir,
        )
        PROCESSES.append(ui_proc)

    print("\n" + "=" * 50)
    print("All services running!")
    print("  API:      http://localhost:8000")
    print("  Docs:     http://localhost:8000/docs")
    print("  UI:       http://localhost:8501")
    print("  Metrics:  http://localhost:8000/metrics")
    print("=" * 50)
    print("\nPress Ctrl+C to stop all services.\n")

    try:
        if api_proc:
            api_proc.wait()
        if ui_proc:
            ui_proc.wait()
    except KeyboardInterrupt:
        cleanup()


if __name__ == "__main__":
    main()
