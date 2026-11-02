"""
scripts/measure_latency.py

Measures /predict latency against a real uvicorn process, plus an in-process
breakdown of where the time goes. Run from the repo root after training:

    python scripts/measure_latency.py --out data/processed/latency.json

Requests are sequential on one keep-alive connection, so these numbers are
service time on this machine, not latency under concurrent load.
"""

import argparse
import json
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.api.main import CustomerFeatures, customer_to_df, load_artifacts

CUSTOMER = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 3,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 89.5,
    "TotalCharges": 268.5,
}


def summarize(samples_s: list[float]) -> dict:
    ms = np.asarray(samples_s) * 1000
    return {
        "n": len(ms),
        "mean_ms": round(float(ms.mean()), 3),
        "p50_ms": round(float(np.percentile(ms, 50)), 3),
        "p95_ms": round(float(np.percentile(ms, 95)), 3),
        "p99_ms": round(float(np.percentile(ms, 99)), 3),
    }


def timed(fn, n: int, warmup: int) -> list[float]:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(n):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return samples


def measure_stages(n: int, warmup: int) -> dict:
    """Time each step of /predict in-process, without HTTP."""
    state = load_artifacts()
    customer = CustomerFeatures(**CUSTOMER)
    engineer, preprocessor, model = (
        state["engineer"],
        state["preprocessor"],
        state["model"],
    )
    df = customer_to_df(customer)
    df_eng = engineer.transform(df)
    X = preprocessor.transform(df_eng)

    def full_inference():
        model.predict_proba(
            preprocessor.transform(engineer.transform(customer_to_df(customer)))
        )

    stages = {
        "build_dataframe": lambda: customer_to_df(customer),
        "feature_engineering": lambda: engineer.transform(df),
        "preprocessing": lambda: preprocessor.transform(df_eng),
        "model_predict_proba_only": lambda: model.predict_proba(X),
        "full_inference_no_http": full_inference,
    }
    return {name: summarize(timed(fn, n, warmup)) for name, fn in stages.items()} | {
        "model_class": type(model).__name__
    }


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def measure_http(n: int, warmup: int) -> dict:
    """Time POST /predict end to end against a separate uvicorn process."""
    port = free_port()
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "src.api.main:app",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ]
    )
    base = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(base_url=base, timeout=10) as client:
            for _ in range(120):
                try:
                    if client.get("/health").status_code == 200:
                        break
                except httpx.TransportError:
                    time.sleep(0.5)
            else:
                raise RuntimeError("API did not become healthy")

            def post():
                client.post("/predict", json=CUSTOMER).raise_for_status()

            return summarize(timed(post, n, warmup))
    finally:
        server.terminate()
        server.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=2000)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--out", default="data/processed/latency.json")
    args = parser.parse_args()

    results = {
        "machine": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "setup": "1 uvicorn worker, localhost, sequential keep-alive requests",
        "warmup_requests_discarded": args.warmup,
        "http_predict": measure_http(args.requests, args.warmup),
        "in_process_stages": measure_stages(args.requests, args.warmup),
    }
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
