"""Compara a latência de inferência: sklearn (joblib) vs ONNX Runtime.

Mede só o modelo (texto cru -> probabilidades), sem HTTP. Os dois recebem os
mesmos textos, com aquecimento, e a ordem alterna a cada rodada para que uma
oscilação da máquina não favoreça um dos lados.

Uso:  uv run python benchmarks/benchmark_latency.py
"""

from __future__ import annotations

import json
import platform
from pathlib import Path
from time import perf_counter_ns

import joblib
import numpy as np
import onnxruntime as ort

from clinical_triage_engineering.data import TEXT_COL, load_processed
from clinical_triage_engineering.export_onnx import predict_onnx
from clinical_triage_engineering.train import MODELS_DIR

ROUNDS = 10
WARMUP = 100
SCENARIOS = {1: 500, 32: 30}  # tamanho do lote -> chamadas por rodada
RESULTS_PATH = Path(__file__).with_name("results.json")


def summarize(samples_ms: list[float]) -> dict:
    p50, p95, p99 = np.percentile(samples_ms, [50, 95, 99])
    return {
        "calls": len(samples_ms),
        "mean_ms": round(float(np.mean(samples_ms)), 4),
        "p50_ms": round(float(p50), 4),
        "p95_ms": round(float(p95), 4),
        "p99_ms": round(float(p99), 4),
    }


def main() -> None:
    model = joblib.load(MODELS_DIR / "model.joblib")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1  # o TF-IDF do sklearn também usa 1 thread
    session = ort.InferenceSession(MODELS_DIR / "model.onnx", options, providers=["CPUExecutionProvider"])
    predictors = {"sklearn": model.predict_proba, "onnx": lambda texts: predict_onnx(session, texts)}

    _, test = load_processed()
    texts = test[TEXT_COL].sample(frac=1, random_state=42).tolist()

    for predict in predictors.values():
        for text in texts[:WARMUP]:
            predict([text])

    results: dict = {
        "environment": {
            "cpu": platform.processor(),
            "os": platform.platform(),
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "rounds": ROUNDS,
        }
    }
    for batch_size, calls in SCENARIOS.items():
        batches = [[texts[(i * batch_size + j) % len(texts)] for j in range(batch_size)] for i in range(calls)]
        samples: dict[str, list[float]] = {name: [] for name in predictors}
        round_p50: dict[str, list[float]] = {name: [] for name in predictors}
        for round_index in range(ROUNDS):
            order = list(predictors) if round_index % 2 == 0 else list(reversed(predictors))
            for name in order:
                predict, elapsed = predictors[name], []
                for batch in batches:
                    start = perf_counter_ns()
                    predict(batch)
                    elapsed.append((perf_counter_ns() - start) / 1e6)
                samples[name].extend(elapsed)
                round_p50[name].append(float(np.median(elapsed)))
        scenario = {name: summarize(values) for name, values in samples.items()}
        ratios = [a / b for a, b in zip(round_p50["sklearn"], round_p50["onnx"])]
        scenario["speedup_p50"] = round(scenario["sklearn"]["p50_ms"] / scenario["onnx"]["p50_ms"], 2)
        scenario["speedup_p50_round_range"] = [round(min(ratios), 2), round(max(ratios), 2)]
        results[f"batch_{batch_size}"] = scenario

    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
