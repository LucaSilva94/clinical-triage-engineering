"""Latência ponta a ponta da API (HTTP + inferência), com a API já rodando.

Uso:
    docker run --rm -p 8000:8000 clinical-triage-api
    uv run python benchmarks/benchmark_api.py [URL] [N]
"""

from __future__ import annotations

import http.client
import json
import statistics
import sys
from time import perf_counter_ns
from urllib.parse import urlparse

TEXT = "Recurrent seizures and severe headache after a cerebral lesion."


def main(url: str = "http://localhost:8000", n: int = 2000) -> None:
    parsed = urlparse(url)
    # conexão keep-alive, como um cliente real que reusa a conexão
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port or 80)
    body = json.dumps({"texto": TEXT})
    headers = {"Content-Type": "application/json"}

    def call() -> None:
        conn.request("POST", "/predict", body, headers)
        response = conn.getresponse()
        response.read()
        assert response.status == 200, response.status

    for _ in range(100):  # aquecimento
        call()
    times_ms = []
    for _ in range(n):
        start = perf_counter_ns()
        call()
        times_ms.append((perf_counter_ns() - start) / 1e6)

    q = statistics.quantiles(times_ms, n=100)
    print(f"{n} requisicoes sequenciais em {url}/predict")
    print(f"p50 {q[49]:.2f} ms | p95 {q[94]:.2f} ms | p99 {q[98]:.2f} ms")


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["http://localhost:8000"]), *map(int, sys.argv[2:3]))
