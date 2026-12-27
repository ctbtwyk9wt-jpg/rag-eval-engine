"""In-process Prometheus-style metrics registry."""

from __future__ import annotations

import threading
import time
from collections import defaultdict


class MetricsRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = defaultdict(float)
        self._gauges: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._started = time.time()
        self.inc("rag_process_start_time_seconds", value=self._started)

    def inc(self, name: str, value: float = 1.0, **labels: str) -> None:
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            if name.endswith("_seconds") and "start_time" in name:
                self._gauges[key] = value
            else:
                self._counters[key] += value

    def set_gauge(self, name: str, value: float, **labels: str) -> None:
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            self._gauges[key] = value

    def observe_latency(self, name: str, latency_ms: float, **labels: str) -> None:
        self.inc(f"{name}_count", **labels)
        self.inc(f"{name}_sum_ms", value=latency_ms, **labels)

    def render(self) -> str:
        lines = [
            "# HELP rag_up 1 if the process is serving.",
            "# TYPE rag_up gauge",
            "rag_up 1",
        ]
        with self._lock:
            items = list(self._counters.items()) + list(self._gauges.items())
        grouped: dict[str, list[tuple[tuple[tuple[str, str], ...], float]]] = defaultdict(list)
        for (name, labels), value in items:
            grouped[name].append((labels, value))
        for name in sorted(grouped):
            metric_type = (
                "gauge" if name in {item[0][0] for item in self._gauges.items()} else "counter"
            )
            if name.endswith("_seconds") or name.endswith("_sum_ms"):
                metric_type = "gauge" if name.endswith("_seconds") else "counter"
            lines.append(f"# TYPE {name} {metric_type}")
            for labels, value in grouped[name]:
                if labels:
                    label_str = ",".join(f'{key}="{val}"' for key, val in labels)
                    lines.append(f"{name}{{{label_str}}} {value}")
                else:
                    lines.append(f"{name} {value}")
        return "\n".join(lines) + "\n"
