from __future__ import annotations

import threading
import time


class MetricsRegistry:
    """In-process Prometheus text-format metrics for CALS."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._started_at = time.monotonic()
        self._requests_total: dict[tuple[str, str, str], int] = {}
        self._request_seconds: dict[tuple[str, str], list[float]] = {}
        self._tokens: dict[tuple[str, str, str], int] = {}
        self._failures: dict[tuple[str, str, str], int] = {}
        self._timings: dict[tuple[str, str, str], list[float]] = {}

    @staticmethod
    def _label(key: str, value: str) -> str:
        escaped = str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')
        return f'{key}="{escaped}"'

    def observe_request(
        self,
        *,
        endpoint: str,
        model: str,
        status: str,
        duration_seconds: float,
    ) -> None:
        """Record a completed HTTP request."""
        with self._lock:
            key = (endpoint, model, status)
            self._requests_total[key] = self._requests_total.get(key, 0) + 1
            duration_key = (endpoint, model)
            self._request_seconds.setdefault(duration_key, []).append(duration_seconds)

    def observe_tokens(self, *, endpoint: str, model: str, kind: str, count: int) -> None:
        with self._lock:
            key = (endpoint, model, kind)
            self._tokens[key] = self._tokens.get(key, 0) + count

    def observe_timing(self, *, endpoint: str, model: str, phase: str, seconds: float) -> None:
        with self._lock:
            key = (endpoint, model, phase)
            self._timings.setdefault(key, []).append(seconds)

    def observe_failure(self, *, endpoint: str, model: str, error_type: str) -> None:
        with self._lock:
            key = (endpoint, model, error_type)
            self._failures[key] = self._failures.get(key, 0) + 1

    def render(self, *, loaded_model: str | None = None, default_model: str | None = None) -> str:
        with self._lock:
            lines: list[str] = []
            lines.append("# HELP cals_uptime_seconds Process uptime in seconds.")
            lines.append("# TYPE cals_uptime_seconds gauge")
            lines.append(f"cals_uptime_seconds {time.monotonic() - self._started_at:.6f}")

            lines.append("# HELP cals_model_loaded Whether the model alias is currently loaded (1) or not (0).")
            lines.append("# TYPE cals_model_loaded gauge")
            for alias in self._model_aliases(default_model):
                value = 1 if alias == loaded_model else 0
                lines.append(f"cals_model_loaded{{{self._label('alias', alias)}}} {value}")

            lines.append("# HELP cals_requests_total Total HTTP requests by endpoint, model, and status.")
            lines.append("# TYPE cals_requests_total counter")
            for (endpoint, model, status), count in sorted(self._requests_total.items()):
                labels = ",".join(
                    (
                        self._label("endpoint", endpoint),
                        self._label("model", model),
                        self._label("status", status),
                    )
                )
                lines.append(f"cals_requests_total{{{labels}}} {count}")

            lines.append("# HELP cals_request_seconds_request Duration summary by endpoint and model.")
            lines.append("# TYPE cals_request_seconds_request summary")
            for (endpoint, model), durations in sorted(self._request_seconds.items()):
                if not durations:
                    continue
                count = len(durations)
                total = sum(durations)
                labels = ",".join((self._label("endpoint", endpoint), self._label("model", model)))
                lines.append(
                    f'cals_request_seconds_request{{{labels},quantile="0.5"}} '
                    f"{_quantile(durations, 0.5):.6f}"
                )
                lines.append(
                    f'cals_request_seconds_request{{{labels},quantile="0.9"}} '
                    f"{_quantile(durations, 0.9):.6f}"
                )
                lines.append(
                    f'cals_request_seconds_request{{{labels},quantile="0.99"}} '
                    f"{_quantile(durations, 0.99):.6f}"
                )
                lines.append(f'cals_request_seconds_request{{{labels}}} sum={total:.6f} count={count}')

            lines.append("# HELP cals_tokens_total Token counts by endpoint, model, and kind.")
            lines.append("# TYPE cals_tokens_total counter")
            for (endpoint, model, kind), count in sorted(self._tokens.items()):
                labels = ",".join(
                    (
                        self._label("endpoint", endpoint),
                        self._label("model", model),
                        self._label("kind", kind),
                    )
                )
                lines.append(f"cals_tokens_total{{{labels}}} {count}")

            lines.append("# HELP cals_request_timing_seconds Generation phase durations by endpoint, model, and phase.")
            lines.append("# TYPE cals_request_timing_seconds summary")
            for (endpoint, model, phase), values in sorted(self._timings.items()):
                if not values:
                    continue
                count = len(values)
                total = sum(values)
                labels = ",".join(
                    (
                        self._label("endpoint", endpoint),
                        self._label("model", model),
                        self._label("phase", phase),
                    )
                )
                lines.append(
                    f'cals_request_timing_seconds{{{labels},quantile="0.5"}} '
                    f"{_quantile(values, 0.5):.6f}"
                )
                lines.append(
                    f'cals_request_timing_seconds{{{labels},quantile="0.9"}} '
                    f"{_quantile(values, 0.9):.6f}"
                )
                lines.append(f'cals_request_timing_seconds{{{labels}}} sum={total:.6f} count={count}')

            lines.append("# HELP cals_failures_total Failures by endpoint, model, and error type.")
            lines.append("# TYPE cals_failures_total counter")
            for (endpoint, model, error_type), count in sorted(self._failures.items()):
                labels = ",".join(
                    (
                        self._label("endpoint", endpoint),
                        self._label("model", model),
                        self._label("error_type", error_type),
                    )
                )
                lines.append(f"cals_failures_total{{{labels}}} {count}")

            return "\n".join(lines) + "\n"

    def _model_aliases(self, default_model: str | None) -> list[str]:
        aliases: set[str] = set()
        for model in self._requests_total:
            aliases.add(model[1])
        for model in self._request_seconds:
            aliases.add(model[1])
        for model in self._tokens:
            aliases.add(model[1])
        for model in self._failures:
            aliases.add(model[1])
        if default_model:
            aliases.add(default_model)
        return sorted(aliases)


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    weight = index - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight