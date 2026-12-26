"""Bounded HTTP transport for Flo's internal CPU classifier."""

from __future__ import annotations

import http.client
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from flo_decision.routing_signals import LANES


def flag(name: str, default: str = "false") -> bool:
    value = os.getenv(name, default).strip().lower()
    if value not in ("true", "false"):
        raise ValueError(f"{name} must be true or false")
    return value == "true"


@dataclass
class DecisionResult:
    ok: bool
    latency_ms: float
    status: int | None
    body: dict[str, Any] | None
    error: str | None = None


def scores_to_answers(scores):
    """Validate before converting the model's relative weights to policy signals."""
    if not isinstance(scores, dict) or not scores or set(scores) - set(LANES):
        raise ValueError("no usable lanes")
    if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in scores.values()):
        raise ValueError("invalid score")
    if not math.isclose(sum(scores.values()), 1.0, abs_tol=1e-5):
        raise ValueError("invalid total")
    answers = {"category": {"choice": max(scores, key=scores.get), "probabilities": scores}}
    answers.update({"need_" + lane: {"score": score} for lane, score in scores.items()})
    return {"answers": answers}


class DecisionsClient:
    def __init__(self, url, model, timeout_s):
        parts = urlsplit(url)
        if (
            parts.scheme not in ("http", "https")
            or not parts.hostname
            or parts.username is not None
            or parts.path not in ("", "/")
            or parts.query
            or parts.fragment
            or not model
            or not 0 < timeout_s <= 30
        ):
            raise ValueError("invalid internal decision service configuration")
        self.connection = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        self.host, self.port = parts.hostname, parts.port
        self.model, self.timeout_s = model, timeout_s

    @classmethod
    def from_env(cls):
        return cls(
            os.getenv("DECISION_MODEL_URL", "http://flo-decision:8080"),
            os.getenv("DECISION_MODEL_NAME", "flo-decision"),
            float(os.getenv("DECISION_TIMEOUT_SECONDS", "0.8")),
        )

    def decide(self, state):
        start = time.monotonic()
        status = result = error = None
        conn = self.connection(self.host, self.port, timeout=self.timeout_s)
        try:
            payload = json.dumps(
                {"model": self.model, "query": state["user_query"], "previous_lanes": state.get("previous_lanes", [])}
            ).encode()
            conn.request("POST", "/v1/decisions", payload, {"Content-Type": "application/json"})
            response = conn.getresponse()
            status = response.status
            if status != 200:
                error = "http_error"
            else:
                raw = response.read(16385)
                if len(raw) > 16384:
                    raise ValueError
                data = json.loads(raw)
                if data["model"] != self.model:
                    raise ValueError
                if data["scores"] == {}:
                    error = "deferred"
                else:
                    result = scores_to_answers(data["scores"])
        except TimeoutError:
            error = "timeout"
        except (ValueError, KeyError, TypeError, RecursionError):
            error = "invalid_response"
        except (OSError, http.client.HTTPException):
            error = "unavailable"
        finally:
            conn.close()
        return DecisionResult(result is not None, (time.monotonic() - start) * 1000, status, result, error)
