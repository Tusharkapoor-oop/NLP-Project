"""Smoke-test a running instance of the API.

Used in CI after `docker run`, and locally after `uvicorn`.

    python scripts/smoke_test.py --base-url http://localhost:8000
"""

from __future__ import annotations

import argparse
import sys

import httpx

SAMPLE_TEXTS = [
    "The team won the championship after a dramatic final.",
    "Stock markets rallied as inflation cooled.",
    "A new smartphone chip promises twice the speed.",
    "The president met foreign leaders to discuss trade.",
]


def fail(message: str) -> None:
    print(f"FAIL: {message}", file=sys.stderr)
    raise SystemExit(1)


def check(condition: bool, message: str) -> None:
    if not condition:
        fail(message)
    print(f"  ok  {message}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--tier", default=None)
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help=(
            "Per-request timeout in seconds. The default is deliberately generous: "
            "a tier that was not preloaded is loaded lazily on its first request, and "
            "the gold model needs ~39 s to load on a CPU-only host. A tight timeout "
            "here reports a false failure for a slow-but-healthy service."
        ),
    )
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    print(f"Smoke-testing {base} (per-request timeout {args.timeout:.0f}s)")

    with httpx.Client(base_url=base, timeout=args.timeout) as client:
        # --- probes ---
        response = client.get("/healthz")
        check(response.status_code == 200, "GET /healthz returns 200")

        response = client.get("/readyz")
        check(response.status_code == 200, "GET /readyz returns 200")
        ready = response.json()
        check(ready.get("ready") is True, "service reports ready")

        # --- catalogue ---
        response = client.get("/v1/tiers")
        check(response.status_code == 200, "GET /v1/tiers returns 200")
        tiers = response.json()
        check(len(tiers) == 3, "three tiers are described")
        check(any(t["ready"] for t in tiers), "at least one tier has artifacts")

        # --- single prediction ---
        payload = {"text": SAMPLE_TEXTS[0]}
        if args.tier:
            payload["tier"] = args.tier
        response = client.post("/v1/predict", json=payload)
        check(response.status_code == 200, "POST /v1/predict returns 200")
        body = response.json()

        for field in ("label", "confidence", "scores", "tier", "model_version", "latency_ms"):
            check(field in body, f"response contains '{field}'")

        check(0.0 <= body["confidence"] <= 1.0, "confidence within [0, 1]")
        check(len(body["scores"]) == 4, "four class scores returned")

        probs = [score["probability"] for score in body["scores"]]
        check(probs == sorted(probs, reverse=True), "scores sorted descending")
        check(abs(sum(probs) - 1.0) < 1e-4, "scores sum to 1")
        check(body["label"] == body["scores"][0]["label"], "top label matches first score")

        print(
            f"  -> predicted '{body['label']}' with {body['confidence']:.1%} on tier '{body['tier']}'"
        )

        # --- batch ---
        response = client.post("/v1/predict/batch", json={"texts": SAMPLE_TEXTS})
        check(response.status_code == 200, "POST /v1/predict/batch returns 200")
        batch = response.json()
        check(len(batch["predictions"]) == len(SAMPLE_TEXTS), "one prediction per input")

        # --- validation ---
        response = client.post("/v1/predict", json={"text": ""})
        check(response.status_code == 422, "empty text rejected with 422")

        # --- metrics ---
        response = client.get("/metrics")
        check(response.status_code == 200, "GET /metrics returns 200")
        check("newsclass_predictions_total" in response.text, "prediction counter is exposed")

        # --- explainability ---
        response = client.post("/v1/explain", json={"text": SAMPLE_TEXTS[2]})
        check(response.status_code == 200, "POST /v1/explain returns 200")
        explanation = response.json()
        check("explanation_method" in explanation, "explanation states its method")
        check(isinstance(explanation.get("tokens"), list), "explanation returns token evidence")
        reasoning = explanation.get("reasoning") or {}
        check(bool(reasoning.get("summary")), "reasoning explains the verdict in words")
        check(
            reasoning.get("confidence_band") in {"high", "moderate", "low", "very low"},
            "reasoning reports a confidence band",
        )
        check(bool(reasoning.get("caveat")), "reasoning states its own limitations")

        # --- feedback ledger (read-only) ---
        response = client.get("/v1/feedback")
        check(response.status_code == 200, "GET /v1/feedback returns 200")
        feedback = response.json()
        check(
            "entries" in feedback and "summary" in feedback, "feedback ledger is shaped correctly"
        )

        # --- live insights ---
        response = client.get("/v1/insights")
        check(response.status_code == 200, "GET /v1/insights returns 200")
        insights = response.json()
        check("window" in insights, "insights expose their traffic window")
        check(insights.get("empty") is False, "insights reflect the predictions just made")

        # --- the shipped UI and its assets ---
        response = client.get("/")
        check(response.status_code == 200, "GET / returns the single-page UI")
        check("Wire Desk" in response.text, "UI markup is present")
        response = client.get("/static/assets/app.js")
        check(response.status_code == 200, "UI JavaScript asset is served")
        check("fileStory" in response.text, "UI asset is the real application script")
        response = client.get("/static/assets/styles.css")
        check(response.status_code == 200, "UI stylesheet is served")

        # --- the model lab ---
        response = client.get("/lab")
        check(response.status_code == 200, "GET /lab returns the model lab")
        check("Model Lab" in response.text, "lab markup is present")
        response = client.get("/static/assets/lab.js")
        check(response.status_code == 200, "lab script is served")
        check("/v1/predict" in response.text, "lab script calls the prediction API")
        response = client.get("/static/assets/lab.css")
        check(response.status_code == 200, "lab stylesheet is served")

        # --- consistency across tiers ---
        ready_tiers = {t["tier"] for t in tiers if t["ready"]}
        for candidate in ("bronze", "silver", "gold"):
            if candidate not in ready_tiers:
                continue
            response = client.post("/v1/predict", json={"text": SAMPLE_TEXTS[1], "tier": candidate})
            check(response.status_code == 200, f"tier '{candidate}' serves a prediction")

    print("\nAll smoke tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
