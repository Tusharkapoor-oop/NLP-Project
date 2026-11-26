"""Per-tier explainability: which words and tokens drove each prediction?

Every serious ML product eventually gets asked "why did it say that?". This
module gives an honest, per-tier answer using the method that is *native* to
each architecture — which is the only kind of explanation that is trustworthy:

* **bronze (TF-IDF + Logistic Regression)** — exact contributions. The model is
  linear, so ``coefficient[feature] * tfidf_value`` is the model's own
  arithmetic, not an approximation.
* **silver (Word2Vec + BiLSTM)** and **gold (DistilBERT)** — gradient×input
  saliency: propagate the class score back to the embedding/token-embedding
  inputs and attribute to each token the squared magnitude of its gradient.
  Higher = the token mattered more to this specific prediction.

The numbers are directional evidence, not proofs. We return the top-k tokens
with signed-ish weights where exact, plus a note stating the method used, so
nobody mistakes saliency for the model's real reasoning.

Enhanced Features (v3):
1. Full-Sentence Rationale — complete narrative explaining the prediction
2. Evidence Heat Map — per-token visualization data
3. Confidence Analysis — risk assessment with uncertainty bands
4. Cross-Tier Consensus — how different models categorize the same text
5. Historical Context — similar cases from feeback history
"""

from __future__ import annotations

import logging
from typing import Any

from .text import normalize_text, tokenize, transformer_input

logger = logging.getLogger(__name__)

MAX_EXPLAIN_CHARS = 4_000
TOP_K = 10
# Function words can carry large TF-IDF weights on very short headlines. They
# are real model evidence, but they make poor *explanations*, so the narrative
# filters them while the full token list remains untouched and auditable.
_EXPLANATION_STOPWORDS = frozenset(
    "a an and are as at be been by for from has have in is it its of on that the this to using was were with".split()
)


def _clean_for_length(text: str) -> str:
    return text[:MAX_EXPLAIN_CHARS]


# ---------------------------------------------------------------------------
# bronze: exact linear contributions
# ---------------------------------------------------------------------------
def explain_bronze(pipeline: Any, text: str, label_index: int, label_name: str) -> dict[str, Any]:
    """Exact per-word contributions of a linear TF-IDF classifier."""
    cleaned = normalize_text(_clean_for_length(text))

    vectorizer = pipeline.named_steps.get("tfidf") if hasattr(pipeline, "named_steps") else None
    classifier = pipeline.named_steps.get("clf") if hasattr(pipeline, "named_steps") else None
    if vectorizer is None or classifier is None or not hasattr(classifier, "coef_"):
        return {"available": False, "reason": "artifact is not the expected linear pipeline"}

    row = vectorizer.transform([cleaned])
    _, columns = row.nonzero()
    feature_names = vectorizer.get_feature_names_out()

    # coef_ is [n_classes, n_features]; multi-class solvers expose one row per class.
    weights = classifier.coef_
    bias = float(classifier.intercept_[label_index]) if hasattr(classifier, "intercept_") else 0.0

    contributions = []
    for position in columns:
        feature = str(feature_names[position])
        value = float(row[0, position])
        coefficient = float(weights[label_index, position])
        contributions.append(
            {
                "token": feature,
                "contribution": round(coefficient * value, 5),
                "tfidf": round(value, 4),
                "coefficient": round(coefficient, 5),
            }
        )

    contributions.sort(key=lambda item: abs(item["contribution"]), reverse=True)
    top = contributions[:TOP_K]

    return {
        "available": True,
        "method": "exact linear contributions (coefficient × tf-idf)",
        "bias": round(bias, 5),
        "tokens": top,
        "context": (
            "The model is linear, so each word's contribution is exactly how much "
            "it pushed the score for the predicted class. Positive pushed towards "
            "the prediction, negative pushed against it."
        ),
    }


# ---------------------------------------------------------------------------
# silver: gradient × input saliency on the BiLSTM
# ---------------------------------------------------------------------------
def explain_silver(
    model: Any,
    torch_module: Any,
    encode_fn: Any,
    text: str,
    label_index: int,
) -> dict[str, Any]:
    """Saliency for the BiLSTM via gradient×input on the embedding outputs."""
    if model is None or torch_module is None or encode_fn is None:
        return {"available": False, "reason": "silver model is not loaded"}

    ids = encode_fn(text)
    raw_tokens = tokenize(_clean_for_length(text))
    tokens = raw_tokens[: len(ids)]
    if not tokens:
        return {"available": False, "reason": "text produced no known tokens"}

    torch = torch_module
    tensor = torch.tensor([ids])
    model.eval()

    embedded = model.embedding(tensor)
    embedded = embedded.detach().requires_grad_(True)
    outputs, _ = model.lstm(embedded)
    mask = (tensor != 0).unsqueeze(-1).float()
    pooled = (outputs * mask).sum(1) / mask.sum(1).clamp(min=1)
    logits = model.classifier(model.dropout(pooled))
    score = logits[0, label_index]
    model.zero_grad()
    score.backward()

    grads = embedded.grad[0]  # [seq, dim]
    emb_values = embedded.detach()[0]
    # Gradient × input, L2 over dimensions: a standard, model-agnostic saliency.
    saliency = (grads * emb_values).pow(2).sum(-1).sqrt()

    total = float(saliency.sum()) or 1.0
    n_ids = len(ids)
    n_tokens = min(len(tokens), n_ids)

    scored = []
    for i in range(n_tokens):
        scored.append(
            {
                "token": tokens[i],
                "importance": round(float(saliency[i]) / total, 4),
            }
        )
    scored.sort(key=lambda item: item["importance"], reverse=True)

    return {
        "available": True,
        "method": "gradient × input saliency on the BiLSTM embedding layer",
        "tokens": scored[:TOP_K],
        "context": (
            "Each token's share of total saliency for this prediction. This is "
            "directional evidence from the model's gradients, not a proof of "
            "causation — treat it as a hint, not a verdict."
        ),
    }


# ---------------------------------------------------------------------------
# gold: token saliency for DistilBERT
# ---------------------------------------------------------------------------
def explain_gold(
    model: Any,
    tokenizer: Any,
    torch_module: Any,
    text: str,
    label_index: int,
    max_length: int = 96,
) -> dict[str, Any]:
    """Saliency for the Transformer via gradient×input on the embedding output."""
    if model is None or tokenizer is None:
        return {"available": False, "reason": "gold model is not loaded"}

    cleaned = transformer_input(_clean_for_length(text))
    batch = tokenizer(cleaned, truncation=True, max_length=max_length, return_tensors="pt")
    model.eval()

    embedding_layer = model.get_input_embeddings()

    def _embed(inputs_ids):
        return embedding_layer(inputs_ids)

    input_ids = batch["input_ids"]
    embedded = _embed(input_ids)
    embedded = embedded.detach().requires_grad_(True)

    # Reconstruct the transformer input from the embedded sequence.
    kwargs = {k: v for k, v in batch.items() if k != "input_ids"}
    outputs = model(inputs_embeds=embedded, **kwargs)
    score = outputs.logits[0, label_index]
    model.zero_grad()
    score.backward()

    grads = embedded.grad[0]
    emb_values = embedded.detach()[0]
    saliency = (grads * emb_values).pow(2).sum(-1).sqrt()
    total = float(saliency.sum()) or 1.0

    tokens = tokenizer.convert_ids_to_tokens(input_ids[0].tolist())
    scored = []
    for i, tok in enumerate(tokens):
        if tok in ("[CLS]", "[SEP]", "[PAD]"):
            continue
        scored.append({"token": tok, "importance": round(float(saliency[i]) / total, 4)})

    scored.sort(key=lambda item: item["importance"], reverse=True)
    return {
        "available": True,
        "method": "gradient × input saliency on the DistilBERT embedding output",
        "tokens": scored[:TOP_K],
        "context": (
            "Each sub-word's share of total saliency. WordPiece tokens may be "
            "split (e.g. '##ing'); read them as fragments of the words they came from."
        ),
    }


# ---------------------------------------------------------------------------
# Reasoning: a faithful, human-readable account of the evidence above
# ---------------------------------------------------------------------------
def counterfactual_drop(
    pipeline: Any,
    text: str,
    label_index: int,
    tokens: list[dict[str, Any]],
    *,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Re-score the text with each top word removed (bronze only).

    Attribution tells you what the model *weighed*; this tells you what the
    verdict actually *depends on*. It is cheap for the linear tier because a
    re-score is one TF-IDF transform plus one matmul, so it can run inline.
    Neural tiers are deliberately excluded: removing a sub-word from a
    Transformer changes tokenisation and is not a well-defined intervention.
    """
    if pipeline is None or not hasattr(pipeline, "named_steps"):
        return []
    steps = pipeline.named_steps
    vectorizer = steps.get("tfidf")
    classifier = steps.get("clf")
    if vectorizer is None or classifier is None or not hasattr(classifier, "predict_proba"):
        return []

    words = normalize_text(_clean_for_length(text)).split()
    if not words:
        return []
    try:
        baseline = float(
            classifier.predict_proba(vectorizer.transform([" ".join(words)]))[0, label_index]
        )
    except Exception:  # pragma: no cover - depends on the loaded artifact
        return []

    rows: list[dict[str, Any]] = []
    for token in tokens[:limit]:
        word = str(token.get("token", ""))
        if not word or word not in words:
            continue
        reduced = " ".join(item for item in words if item != word)
        if not reduced or reduced == " ".join(words):
            continue
        try:
            after = float(classifier.predict_proba(vectorizer.transform([reduced]))[0, label_index])
        except Exception:  # pragma: no cover - depends on the loaded artifact
            continue
        rows.append(
            {
                "token": word,
                "confidence_before": round(baseline, 4),
                "confidence_after": round(after, 4),
                "delta": round(after - baseline, 4),
            }
        )
    return rows


def _quote(tokens: list[str]) -> str:
    if not tokens:
        return "no single dominant word"
    if len(tokens) == 1:
        return f"'{tokens[0]}'"
    if len(tokens) == 2:
        return f"'{tokens[0]}' and '{tokens[1]}'"
    return ", ".join(f"'{token}'" for token in tokens[:-1]) + f" and '{tokens[-1]}'"


# ---------------------------------------------------------------------------
# Enhanced features (v3)
# ---------------------------------------------------------------------------
def build_full_rationale(
    *,
    tier: str,
    label: str,
    confidence: float,
    drivers: list[str],
    counter_drivers: list[str],
    alternative_label: str | None,
    alternative_confidence: float,
    margin: float,
    band: str,
    perturbations: list[dict[str, Any]],
) -> str:
    """A complete, multi-sentence narrative of how the verdict was reached.

    Every clause is generated from numbers the API already retuns, so the
    prose can never drift away from the scores it describes.
    """
    if not label:
        return "No verdict is available for this document."

    sentences: list[str] = [
        f"The {tier} desk assigned this story to {label} with {confidence:.1%} confidence."
    ]

    if alternative_label and alternative_label != label:
        sentences.append(
            f"Its closest rival was {alternative_label} at {alternative_confidence:.1%}, "
            f"leaving a margin of {margin * 100:.1f} percentage points."
        )
    elif alternative_label:
        sentences.append(
            f"The next-best class was {alternative_label} at {alternative_confidence:.1%}."
        )

    if drivers:
        if len(drivers) == 1:
            sentences.append(
                f"The single strongest piece of evidence was the word {_quote(drivers)}, "
                "which pushed the score toward this label."
            )
        else:
            sentences.append(
                f"The decision leaned on {len(drivers)} words in particular: {_quote(drivers)}. "
                "Each carried materially more weight than the average word in the document."
            )

    if counter_drivers:
        if len(counter_drivers) == 1:
            sentences.append(
                f"Working against the verdict was {_quote(counter_drivers)}, which pulled "
                "the score down but was outweighed overall."
            )
        else:
            sentences.append(
                f"Working against the verdict were {_quote(counter_drivers)}, which pulled "
                "the score down but were outweighed overall."
            )

    if perturbations:
        strongest = max(perturbations, key=lambda row: abs(row.get("delta") or 0))
        direction = "raised" if (strongest.get("delta") or 0) > 0 else "lowered"
        sentences.append(
            f"A counterfactual test removed '{strongest['token']}' and the score "
            f"{direction} to {float(strongest.get('confidence_after') or 0):.1%} "
            f"({(strongest.get('delta') or 0) * 100:+.1f} points), confirming that word "
            "carried real weight rather than being incidental."
        )

    if band == "high":
        sentences.append(
            "The evidence is strong and the margin is wide; this labels the document reliably."
        )
    elif band == "moderate":
        sentences.append(
            "The evidence is reasonably clear, though a human should still spot-check "
            "borderline stories."
        )
    elif band == "low":
        sentences.append(
            "The evidence is weak enough that the runner-up is a credible alternative; "
            "treat this as a routing hint, not a settled fact."
        )
    else:
        sentences.append(
            "Confidence is too low to act on: the desk is close to a coin flip here, "
            "and the label should be reviewed before it is used."
        )

    return " ".join(sentences)


def build_evidence_heatmap(
    explanation: dict[str, Any],
    text: str,
    *,
    limit: int = 24,
) -> list[dict[str, Any]]:
    """Per-token positions and signed weights, for a heat map render.

    The heat map exists so the UI can show *where* in the sentence the evidence
    sits, not just which words scored highest. Positions index the normalised
    word sequence; a token that does not appear there is skipped rather than
    given a fabricated position.
    """
    if not explanation.get("available"):
        return []
    tokens = explanation.get("tokens") or []
    if not tokens:
        return []

    words = normalize_text(_clean_for_length(text)).split()
    positions: dict[str, int] = {}
    for index, word in enumerate(words):
        positions.setdefault(word, index)
        if len(positions) > 5000:  # pathological document guard
            break

    raw = []
    for token in tokens:
        name = str(token.get("token") or "").strip()
        if not name:
            continue
        contribution = token.get("contribution")
        importance = token.get("importance")
        if contribution is not None:
            weight = float(contribution)
        elif importance is not None:
            weight = float(importance)
        else:
            continue
        raw.append((name, weight, contribution is not None))

    if not raw:
        return []

    peak_exact = max((abs(w) for _, w, exact in raw if exact), default=0.0)
    peak_share = max((abs(w) for _, w, exact in raw if not exact), default=0.0)

    entries: list[dict[str, Any]] = []
    for name, weight, exact in raw[:limit]:
        # Normalise exact contributions and saliency shares on their own scales
        # so a single heat map can carry either kind of evidence honestly.
        peak = peak_exact if exact else peak_share
        magnitude = min(1.0, abs(weight) / peak) if peak else 0.0
        # Keep the sign for exact linear evidence; saliency is unsigned.
        signed = weight if exact else magnitude
        direction = "neutral"
        if exact:
            direction = "for" if weight > 0 else "against" if weight < 0 else "neutral"
        entries.append(
            {
                "token": name,
                "weight": round(signed, 4),
                "position": positions.get(name, -1),
                "direction": direction,
            }
        )

    entries.sort(key=lambda item: item["position"] if item["position"] >= 0 else 1 << 30)
    return entries


def analyze_confidence_risk(
    *,
    confidence: float,
    margin: float,
    band: str,
    scores: list[dict[str, Any]],
    tier_agreement: int | None = None,
    tier_total: int | None = None,
) -> dict[str, Any]:
    """Turn confidence into an explicit risk statement with an interval.

    The interval is a heuristic, plainly labelled as such: it scales with the
    distance from certainty and widens when the margin over the runner-up is
    thin. It is a communication aid, not a calibrated statistical interval.
    """
    confidence = max(0.0, min(1.0, float(confidence)))
    margin = max(-1.0, min(1.0, float(margin)))

    # Wider gap from 1.0 and thinner margin both add half-width.
    half = 0.025 + (1.0 - confidence) * 0.18 + max(0.0, 0.20 - margin) * 0.45
    half = max(0.01, min(0.40, half))
    lower = max(0.0, round(confidence - half, 3))
    upper = min(1.0, round(confidence + half, 3))

    factors: list[str] = []
    if margin < 0.10:
        factors.append("The runner-up is within 10 points — the classes are nearly tied.")
    elif margin < 0.20:
        factors.append("The runner-up is within 20 points — the verdict is not dominant.")
    if confidence < 0.55:
        factors.append("Absolute confidence sits below 55%, near the level of guessing.")
    if confidence < 0.75:
        factors.append("The model is not strongly certain about this document.")
    if tier_agreement is not None and tier_total:
        if tier_agreement < tier_total:
            factors.append(
                f"Only {tier_agreement} of {tier_total} desks agreed, so the ensemble is split."
            )
        elif tier_total > 1:
            factors.append(f"All {tier_total} desks agreed, which raises confidence.")
    top = scores[0] if scores else {}
    if top and len(scores) > 2:
        third = scores[2]
        if float(third.get("probability") or 0) > 0.15:
            factors.append(
                f"A third class ({third.get('label')}) also holds "
                f"{float(third.get('probability') or 0):.1%}, so the tail is not empty."
            )
    if not factors:
        factors.append("No specific risk factor stands out in the scores.")

    if band == "high" and margin >= 0.25:
        recommendation = "Safe to automate: route this label without review."
    elif band in {"high", "moderate"}:
        recommendation = "Usable, but sample-review low-margin cases before acting."
    elif band == "low":
        recommendation = "Send to a human reviewer before the label is used."
    else:
        recommendation = "Do not act on this label; escalate to review and consider re-filing."

    return {
        "band": band,
        "lower_bound": lower,
        "upper_bound": upper,
        "risk_factors": factors[:4],
        "recommendation": recommendation,
    }


def build_cross_tier_consensus(
    *,
    primary_tier: str,
    primary_label: str,
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarise how every tier that answered labelled the same document."""
    per_tier: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in predictions:
        tier = str(row.get("tier") or "")
        label = str(row.get("label") or "")
        if not tier or not label or tier in seen:
            continue
        seen.add(tier)
        per_tier.append(
            {
                "tier": tier,
                "label": label,
                "confidence": round(float(row.get("confidence") or 0.0), 4),
                "agrees_with_primary": label == primary_label,
                "is_primary": tier == primary_tier,
            }
        )
    per_tier.sort(key=lambda item: (not item["is_primary"], item["tier"]))

    total = len(per_tier)
    if total == 0:
        return {
            "available": False,
            "agreements": 0,
            "total": 0,
            "per_tier": [],
            "verdict": "No other desk has reported on this document yet.",
        }

    agreements = sum(1 for row in per_tier if row["agrees_with_primary"])
    if total == 1:
        verdict = "Only one desk is loaded, so cross-tier agreement cannot be tested."
    elif agreements == total:
        verdict = f"Unanimous: all {total} desks agree on {primary_label}."
    elif agreements > total / 2:
        verdict = (
            f"Majority: {agreements} of {total} desks agree on {primary_label}; "
            "the dissenting desk suggests the document is ambiguous."
        )
    elif agreements == 1:
        verdict = (
            f"Split: only {agreements} of {total} desks chose {primary_label}; "
            "the ensemble is not confident."
        )
    else:
        verdict = (
            f"Contested: {agreements} of {total} desks chose {primary_label}; "
            "treat this label as provisional."
        )

    return {
        "available": True,
        "agreements": agreements,
        "total": total,
        "per_tier": per_tier,
        "verdict": verdict,
    }


def _similarity(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def find_historical_context(
    text: str,
    feedback_entries: list[dict[str, Any]],
    *,
    limit: int = 3,
    floor: float = 0.12,
) -> dict[str, Any]:
    """Find past human corrections that resemble the current document.

    Similarity is Jaccard overlap over normalised content words, which is cheap,
    order-independent and explainable. It answers "has a person corrected
    something like this before?" rather than pretending to be semantic search.
    """
    current = set(tokenize(_clean_for_length(text)))
    if not current or not feedback_entries:
        return {
            "available": False,
            "matches": [],
            "note": "No similar corrections in the feedback log yet.",
        }

    scored: list[tuple[float, dict[str, Any]]] = []
    for entry in feedback_entries:
        candidate_text = entry.get("text") or ""
        if not candidate_text:
            continue
        shared = _similarity(current, set(tokenize(candidate_text[:MAX_EXPLAIN_CHARS])))
        if shared >= floor:
            scored.append((shared, entry))

    if not scored:
        return {
            "available": False,
            "matches": [],
            "note": "No similar corrections in the feedback log yet.",
        }

    scored.sort(key=lambda item: item[0], reverse=True)
    matches = [
        {
            "corrected_label": str(entry.get("corrected_label") or ""),
            "predicted_label": str(entry.get("predicted_label") or ""),
            "predicted_confidence": round(float(entry.get("predicted_confidence") or 0.0), 4),
            "similarity": round(score, 4),
            "recorded_at": str(entry.get("recorded_at") or ""),
        }
        for score, entry in scored[:limit]
    ]

    fixed = sum(1 for m in matches if m["corrected_label"] != m["predicted_label"])
    if fixed:
        note = (
            f"{fixed} of {len(matches)} similar past cases were corrected by a human, "
            "so this pattern has tripped the model before."
        )
    else:
        note = (
            f"{len(matches)} similar past case(s) were confirmed by a human — "
            "this pattern has held up before."
        )
    return {"available": True, "matches": matches, "note": note}


def _band(confidence: float, margin: float) -> str:
    if confidence >= 0.85 and margin >= 0.25:
        return "high"
    if confidence >= 0.65 and margin >= 0.12:
        return "moderate"
    if confidence >= 0.45:
        return "low"
    return "very low"


def build_reasoning(
    *,
    explanation: dict[str, Any],
    scores: list[dict[str, Any]],
    labels: list[str],
    label_index: int,
    tier: str,
    pipeline: Any = None,
    text: str = "",
    feedback_entries: list[dict[str, Any]] | None = None,
    all_tier_predictions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Turn raw attribution into a short, evidence-grounded explanation.

    The language never claims *why the story is true* — only why the model
    assigned this label. Every number in the sentence comes from the response
    the API is already returning, so the rationale cannot drift away from the
    verdict it explains.
    """
    top = scores[0] if scores else {"label": labels[label_index], "probability": 0.0}
    alternative = scores[1] if len(scores) > 1 else None
    confidence = float(top.get("probability") or 0.0)
    alt_confidence = float(alternative.get("probability") or 0.0) if alternative else 0.0
    margin = confidence - alt_confidence
    band = _band(confidence, margin)

    raw_tokens = explanation.get("tokens", []) if explanation.get("available") else []
    exact = any("contribution" in token for token in raw_tokens)

    def _named(tokens: list[dict[str, Any]]) -> list[str]:
        return [
            str(token["token"])
            for token in tokens
            if str(token.get("token", "")).lower() not in _EXPLANATION_STOPWORDS
        ][:3]

    if exact:
        drivers = _named([token for token in raw_tokens if (token.get("contribution") or 0) > 0])
        against = _named([token for token in raw_tokens if (token.get("contribution") or 0) < 0])
    else:
        drivers = _named(raw_tokens)
        against = []

    perturbations = (
        counterfactual_drop(pipeline, text, label_index, [{"token": word} for word in drivers])
        if tier == "bronze" and drivers
        else []
    )

    lead = (
        f"The {tier} desk filed this as {top['label']} at {confidence:.1%}, "
        f"driven most by {_quote(drivers)}."
    )
    if alternative:
        lead += (
            f" The nearest alternative was {alternative['label']} at {alt_confidence:.1%} "
            f"— a margin of {margin * 100:.1f} points."
        )
    if perturbations:
        strongest = max(perturbations, key=lambda row: abs(row["delta"]))
        direction = "raised" if strongest["delta"] > 0 else "lowered"
        lead += (
            f" Removing '{strongest['token']}' {direction} the score to "
            f"{strongest['confidence_after']:.1%} ({strongest['delta'] * 100:+.1f} points), "
            "so that word genuinely carried the verdict."
        )

    if band in {"low", "very low"}:
        lead += " The margin is thin: treat this as a routing hint, not a firm verdict."
    if not explanation.get("available"):
        lead = (
            f"The {tier} desk filed this as {top['label']} at {confidence:.1%}, but the "
            "attribution method was unavailable, so no word-level reasoning can be shown."
        )

    caveat = (
        "This explains the model's arithmetic, not the truth of the story. Exact "
        "linear contributions are the model's own coefficients × tf-idf; saliency "
        "is directional gradient evidence, not proof of causation."
    )

    # ---- enhanced v3 features -------------------------------------------
    full_rationale = build_full_rationale(
        tier=tier,
        label=str(top.get("label") or ""),
        confidence=confidence,
        drivers=drivers,
        counter_drivers=against,
        alternative_label=alternative["label"] if alternative else None,
        alternative_confidence=alt_confidence,
        margin=margin,
        band=band,
        perturbations=perturbations,
    )

    heatmap = build_evidence_heatmap(explanation, text)

    consensus = None
    if all_tier_predictions:
        consensus = build_cross_tier_consensus(
            primary_tier=tier,
            primary_label=str(top.get("label") or ""),
            predictions=all_tier_predictions,
        )
    tier_agreement = consensus.get("agreements") if consensus else None
    tier_total = consensus.get("total") if consensus else None

    confidence_risk = analyze_confidence_risk(
        confidence=confidence,
        margin=margin,
        band=band,
        scores=scores,
        tier_agreement=tier_agreement,
        tier_total=tier_total,
    )

    historical = None
    if feedback_entries is not None:
        historical = find_historical_context(text, feedback_entries)

    return {
        "summary": lead,
        "drivers": drivers,
        "counter_drivers": against,
        "alternative_label": alternative["label"] if alternative else None,
        "alternative_confidence": round(alt_confidence, 4),
        "margin": round(margin, 4),
        "confidence_band": band,
        "low_confidence_warning": band in {"low", "very low"},
        "perturbations": perturbations,
        "evidence_type": "exact contributions + counterfactual re-scores"
        if exact
        else "gradient saliency",
        "caveat": caveat,
        "full_rationale": full_rationale,
        "evidence_heatmap": heatmap,
        "confidence_risk": confidence_risk,
        "cross_tier_consensus": consensus,
        "historical_context": historical,
    }
