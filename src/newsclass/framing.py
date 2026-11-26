"""Business vs Sci/Tech framing override.

Why this exists
---------------
AG News was labelled in 2004-05, when a story about a chipmaker's quarterly
results was filed under Sci/Tech. Two decades later the same sentence shape --
a company, a money figure, a percentage move -- is ordinary business-desk copy,
and the business press now covers technology giants constantly.

The models faithfully learned the old convention and over-weight a single
technology token against a pile of financial vocabulary. Measured on live
out-of-distribution text (see ``docs/MODEL_CARD.md``), the gold tier labelled
17 of 27 business-desk articles ``Sci/Tech`` and *zero* tech-desk articles
``Business``. On plain business sentences with no technology word the same
models are correct 10/10, so this is a boundary problem, not a global prior.

What this does
--------------
A narrow, auditable decision rule. Only rows the model already calls
``Sci/Tech`` are eligible, and a row is only re-filed as ``Business`` when it
carries a *financial metric* plus at least ``MIN_FINANCE_CUES`` distinct
finance-framing terms, and strictly more finance terms than technology-substance
terms. When it fires, the Business and Sci/Tech probabilities are exchanged, so
the vector stays a valid distribution, the reported confidence stays a real
model confidence, and the runner-up label is unchanged.

This is a decision rule, not a model and not a re-fit. It is ablation-switchable
(``NEWSCLASS_FRAMING_OVERRIDE=off``) so every number it moves can be measured
with and without it.

Status: implemented, measured, and **not wired into the serving path**.
--------------------------------------------------------------------
``scripts/framing_rule.py`` measures it on the in-domain test slice and on the
62 human-adjudicated 2026 documents. It re-files **0** of those 62, because the
real business-desk copy in that set is headline plus standfirst: almost none of
it carries a currency amount or a percentage, so the metric gate never opens.
In-domain it flips 2-3 rows per 1000 and every one of those flips is a
regression. Positive here would be net-negative there.

The mechanism is real (the models do follow the 2004 label convention) but a
cue-count post-rule is the wrong instrument for it on short text. What would
actually move the number is relabelling the ambiguous training rows --
see ``docs/MODEL_CARD.md`` -- not a decision rule at inference time. The module
is kept, tested and switchable so that claim stays checkable instead of
becoming folklore.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np

ENV_FLAG = "NEWSCLASS_FRAMING_OVERRIDE"

# Distinct finance-framing terms. A row needs several of these *and* a numeric
# financial metric before the rule will consider re-filing it.
FINANCE_TERMS: frozenset[str] = frozenset(
    """
    acquisition acquisitions analyst analysts antitrust bank banks bond bonds bought
    budget buyout buy buys consumer consumers currency currencies deal deals debt
    deficit dividend dividends dollar earnings economic economy equity euro fine fined
    forecast fund funds gdp guidance income inflation interest investor investors ipo
    job jobs layoffs lender loan loans loss losses margin margins market markets merger
    mergers outlook penalty profit profits quarterly quarter recession regulator
    regulators retail retailer revenue revenues sales shares shareholders stock stocks
    subsidy surplus tariff tariffs tax taxes takeover unemployment valuation wages yen
    """.split()
)

# Technology *substance*: products, platforms, research, infrastructure. Company
# names are deliberately absent -- a named technology company is exactly the cue
# that drags a business story into Sci/Tech, so it must not count as evidence
# that the story is about technology.
TECH_TERMS: frozenset[str] = frozenset(
    """
    ai algorithm algorithms android app apps application battery beta broadband browser
    camera chip chips cloud code coding computer computers console cpu data database
    developer device devices digital display download downloads electronics encryption
    gadget gadgets games gpu gps hack hacked hacker hardware internet ios iphone laptop
    linux malware memory network networks online operating os pixel platform
    playstation processor programming privacy quantum robot robotics samsung satellite
    screen security semiconductor sensor server servers silicon smartphone software sony
    storage streaming system tablet update upgrade usb version virus web website
    windows wireless xbox
    """.split()
)

# A numeric financial metric: a currency amount, a percentage, or a magnitude.
_METRIC = re.compile(
    r"(?:[$€£¥]\s?\d)"
    r"|(?:\d+(?:[.,]\d+)?\s?(?:%|percent|per cent|bn|billion|m\b|million|trillion|bps))",
    re.IGNORECASE,
)
_WORD = re.compile(r"[a-z]+")

MIN_FINANCE_CUES = 2

_override: bool | None = None


def set_enabled(value: bool | None) -> None:
    """Force the rule on/off regardless of the environment. ``None`` clears it."""
    global _override
    _override = value


def enabled() -> bool:
    """Whether the override is active for this process.

    Read per call (not at import) so a long-lived server and a measurement
    script can toggle it without re-importing the package.
    """
    if _override is not None:
        return _override
    raw = os.environ.get(ENV_FLAG, "on").strip().lower()
    return raw not in {"0", "off", "false", "no"}


def _index_of(labels: list[str], *names: str) -> int | None:
    wanted = {n.lower().replace("_", "/").replace("-", "/").replace(" ", "") for n in names}
    for position, label in enumerate(labels):
        key = label.lower().replace("_", "/").replace("-", "/").replace(" ", "")
        if key in wanted:
            return position
    return None


@dataclass(frozen=True)
class FramingEvidence:
    """What the rule saw in one document. Kept separate so it can be logged."""

    finance_terms: tuple[str, ...]
    tech_terms: tuple[str, ...]
    has_metric: bool
    min_finance: int = MIN_FINANCE_CUES
    require_metric: bool = True

    @property
    def fires(self) -> bool:
        if self.require_metric and not self.has_metric:
            return False
        return len(self.finance_terms) >= self.min_finance and len(self.finance_terms) > len(
            self.tech_terms
        )


def evidence(
    text: str,
    *,
    min_finance: int = MIN_FINANCE_CUES,
    require_metric: bool = True,
) -> FramingEvidence:
    """Extract the framing cues from one document. Pure and order-independent."""
    lowered = (text or "").lower()
    words = set(_WORD.findall(lowered))
    return FramingEvidence(
        finance_terms=tuple(sorted(words & FINANCE_TERMS)),
        tech_terms=tuple(sorted(words & TECH_TERMS)),
        has_metric=bool(_METRIC.search(lowered)),
        min_finance=min_finance,
        require_metric=require_metric,
    )


def should_refile(
    text: str,
    predicted_index: int,
    scitech_index: int,
    *,
    min_finance: int = MIN_FINANCE_CUES,
    require_metric: bool = True,
) -> bool:
    """Whether a Sci/Tech verdict should be re-filed as Business."""
    if predicted_index != scitech_index:
        return False
    return evidence(text, min_finance=min_finance, require_metric=require_metric).fires


def adjust(
    probabilities: np.ndarray,
    texts: list[str],
    labels: list[str],
    *,
    min_finance: int = MIN_FINANCE_CUES,
    require_metric: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (adjusted probabilities, mask of rows the rule re-filed).

    Returns the input array untouched when the override is disabled, when the
    label set has no Business/Sci-Tech pair, or when no row qualifies. Rows that
    fire have exactly two columns exchanged, so the row remains a distribution
    and the maximum confidence is preserved.
    """
    business = _index_of(labels, "Business")
    scitech = _index_of(labels, "Sci/Tech", "Sci_Tech", "SciTech", "Science/Technology")
    if not enabled() or business is None or scitech is None:
        return probabilities, np.zeros(len(texts), dtype=bool)

    array = np.asarray(probabilities, dtype=float)
    # Refuse to guess if the caller passed a shape we cannot line up with texts.
    if array.ndim != 2 or array.shape[0] != len(texts) or array.shape[1] <= max(business, scitech):
        return probabilities, np.zeros(len(texts), dtype=bool)

    array = array.copy()
    fired = np.zeros(len(texts), dtype=bool)
    predicted = array.argmax(axis=1)
    for row, text in enumerate(texts):
        if should_refile(
            text,
            int(predicted[row]),
            scitech,
            min_finance=min_finance,
            require_metric=require_metric,
        ):
            array[row, business], array[row, scitech] = (
                array[row, scitech],
                array[row, business],
            )
            fired[row] = True
    if not fired.any():
        return probabilities, fired
    return array, fired
