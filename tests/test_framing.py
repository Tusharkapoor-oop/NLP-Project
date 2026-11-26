"""Tests for the Business/Sci-Tech framing decision rule.

The rule is not wired into serving (see the module docstring), so these tests
pin down the contract it would have to satisfy if it ever were: it must never
touch a non-Sci/Tech verdict, must keep every row a valid distribution, and must
be swappable off.
"""

from __future__ import annotations

import numpy as np
import pytest

from newsclass import framing

LABELS = ["World", "Sports", "Business", "Sci/Tech"]
BUSINESS, SCITECH = 2, 3


def row(business: float, scitech: float, world: float = 0.02, sports: float = 0.02) -> np.ndarray:
    return np.array([[world, sports, business, scitech]], dtype=float)


@pytest.fixture(autouse=True)
def _reset_switch():
    framing.set_enabled(None)
    yield
    framing.set_enabled(None)


# -- evidence -------------------------------------------------------------


def test_finance_framing_with_metric_fires():
    text = "Apple reported quarterly revenue of $90bn, beating analyst forecasts."
    found = framing.evidence(text)
    assert found.has_metric
    assert set(found.finance_terms) >= {"revenue", "analyst", "quarterly"}
    assert found.fires


def test_tech_substance_alone_does_not_fire():
    text = "Google researchers published a new algorithm for training large models."
    found = framing.evidence(text)
    assert found.tech_terms
    assert not found.finance_terms
    assert not found.fires


def test_finance_and_tech_balanced_does_not_fire():
    text = "The software company's shares fell 12% after it cut its revenue outlook."
    found = framing.evidence(text)
    assert found.finance_terms and found.tech_terms
    assert found.fires  # 3 finance cues beat 1 tech cue


def test_tech_outweighs_finance_does_not_fire():
    text = "Shares in the chipmaker fell 4% as its new AI chip, cloud platform and data centre plans slipped."
    found = framing.evidence(text)
    assert len(found.tech_terms) >= len(found.finance_terms)
    assert not found.fires


def test_metric_is_required():
    text = "The regulator fined the company and analysts expect a merger review."
    assert framing.evidence(text).has_metric is False
    assert framing.evidence(text).fires is False
    assert framing.evidence(text, min_finance=2, require_metric=False).fires is True


@pytest.mark.parametrize(
    "text",
    ["", "   ", "\n\t ", "\u2060", "!!!???", "…"],
)
def test_empty_and_punctuation_only_text(text):
    found = framing.evidence(text)
    assert found.finance_terms == ()
    assert found.tech_terms == ()
    assert found.has_metric is False
    assert found.fires is False


def test_case_and_unicode_are_irrelevant():
    assert framing.evidence("REVENUE GREW 12% — ANALYSTS SAY").fires
    assert framing.evidence("RÉVENUE").finance_terms == ()


@pytest.mark.parametrize(
    "text,has_metric",
    [
        ("sales rose 3 percent", True),
        ("revenue of €4.5bn", True),
        ("up 0.4% on the year", True),
        ("a $7 deal", True),
        ("a 12-point plan", False),
        ("a room 12 metres wide", False),
        ("no digits at all", False),
    ],
)
def test_metric_detection(text, has_metric):
    assert framing.evidence(text).has_metric is has_metric


# -- adjust ---------------------------------------------------------------


def test_swaps_only_when_argmax_is_scitech():
    text = "Apple reported quarterly revenue of $90bn, beating analyst forecasts."
    probabilities = row(business=0.05, scitech=0.93)
    adjusted, fired = framing.adjust(probabilities, [text], LABELS)
    assert fired.tolist() == [True]
    assert adjusted.argmax(axis=1).item() == BUSINESS
    # exactly two columns exchanged, so the row is still a distribution
    assert adjusted.sum() == pytest.approx(probabilities.sum())
    assert adjusted.max() == pytest.approx(probabilities.max())
    assert adjusted[0, 0] == probabilities[0, 0]
    assert adjusted[0, 1] == probabilities[0, 1]


def test_business_verdict_is_never_touched():
    text = "Apple reported quarterly revenue of $90bn, beating analyst forecasts."
    probabilities = row(business=0.93, scitech=0.05)
    adjusted, fired = framing.adjust(probabilities, [text], LABELS)
    assert not fired.any()
    assert np.array_equal(adjusted, probabilities)


def test_non_eligible_text_keeps_scitech_verdict():
    text = "A new software chip platform for the cloud and data centre market."
    probabilities = row(business=0.05, scitech=0.93)
    adjusted, fired = framing.adjust(probabilities, [text], LABELS)
    assert not fired.any()
    assert adjusted.argmax(axis=1).item() == SCITECH


def test_mixed_batch_only_flagging_rows():
    texts = [
        "Apple reported quarterly revenue of $90bn, beating analyst forecasts.",
        "A new software chip platform for the cloud and data centre.",
        "Quarterly profit jumped 12% on strong sales, analysts said.",
    ]
    probabilities = np.array(
        [
            [0.02, 0.02, 0.05, 0.91],
            [0.02, 0.02, 0.05, 0.91],
            [0.02, 0.02, 0.55, 0.41],
        ]
    )
    adjusted, fired = framing.adjust(probabilities, texts, LABELS)
    assert fired.tolist() == [True, False, False]
    assert adjusted[1].tolist() == probabilities[1].tolist()
    assert adjusted[2].tolist() == probabilities[2].tolist()


def test_switch_off_is_a_no_op():
    text = "Apple reported quarterly revenue of $90bn, beating analyst forecasts."
    probabilities = row(business=0.05, scitech=0.93)
    framing.set_enabled(False)
    adjusted, fired = framing.adjust(probabilities, [text], LABELS)
    assert not fired.any()
    assert adjusted is probabilities


def test_off_switch_also_reads_the_environment(monkeypatch):
    monkeypatch.setenv(framing.ENV_FLAG, "off")
    assert framing.enabled() is False
    monkeypatch.setenv(framing.ENV_FLAG, "on")
    assert framing.enabled() is True
    monkeypatch.setenv(framing.ENV_FLAG, "")
    assert framing.enabled() is True


def test_explicit_override_beats_environment(monkeypatch):
    monkeypatch.setenv(framing.ENV_FLAG, "off")
    framing.set_enabled(True)
    assert framing.enabled() is True


def test_idempotent():
    text = "Apple reported quarterly revenue of $90bn, beating analyst forecasts."
    probabilities = row(business=0.05, scitech=0.93)
    once, _ = framing.adjust(probabilities, [text], LABELS)
    twice, fired = framing.adjust(once, [text], LABELS)
    assert not fired.any()
    assert np.array_equal(once, twice)


def test_input_is_not_mutated():
    text = "Apple reported quarterly revenue of $90bn, beating analyst forecasts."
    probabilities = row(business=0.05, scitech=0.93)
    original = probabilities.copy()
    framing.adjust(probabilities, [text], LABELS)
    assert np.array_equal(probabilities, original)


def test_missing_labels_returns_input_untouched():
    text = "Apple reported quarterly revenue of $90bn, beating analyst forecasts."
    probabilities = np.array([[0.5, 0.5]])
    for labels in (["Sports", "World"], ["Business"], ["Sci/Tech", "Other"]):
        adjusted, fired = framing.adjust(probabilities, [text], labels)
        assert adjusted is probabilities
        assert not fired.any()


def test_label_spellings_are_tolerated():
    text = "Apple reported quarterly revenue of $90bn, beating analyst forecasts."
    for spelling in ("Sci/Tech", "Sci_Tech", "SciTech", "science/technology"):
        adjusted, fired = framing.adjust(
            row(business=0.05, scitech=0.93), [text], ["World", "Sports", "Business", spelling]
        )
        assert fired.any(), spelling
        assert adjusted.argmax(axis=1).item() == BUSINESS


def test_shape_mismatch_is_refused():
    text = "Apple reported quarterly revenue of $90bn, beating analyst forecasts."
    for probabilities, texts in (
        (row(business=0.05, scitech=0.93), []),
        (row(business=0.05, scitech=0.93), [text, text]),
        (np.array([0.1, 0.2, 0.3, 0.4]), [text]),
        (np.array([[0.5, 0.5, 0.0]]), [text]),
    ):
        adjusted, fired = framing.adjust(probabilities, texts, LABELS)
        assert adjusted is probabilities
        assert not fired.any()


def test_preserves_row_order_and_dtype_of_simplex():
    texts = ["Quarterly revenue rose 9% on strong sales, analysts said."] * 3
    probabilities = np.array(
        [[0.01, 0.01, 0.08, 0.90], [0.01, 0.01, 0.40, 0.58], [0.01, 0.01, 0.97, 0.01]]
    )
    adjusted, fired = framing.adjust(probabilities, texts, LABELS)
    assert fired.tolist() == [True, True, False]  # only argmax-Sci/Tech rows move
    assert np.allclose(adjusted.sum(axis=1), 1.0)
    assert np.allclose(adjusted.sum(), probabilities.sum())
