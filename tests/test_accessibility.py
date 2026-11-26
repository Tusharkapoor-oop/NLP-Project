"""Static WCAG 2.2 guards for the shipped UI.

Browser-level checks live in ``scripts/ui_smoke.py``. These tests are fast,
deterministic and run without Playwright: they protect the parts that are easy
to regress during a visual edit — contrast, target sizes, landmarks, and the
motion/contrast preference fallbacks.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[1] / "src" / "newsclass" / "static"
CSS = (STATIC / "assets" / "styles.css").read_text(encoding="utf-8")
LAB_CSS = (STATIC / "assets" / "lab.css").read_text(encoding="utf-8")
HTML = (STATIC / "index.html").read_text(encoding="utf-8")
LAB_HTML = (STATIC / "lab.html").read_text(encoding="utf-8")
JS = (STATIC / "assets" / "app.js").read_text(encoding="utf-8")


def _token(name: str) -> str:
    match = re.search(rf"--{re.escape(name)}:\s*(#[0-9a-fA-F]{{6}})", CSS)
    assert match, f"missing --{name} token"
    return match.group(1)


def _luminance(hex_color: str) -> float:
    channels = [int(hex_color[index : index + 2], 16) / 255 for index in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast(foreground: str, background: str) -> float:
    lighter, darker = sorted((_luminance(foreground), _luminance(background)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


class TestContrast:
    @pytest.mark.parametrize("token", ["paper", "paper-2", "dim", "dimmer", "gold", "live"])
    def test_text_tokens_clear_aa_on_cards(self, token: str):
        # --ink-3 is the lightest card surface used in the design system.
        assert _contrast(_token(token), _token("ink-3")) >= 4.5, (
            f"--{token} fails WCAG AA (4.5:1) on a card surface"
        )

    def test_high_contrast_preference_restores_the_system_pointer(self):
        assert "@media (prefers-contrast: more)" in CSS
        assert "html.has-cursor .cursor-ring" in CSS
        assert "cursor: auto" in CSS


class TestTargetSize:
    def test_link_buttons_have_a_24px_target(self):
        block = re.search(r"\.link-btn\s*\{([^}]*)\}", CSS)
        assert block and "min-height: 24px" in block.group(1)

    def test_lab_api_links_have_a_24px_target(self):
        block = re.search(r"\.lab-api a\s*\{([^}]*)\}", LAB_CSS)
        assert block and "min-height: 24px" in block.group(1)

    def test_token_pills_are_keyboard_operable(self):
        assert 'role="button"' in JS
        assert 'tabindex="0"' in JS
        assert 'event.key === "Enter"' in JS


class TestSemantics:
    def test_pages_declare_language_and_skip_links(self):
        for document in (HTML, LAB_HTML):
            assert '<html lang="en">' in document
            assert 'class="skip-link"' in document

    def test_form_controls_have_programmatic_labels(self):
        assert 'label class="sr-only" for="copy"' in HTML
        assert 'label class="sr-only" for="feedback-label"' in HTML
        assert 'label class="sr-only" for="lab-copy"' in LAB_HTML
        assert '<legend class="sr-only">Model tier</legend>' in HTML

    def test_dynamic_regions_are_announced(self):
        assert 'id="verdict-card" aria-live="polite"' in HTML
        assert 'id="toast" role="status" aria-live="polite"' in HTML
        assert 'id="lab-inline-error" role="alert"' in LAB_HTML
        assert 'aria-busy="true"' in LAB_HTML

    def test_decorative_layers_are_hidden_from_screen_readers(self):
        for element in ("preloader", "scene-wrap", "cursor-dot", "cursor-ring", "ticker"):
            assert (
                f'id="{element}" aria-hidden="true"' in HTML
                or f'class="{element}" aria-hidden="true"' in HTML
            )

    def test_no_inline_event_handlers(self):
        assert "onclick=" not in HTML.lower()
        assert "onclick=" not in LAB_HTML.lower()

    def test_reduced_motion_is_honoured(self):
        assert "@media (prefers-reduced-motion: reduce)" in CSS
        assert "animation-duration: 0.001ms" in CSS
