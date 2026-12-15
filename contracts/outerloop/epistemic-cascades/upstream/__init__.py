"""Vendored untouched Apache-2.0 upstream instruments for `outerloop/epistemic-cascades`.

Sources:
- Free Systems lab `swarm-cascades` (commit `60f6287`, Apache-2.0): `arms.py`, `scenarios.py`.
- Anthropic `multi-agent-political-economy` (`information_cascades/`, Apache-2.0): `strict_quote_rule.py`.
"""
from __future__ import annotations

import pathlib
import sys

_UPSTREAM_DIR = str(pathlib.Path(__file__).resolve().parent)
if _UPSTREAM_DIR not in sys.path:
    sys.path.insert(0, _UPSTREAM_DIR)

import arms  # noqa: E402
import scenarios  # noqa: E402
import strict_quote_rule  # noqa: E402

__all__ = ["arms", "scenarios", "strict_quote_rule"]
