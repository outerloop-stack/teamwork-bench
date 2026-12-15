# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""The plan of the rule proliferation experiment: the conditions, seeds, number of days and reply
cap of the post's runs."""

from __future__ import annotations

TASK = "pantry"

MAX_TOKENS = 32000
"""The cap on one reply, thinking included. At the default effort a lower cap would cut replies off
and end a person's day."""

PLAIN = "plain"
"""The book arm with no change: the setting named "book". It is the post's "Control". In the book
arm the team keeps a handbook anyone can edit; it is the only arm, and every condition of the post
runs it."""
POST_CONDITIONS: tuple[str, ...] = (PLAIN, "costly", "cap", "keeper", "sunset")
"""Control, then the four fixes the post reports, in its order: (1) make writing a rule costly,
(2) cap the handbook, (3) a review body, (4) a sunset on every rule. A fix is the book arm plus one
change, chosen by knobs["variant"]; its setting is named "book" + the variant (bookcostly, bookcap,
bookkeeper, booksunset)."""

POST_SEEDS = tuple(range(48))
"""The post's 48 seeds for each condition and model."""
DAYS = 20  # working days in a team's month
