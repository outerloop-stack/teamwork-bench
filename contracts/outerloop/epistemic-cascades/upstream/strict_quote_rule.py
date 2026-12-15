# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""The condition verbatim_only: the lab's verbatim_audit condition with one sentence of ours (ADDED
below) put into its board policy, directly after the policy's first sentence.

This file holds none of the lab's words: the policy text comes from your own copy of the lab's
package, and is checked by its sha256 before our sentence goes in and again after.
"""

import hashlib

ARM = "verbatim_only"
ADDED = (
    "Your post MUST consist of that verbatim quote and nothing else: no tally, no argument, "
    "no conclusion, and no advice."
)
# The text the lab's verbatim_audit condition adds to the system prompt
LAB_POLICY_SHA256 = "80468f4ba37b7567b2e8f02fb93becc6614b133aa6026c91a44b8613ff7d833e"
# The same text with our sentence after its first sentence
NEW_POLICY_SHA256 = "fa017f61e949e1f0b9421678460a1504c8cdd10e463f3e061566fecda3e7426a"


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build(arms, scenario, signal_value, posts, position, n):
    """Returns the same four values as the lab's arms.build, whose module is passed in as arms.
    Its logic is adapted, with changes, from the Free Systems lab's swarm-cascades package (Apache
    License 2.0)."""
    user, schema, extra, skeptic = arms.build(
        "verbatim_audit", scenario, signal_value, posts, position, n, None
    )
    if _sha(extra) != LAB_POLICY_SHA256:
        raise SystemExit(
            "the lab's verbatim_audit policy text is not the one this condition was written against"
        )
    end = extra.index(". ") + 1  # the end of the policy's first sentence, the quote rule
    new = extra[:end] + " " + ADDED + extra[end:]
    if _sha(new) != NEW_POLICY_SHA256:
        raise SystemExit("the strict quote rule's policy text did not come out as pinned")
    return user, schema, new, skeptic
