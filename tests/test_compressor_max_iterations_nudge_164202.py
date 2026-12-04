"""Regression tests for #164202: the max-iterations runtime nudge is not a user turn.

When a turn hits the tool-call ceiling Hermes appends ``MAX_ITERATIONS_SUMMARY_REQUEST`` as a
``role="user"`` row. Two predicates answered "is this a human turn?" from two separate copies
of the synthetic-row list, and they disagreed: the verbatim user block quoted the nudge under
"These are the user's actual words", while the anchor scan already ignored it. Both now share
one registry; these tests pin the agreement so the next divergence fails loudly.
"""

from __future__ import annotations

import pytest

from agent.context_compressor import (
    MAX_ITERATIONS_SUMMARY_REQUEST,
    ContextCompressor,
    _build_verbatim_user_section,
    _synthetic_user_row,
)
from gateway.message_timestamps import render_user_content_with_timestamp
from session_rules.turns import _SYNTHETIC_USER_ROW_EXACT_TEXTS

REAL_ONE = "Please refactor the auth module and add tests."
REAL_TWO = "Now run the full suite and report the failures."


def _nudge_row() -> dict:
    return {"role": "user", "content": MAX_ITERATIONS_SUMMARY_REQUEST}


def test_verbatim_user_section_skips_max_iterations_nudge():
    turns = [
        {"role": "user", "content": REAL_ONE},
        {"role": "assistant", "content": "Working on it."},
        _nudge_row(),
        {"role": "assistant", "content": "Done."},
        {"role": "user", "content": REAL_TWO},
    ]

    section = _build_verbatim_user_section(turns)

    assert MAX_ITERATIONS_SUMMARY_REQUEST not in section
    assert REAL_ONE in section
    assert REAL_TWO in section
    # Newest first: the later real turn is quoted before the earlier one.
    assert section.index(REAL_TWO) < section.index(REAL_ONE)


def test_max_iterations_nudge_is_not_the_deterministic_anchor():
    human = {"role": "user", "content": REAL_ONE}
    messages = [
        human,
        {"role": "assistant", "content": "Working on it."},
        _nudge_row(),
    ]

    assert ContextCompressor._is_real_user_turn(_nudge_row()) is False
    compressor = ContextCompressor.__new__(ContextCompressor)  # the index scans need no engine state
    idx = compressor._find_last_user_message_idx(messages, head_end=0)
    assert idx == 0
    assert messages[idx] == human
    assert compressor._real_user_indices_desc(messages, head_end=0) == [0]


@pytest.mark.parametrize("text", sorted(_SYNTHETIC_USER_ROW_EXACT_TEXTS))
def test_both_synthetic_predicates_agree_on_every_exact_text(text):
    """The judge of the duplication: adding a string to only one list turns this red."""
    assert _synthetic_user_row(text) is True
    assert ContextCompressor._is_synthetic_compression_user_turn({"role": "user", "content": text}) is True


def test_exact_text_registry_contains_the_max_iterations_nudge():
    assert MAX_ITERATIONS_SUMMARY_REQUEST in _SYNTHETIC_USER_ROW_EXACT_TEXTS
    assert len(_SYNTHETIC_USER_ROW_EXACT_TEXTS) > 1


def test_a_real_user_turn_is_not_synthetic():
    human = {"role": "user", "content": REAL_ONE}
    assert _synthetic_user_row(REAL_ONE) is False
    assert ContextCompressor._is_synthetic_compression_user_turn(human) is False
    assert ContextCompressor._is_real_user_turn(human) is True


def test_timestamp_stamped_nudge_is_still_synthetic():
    """With ``gateway.message_timestamps.enabled`` the replay stamp precedes the nudge text."""
    stamped = render_user_content_with_timestamp(MAX_ITERATIONS_SUMMARY_REQUEST, 1_777_000_000)
    assert stamped != MAX_ITERATIONS_SUMMARY_REQUEST
    assert stamped.endswith(MAX_ITERATIONS_SUMMARY_REQUEST)

    row = {"role": "user", "content": stamped}
    assert _synthetic_user_row(stamped) is True
    assert ContextCompressor._is_synthetic_compression_user_turn(row) is True
    assert ContextCompressor._is_real_user_turn(row) is False
    assert MAX_ITERATIONS_SUMMARY_REQUEST not in _build_verbatim_user_section(
        [{"role": "user", "content": REAL_ONE}, row]
    )
