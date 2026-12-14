"""Dictated JSON with a ``text`` key survives the cloud STT unwrap (#169471).

``_unwrap_json_transcript_layers`` exists to peel double-encoded provider
responses (observed on Bifrost): the outer response's ``text`` holds a
stringified ``{text, usage, ...}`` object, so one unwrap would leave raw JSON
in the user's message. Before the fix any JSON object with a string ``text``
key was treated as such an envelope, so a user dictating
``{"text": "draft", "status": "approved"}`` got the transcript ``draft`` and
every other key silently disappeared.

The unwrap now only fires for objects whose keys are all known transcription
response fields; anything else is the user's literal dictation. These tests are
pure: no network, no API key, no provider.
"""

import json

import pytest

from speech.transcription.cloud import _unwrap_json_transcript_layers


def test_dictated_json_with_unknown_key_is_preserved():
    """(a) A ``text`` key plus an unknown key is dictation, not an envelope."""
    dictated = '{"text":"draft","status":"approved"}'
    assert _unwrap_json_transcript_layers(dictated) == dictated


def test_dictated_json_keeps_every_other_key():
    """(g) The literal payload comes back whole, not just its ``text`` field."""
    dictated = '{"text":"draft","status":"approved","items":[1,2]}'
    result = _unwrap_json_transcript_layers(dictated)
    assert result == dictated
    assert json.loads(result) == {
        "text": "draft",
        "status": "approved",
        "items": [1, 2],
    }


def test_known_transcription_envelope_unwraps():
    """(b) ``text`` plus known response fields is a legitimate envelope."""
    envelope = '{"text":"ata da reunião","usage":{"seconds":12}}'
    assert _unwrap_json_transcript_layers(envelope) == "ata da reunião"


def test_double_encoded_gateway_response_unwraps_to_text():
    """(c) The Bifrost case: outer ``text`` holds a stringified envelope."""
    inner = json.dumps({"text": "oi", "usage": {"prompt_tokens": 1}})
    outer = json.dumps({"text": inner})
    assert _unwrap_json_transcript_layers(outer) == "oi"


def test_three_nested_envelopes_unwrap_to_the_innermost_text():
    """(d) Nesting keeps unwrapping layer by layer."""
    payload = "deep transcript"
    for _ in range(3):
        payload = json.dumps({"text": payload})
    assert _unwrap_json_transcript_layers(payload) == "deep transcript"


def test_ninth_layer_is_left_by_the_eight_iteration_bound():
    """The loop is bounded: a ninth layer survives as literal text."""
    payload = "deep"
    for _ in range(9):
        payload = json.dumps({"text": payload})
    assert _unwrap_json_transcript_layers(payload) == '{"text": "deep"}'


def test_dictated_json_inside_a_real_envelope_is_not_unwrapped_twice():
    """The outer envelope unwraps once; the inner dictation stays literal."""
    dictated = '{"text":"draft","status":"approved"}'
    outer = json.dumps({"text": dictated})
    assert _unwrap_json_transcript_layers(outer) == dictated


@pytest.mark.parametrize("value", ["", "   ", '{"text":""}'])
def test_empty_transcript_terminates_without_looping(value):
    """(e) Empty input and empty ``text`` fields exit after at most one pass."""
    assert _unwrap_json_transcript_layers(value).strip() == ""


@pytest.mark.parametrize(
    "value",
    ["olá mundo", "{not json", "[1, 2]", '"text"', '{"text": 42, "usage": {}}'],
)
def test_non_envelope_text_passes_through_untouched(value):
    """(f) Plain speech, broken JSON, arrays and non-string ``text`` are untouched."""
    assert _unwrap_json_transcript_layers(value) == value
