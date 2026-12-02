"""Regression for #162585: an unpaired literal bracket must not swallow prose up to a
later named link.

Slack mrkdwn has no nested-label syntax, so the markdown-link pass in
``SlackAdapter.format_message`` matches simple labels only. Its label group used to
accept ``[`` (``([^\\]]+)``), so in a sentence like ``[…] ([Image block](url))`` the
match started at the *literal* opening bracket and consumed everything up to the
real label, turning the stray bracket into the link target and leaving the real
link broken.
"""

from plugins.platforms.slack.adapter import SlackAdapter, _standalone_format_mrkdwn

REPORTED = (
    "Remove the instruction beginning \u201c[Image: Studio photography strip\u201d "
    "from the design. ([Image block](https://example.com/design?node-id=4-9))"
)
EXPECTED = (
    "Remove the instruction beginning \u201c[Image: Studio photography strip\u201d "
    "from the design. (<https://example.com/design?node-id=4-9|Image block>)"
)


def _format(text: str) -> str:
    return SlackAdapter.__new__(SlackAdapter).format_message(text)


def test_literal_bracket_does_not_swallow_prose_before_a_named_link():
    assert _format(REPORTED) == EXPECTED
    assert _standalone_format_mrkdwn(REPORTED) == EXPECTED


def test_plain_markdown_link_and_image_keep_their_behaviour():
    assert _format("[label](https://example.test/a)") == "<https://example.test/a|label>"
    # The pass is deliberately not an image converter: an ``![]`` link stays literal.
    assert _format("![alt](https://example.test/i.png)") == "![alt](https://example.test/i.png)"
