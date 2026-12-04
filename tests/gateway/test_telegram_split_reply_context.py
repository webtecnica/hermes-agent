"""Reply context for ONE part of a split Telegram message (#164268).

A response past ``MAX_MESSAGE_LENGTH`` goes out as ``(1/2)``-marked parts. Telegram echoes back
only the part the user replied to, so before this fix a reply to part 2 lost the rest of the
logical message — a report id or half a list lived only in part 1 and the agent never saw it,
which made approvals depend on which part was answered.

The send path indexes every part against the un-split body; ``_reply_context`` resolves the body
from that index. Telegram's native partial quote (#22619) still wins over the index.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.telegram.adapter import TelegramAdapter

CHAT_ID = "4242"
REPORT_ID = "RPT-7761"


@pytest.fixture(autouse=True)
def _isolated_store(tmp_path, monkeypatch):
    """Keep the sent-message index in the test's tmp dir, never in the profile's state dir."""
    from gateway import rich_sent_store

    monkeypatch.setattr(rich_sent_store, "_store_path", lambda: str(tmp_path / "rich_sent_index.json"))
    return rich_sent_store


def _adapter(send_message: AsyncMock) -> TelegramAdapter:
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="***", extra={}))
    adapter._rich_send_disabled = True  # force the legacy MarkdownV2 split path
    adapter._bot = MagicMock()
    adapter._bot.send_message = send_message
    return adapter


def _report_content() -> str:
    """A long report whose id only exists in the FIRST part (the reporter's real failure mode)."""
    head = f"Contact update report {REPORT_ID} (200 changes):\n"
    return head + "\n".join(f"{i}. contact {i}: old value -> new value" for i in range(1, 201))


async def _send_report(monkeypatch):
    sent: list[str] = []
    counter = {"n": 5000}

    async def fake_send_message(text: str, **_kwargs):
        sent.append(text)
        counter["n"] += 1
        return MagicMock(message_id=counter["n"])

    adapter = _adapter(AsyncMock(side_effect=fake_send_message))
    content = _report_content()
    expected = adapter.truncate_message(adapter.format_message(content), adapter.MAX_MESSAGE_LENGTH)
    assert len(expected) >= 2, "the fixture must actually split"
    result = await adapter._send_with_retry(chat_id=CHAT_ID, content=content)
    assert result.success is True
    assert len(sent) == len(expected)
    return adapter, sent, expected, result


def _inbound_reply(reply_to_id, echoed_text=None, quote_text=None):
    reply_to_message = SimpleNamespace(
        message_id=int(reply_to_id), text=echoed_text, caption=None,
        entities=None, caption_entities=None,
    )
    quote = None
    if quote_text is not None:
        quote = SimpleNamespace(text=quote_text, position=None)
    return SimpleNamespace(
        chat=SimpleNamespace(id=int(CHAT_ID), type="private", title=None, full_name="Alice"),
        from_user=SimpleNamespace(id=42, full_name="Alice"),
        text="Yes all", message_thread_id=None, message_id=9001,
        reply_to_message=reply_to_message, quote=quote, date=None, forum_topic_created=None,
    )


@pytest.mark.asyncio
async def test_reply_to_second_part_recovers_the_whole_message(monkeypatch):
    """Replying to part 2 returns the full logical text, including the id that only part 1 carried."""
    adapter, _sent, expected, result = await _send_report(monkeypatch)
    second_id = str(result.raw_response["message_ids"][1])

    from gateway.platforms.event import MessageType

    event = adapter._build_message_event(
        _inbound_reply(second_id, echoed_text=expected[1]), MessageType.TEXT)

    assert event.reply_to_message_id == second_id
    assert REPORT_ID in event.reply_to_text  # only in part 1 — lost before the fix
    assert "200. contact 200" in event.reply_to_text  # only in part 2
    assert f"part 2 of {len(expected)}" in event.reply_to_text


@pytest.mark.asyncio
async def test_reply_to_first_part_also_recovers_the_whole_message(monkeypatch):
    adapter, _sent, expected, result = await _send_report(monkeypatch)
    first_id = str(result.raw_response["message_ids"][0])

    from gateway.platforms.event import MessageType

    event = adapter._build_message_event(
        _inbound_reply(first_id, echoed_text=expected[0]), MessageType.TEXT)

    assert "200. contact 200" in event.reply_to_text
    assert f"part 1 of {len(expected)}" in event.reply_to_text


@pytest.mark.asyncio
async def test_native_quote_still_wins_over_the_split_index(monkeypatch):
    """#22619: a quoted substring stays the whole reply context even for a part of a split send."""
    adapter, _sent, expected, result = await _send_report(monkeypatch)
    second_id = str(result.raw_response["message_ids"][1])

    from gateway.platforms.event import MessageType

    event = adapter._build_message_event(
        _inbound_reply(second_id, echoed_text=expected[1], quote_text="contact 150: old value"),
        MessageType.TEXT)

    assert event.reply_to_text == "contact 150: old value"


@pytest.mark.asyncio
async def test_unsplit_message_reply_is_unchanged():
    """A reply to a one-part message keeps returning exactly that message."""
    async def fake_send_message(text: str, **_kwargs):
        return MagicMock(message_id=7001)

    adapter = _adapter(AsyncMock(side_effect=fake_send_message))
    result = await adapter._send_with_retry(chat_id=CHAT_ID, content="Contact 7 updated.")
    assert result.success is True

    from gateway.platforms.event import MessageType

    event = adapter._build_message_event(
        _inbound_reply("7001", echoed_text="Contact 7 updated."), MessageType.TEXT)

    assert event.reply_to_text == "Contact 7 updated."


def test_unknown_part_lookup_degrades_to_todays_behaviour(_isolated_store):
    """An id the index does not know: no exception, plain echoed text, and no group record."""
    adapter = _adapter(AsyncMock())

    from gateway.platforms.event import MessageType

    event = adapter._build_message_event(
        _inbound_reply("999999", echoed_text="some text (2/2)"), MessageType.TEXT)

    assert event.reply_to_text == "some text (2/2)"
    assert _isolated_store.lookup_group(CHAT_ID, "999999") is None


def test_store_round_trip_links_every_part_to_the_full_body(_isolated_store):
    store = _isolated_store
    store.record_group(CHAT_ID, ["11", "12", "13"], "head\nmid\ntail", 3)

    assert store.lookup_group(CHAT_ID, "11") == ("head\nmid\ntail", 1, 3)
    assert store.lookup_group(CHAT_ID, "13") == ("head\nmid\ntail", 3, 3)
    assert store.lookup_group(CHAT_ID, "14") is None
    assert store.record_group(CHAT_ID, ["21"], "single", 1) is None  # one part: nothing to link
    assert store.lookup_group(CHAT_ID, "21") is None
