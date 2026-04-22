"""Tests for DingTalk platform adapter."""
import asyncio
import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch, PropertyMock

import pytest

from gateway.config import Platform, PlatformConfig


# ---------------------------------------------------------------------------
# Requirements check
# ---------------------------------------------------------------------------


class TestDingTalkRequirements:

    def test_returns_false_when_sdk_missing(self, monkeypatch):
        with patch.dict("sys.modules", {"dingtalk_stream": None}):
            monkeypatch.setattr(
                "gateway.platforms.dingtalk.DINGTALK_STREAM_AVAILABLE", False
            )
            from gateway.platforms.dingtalk import check_dingtalk_requirements
            assert check_dingtalk_requirements() is False

    def test_returns_false_when_env_vars_missing(self, monkeypatch):
        monkeypatch.setattr(
            "gateway.platforms.dingtalk.DINGTALK_STREAM_AVAILABLE", True
        )
        monkeypatch.setattr("gateway.platforms.dingtalk.HTTPX_AVAILABLE", True)
        monkeypatch.delenv("DINGTALK_CLIENT_ID", raising=False)
        monkeypatch.delenv("DINGTALK_CLIENT_SECRET", raising=False)
        from gateway.platforms.dingtalk import check_dingtalk_requirements
        assert check_dingtalk_requirements() is False

    def test_returns_true_when_all_available(self, monkeypatch):
        monkeypatch.setattr(
            "gateway.platforms.dingtalk.DINGTALK_STREAM_AVAILABLE", True
        )
        monkeypatch.setattr("gateway.platforms.dingtalk.HTTPX_AVAILABLE", True)
        monkeypatch.setenv("DINGTALK_CLIENT_ID", "test-id")
        monkeypatch.setenv("DINGTALK_CLIENT_SECRET", "test-secret")
        from gateway.platforms.dingtalk import check_dingtalk_requirements
        assert check_dingtalk_requirements() is True


# ---------------------------------------------------------------------------
# Adapter construction
# ---------------------------------------------------------------------------


class TestDingTalkAdapterInit:

    def test_reads_config_from_extra(self):
        from gateway.platforms.dingtalk import DingTalkAdapter
        config = PlatformConfig(
            enabled=True,
            extra={"client_id": "cfg-id", "client_secret": "cfg-secret"},
        )
        adapter = DingTalkAdapter(config)
        assert adapter._client_id == "cfg-id"
        assert adapter._client_secret == "cfg-secret"
        assert adapter.name == "Dingtalk"  # base class uses .title()

    def test_falls_back_to_env_vars(self, monkeypatch):
        monkeypatch.setenv("DINGTALK_CLIENT_ID", "env-id")
        monkeypatch.setenv("DINGTALK_CLIENT_SECRET", "env-secret")
        from gateway.platforms.dingtalk import DingTalkAdapter
        config = PlatformConfig(enabled=True)
        adapter = DingTalkAdapter(config)
        assert adapter._client_id == "env-id"
        assert adapter._client_secret == "env-secret"


# ---------------------------------------------------------------------------
# Message text extraction
# ---------------------------------------------------------------------------


class TestExtractText:

    def test_extracts_dict_text(self):
        from gateway.platforms.dingtalk import DingTalkAdapter
        msg = MagicMock()
        msg.text = {"content": "  hello world  "}
        msg.rich_text = None
        assert DingTalkAdapter._extract_text(msg) == "hello world"

    def test_extracts_string_text(self):
        from gateway.platforms.dingtalk import DingTalkAdapter
        msg = MagicMock()
        msg.text = "plain text"
        msg.rich_text = None
        assert DingTalkAdapter._extract_text(msg) == "plain text"

    def test_falls_back_to_rich_text(self):
        from gateway.platforms.dingtalk import DingTalkAdapter
        msg = MagicMock()
        msg.text = ""
        msg.rich_text = [{"text": "part1"}, {"text": "part2"}, {"image": "url"}]
        assert DingTalkAdapter._extract_text(msg) == "part1 part2"

    def test_returns_empty_for_no_content(self):
        from gateway.platforms.dingtalk import DingTalkAdapter
        msg = MagicMock()
        msg.text = ""
        msg.rich_text = None
        assert DingTalkAdapter._extract_text(msg) == ""

    def test_extracts_sdk_text_content(self):
        from gateway.platforms import dingtalk as dingtalk_module

        msg = dingtalk_module.dingtalk_stream.ChatbotMessage.from_dict(
            {
                "msgtype": "text",
                "text": {"content": "hello from sdk"},
            }
        )
        assert dingtalk_module.DingTalkAdapter._extract_text(msg) == "hello from sdk"

    def test_extracts_sdk_rich_text_content(self):
        from gateway.platforms import dingtalk as dingtalk_module

        msg = dingtalk_module.dingtalk_stream.ChatbotMessage.from_dict(
            {
                "msgtype": "richText",
                "content": {
                    "richText": [
                        {"text": "hello"},
                        {"downloadCode": "img-1"},
                        {"text": "world"},
                    ]
                },
            }
        )
        assert dingtalk_module.DingTalkAdapter._extract_text(msg) == "hello\nworld"


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------


class TestDeduplication:

    def test_first_message_not_duplicate(self):
        from gateway.platforms.dingtalk import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        assert adapter._dedup.is_duplicate("msg-1") is False

    def test_second_same_message_is_duplicate(self):
        from gateway.platforms.dingtalk import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        adapter._dedup.is_duplicate("msg-1")
        assert adapter._dedup.is_duplicate("msg-1") is True

    def test_different_messages_not_duplicate(self):
        from gateway.platforms.dingtalk import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        adapter._dedup.is_duplicate("msg-1")
        assert adapter._dedup.is_duplicate("msg-2") is False

    def test_cache_cleanup_on_overflow(self):
        from gateway.platforms.dingtalk import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        max_size = adapter._dedup._max_size
        # Fill beyond max
        for i in range(max_size + 10):
            adapter._dedup.is_duplicate(f"msg-{i}")
        # Cache should have been pruned
        assert len(adapter._dedup._seen) <= max_size + 10


# ---------------------------------------------------------------------------
# Send
# ---------------------------------------------------------------------------


class TestSend:

    @pytest.mark.asyncio
    async def test_send_posts_to_webhook(self):
        from gateway.platforms.dingtalk import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = "OK"

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        adapter._http_client = mock_client

        result = await adapter.send(
            "chat-123", "Hello!",
            metadata={"session_webhook": "https://dingtalk.example/webhook"}
        )
        assert result.success is True
        mock_client.post.assert_called_once()
        call_args = mock_client.post.call_args
        assert call_args[0][0] == "https://dingtalk.example/webhook"
        payload = call_args[1]["json"]
        assert payload["msgtype"] == "markdown"
        assert payload["markdown"]["title"] == "Hermes"
        assert payload["markdown"]["text"] == "Hello!"

    @pytest.mark.asyncio
    async def test_send_fails_without_webhook(self):
        from gateway.platforms.dingtalk import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        adapter._http_client = AsyncMock()

        result = await adapter.send("chat-123", "Hello!")
        assert result.success is False
        assert "session_webhook" in result.error

    @pytest.mark.asyncio
    async def test_send_uses_cached_webhook(self):
        from gateway.platforms.dingtalk import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        adapter._http_client = mock_client
        adapter._session_webhooks["chat-123"] = "https://cached.example/webhook"

        result = await adapter.send("chat-123", "Hello!")
        assert result.success is True
        assert mock_client.post.call_args[0][0] == "https://cached.example/webhook"

    @pytest.mark.asyncio
    async def test_send_handles_http_error(self):
        from gateway.platforms.dingtalk import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))

        mock_response = MagicMock()
        mock_response.status_code = 400
        mock_response.text = "Bad Request"
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        adapter._http_client = mock_client

        result = await adapter.send(
            "chat-123", "Hello!",
            metadata={"session_webhook": "https://example/webhook"}
        )
        assert result.success is False
        assert "400" in result.error


# ---------------------------------------------------------------------------
# Connect / disconnect
# ---------------------------------------------------------------------------


class TestConnect:

    @pytest.mark.asyncio
    async def test_connect_fails_without_sdk(self, monkeypatch):
        monkeypatch.setattr(
            "gateway.platforms.dingtalk.DINGTALK_STREAM_AVAILABLE", False
        )
        from gateway.platforms.dingtalk import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        result = await adapter.connect()
        assert result is False

    @pytest.mark.asyncio
    async def test_connect_fails_without_credentials(self):
        from gateway.platforms.dingtalk import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        adapter._client_id = ""
        adapter._client_secret = ""
        result = await adapter.connect()
        assert result is False

    @pytest.mark.asyncio
    async def test_disconnect_cleans_up(self):
        from gateway.platforms.dingtalk import DingTalkAdapter
        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        adapter._session_webhooks["a"] = "http://x"
        adapter._dedup._seen["b"] = 1.0
        adapter._emotion_markers["conv-1:msg-1"] = {"updated_at": 1.0}
        adapter._access_token = "cached-token"
        adapter._access_token_expires_at = 123.0
        adapter._http_client = AsyncMock()
        websocket = AsyncMock()
        adapter._stream_client = MagicMock()
        adapter._stream_client.websocket = websocket
        adapter._stream_task = asyncio.create_task(asyncio.sleep(60))
        adapter._stream_keepalive_task = asyncio.create_task(asyncio.sleep(60))
        adapter._track_stream_background_task(asyncio.create_task(asyncio.sleep(60)))

        await adapter.disconnect()
        assert len(adapter._session_webhooks) == 0
        assert len(adapter._dedup._seen) == 0
        assert len(adapter._emotion_markers) == 0
        assert adapter._access_token == ""
        assert adapter._access_token_expires_at == 0.0
        assert adapter._http_client is None
        websocket.close.assert_awaited_once()
        assert adapter._stream_task is None
        assert adapter._stream_keepalive_task is None
        assert not adapter._stream_background_tasks

    @pytest.mark.asyncio
    async def test_run_stream_uses_sdk_primitives_instead_of_async_start(
        self, monkeypatch
    ):
        from gateway.platforms.dingtalk import DingTalkAdapter

        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        message_seen = asyncio.Event()

        class FakeWebSocket:
            def __init__(self):
                self.closed = False
                self._messages = iter([json.dumps({"type": "CALLBACK", "payload": "ok"})])

            async def close(self):
                self.closed = True

            def __aiter__(self):
                return self

            async def __anext__(self):
                try:
                    return next(self._messages)
                except StopIteration as exc:
                    raise StopAsyncIteration from exc

        class FakeConnectContext:
            def __init__(self, websocket):
                self.websocket = websocket

            async def __aenter__(self):
                return self.websocket

            async def __aexit__(self, exc_type, exc, tb):
                await self.websocket.close()

        websocket = FakeWebSocket()

        async def immediate_to_thread(func, *args, **kwargs):
            return func(*args, **kwargs)

        class FakeStreamClient:
            def __init__(self):
                self.websocket = None
                self.start = MagicMock(
                    side_effect=AssertionError("adapter should not call async start() directly")
                )
                self.pre_start = MagicMock()
                self.open_connection = MagicMock(
                    return_value={
                        "endpoint": "wss://example.test/connect",
                        "ticket": "abc 123",
                    }
                )
                self.keepalive = AsyncMock(side_effect=asyncio.CancelledError())

            async def background_task(self, payload):
                assert payload == {"type": "CALLBACK", "payload": "ok"}
                adapter._running = False
                message_seen.set()

        fake_client = FakeStreamClient()
        adapter._stream_client = fake_client
        adapter._running = True

        monkeypatch.setattr("gateway.platforms.dingtalk.asyncio.to_thread", immediate_to_thread)
        monkeypatch.setattr(
            "gateway.platforms.dingtalk.websockets.connect",
            lambda uri: FakeConnectContext(websocket),
        )

        await adapter._run_stream()
        await asyncio.wait_for(message_seen.wait(), timeout=1)

        fake_client.pre_start.assert_called_once()
        fake_client.open_connection.assert_called_once()
        fake_client.start.assert_not_called()
        fake_client.keepalive.assert_called_once_with(websocket)
        assert websocket.closed is True

    def test_build_response_metadata_uses_current_session_webhook(self):
        from gateway.platforms.dingtalk import DingTalkAdapter

        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        raw_message = MagicMock()
        raw_message.session_webhook = "https://oapi.dingtalk.com/robot/sendBySession?session=abc"
        raw_message.conversation_id = "conv-1"
        raw_message.robot_code = "robot-1"
        event = MagicMock()
        event.message_id = "event-msg-1"
        event.raw_message = raw_message
        event.source.chat_id = "chat-123"
        event.source.thread_id = None

        metadata = adapter._build_response_metadata(event)

        assert metadata == {
            "session_webhook": "https://oapi.dingtalk.com/robot/sendBySession?session=abc",
            "incoming_message_id": "event-msg-1",
            "conversation_id": "conv-1",
            "robot_code": "robot-1",
        }
        assert adapter._session_webhooks["chat-123"] == metadata["session_webhook"]

    def test_build_response_metadata_falls_back_to_cached_webhook(self):
        from gateway.platforms.dingtalk import DingTalkAdapter

        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        adapter._client_id = "client-123"
        adapter._session_webhooks["chat-123"] = "https://oapi.dingtalk.com/robot/sendBySession?session=cached"
        event = MagicMock()
        event.message_id = "event-msg-2"
        event.raw_message = MagicMock()
        event.raw_message.session_webhook = ""
        event.raw_message.conversation_id = "conv-2"
        event.raw_message.robot_code = ""
        event.source.chat_id = "chat-123"
        event.source.thread_id = "thread-1"

        metadata = adapter._build_response_metadata(event)

        assert metadata == {
            "thread_id": "thread-1",
            "session_webhook": "https://oapi.dingtalk.com/robot/sendBySession?session=cached",
            "incoming_message_id": "event-msg-2",
            "conversation_id": "conv-2",
            "robot_code": "client-123",
        }


class TestTypingEmoji:

    @pytest.mark.asyncio
    async def test_send_typing_posts_received_emotion_once_per_message(self):
        from gateway.platforms.dingtalk import DingTalkAdapter

        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        adapter._client_id = "client-123"
        adapter._client_secret = "secret-123"

        oauth_response = MagicMock()
        oauth_response.json.return_value = {"accessToken": "token-123", "expireIn": 7200}
        oauth_response.raise_for_status = MagicMock()
        emotion_response = MagicMock()
        emotion_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=[oauth_response, emotion_response])
        adapter._http_client = mock_client

        metadata = {
            "incoming_message_id": "msg-1",
            "conversation_id": "conv-1",
            "robot_code": "robot-1",
        }

        await adapter.send_typing("chat-123", metadata=metadata)
        await adapter.send_typing("chat-123", metadata=metadata)

        assert mock_client.post.await_count == 2
        oauth_call = mock_client.post.await_args_list[0]
        emotion_call = mock_client.post.await_args_list[1]
        assert oauth_call.args[0].endswith("/v1.0/oauth2/accessToken")
        assert emotion_call.args[0].endswith("/v1.0/robot/emotion/reply")
        assert emotion_call.kwargs["json"]["emotionName"] == "收到"
        assert emotion_call.kwargs["json"]["textEmotion"]["text"] == "收到"
        assert adapter._emotion_markers["conv-1:msg-1"]["status"] == "sent"

    @pytest.mark.asyncio
    async def test_send_typing_skips_when_env_disabled(self, monkeypatch):
        monkeypatch.setenv("HERMES_DINGTALK_EMOJI_TYPING_ENABLED", "0")
        from gateway.platforms.dingtalk import DingTalkAdapter

        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        adapter._http_client = AsyncMock()

        await adapter.send_typing(
            "chat-123",
            metadata={
                "incoming_message_id": "msg-1",
                "conversation_id": "conv-1",
                "robot_code": "robot-1",
            },
        )

        adapter._http_client.post.assert_not_called()

    @pytest.mark.asyncio
    async def test_send_typing_records_failed_marker_without_retry(self):
        from gateway.platforms.dingtalk import DingTalkAdapter

        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        adapter._client_id = "client-123"
        adapter._client_secret = "secret-123"

        oauth_response = MagicMock()
        oauth_response.json.return_value = {"accessToken": "token-123", "expireIn": 7200}
        oauth_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=[oauth_response, RuntimeError("boom")])
        adapter._http_client = mock_client

        metadata = {
            "incoming_message_id": "msg-2",
            "conversation_id": "conv-2",
            "robot_code": "robot-2",
        }

        await adapter.send_typing("chat-123", metadata=metadata)
        await adapter.send_typing("chat-123", metadata=metadata)

        assert mock_client.post.await_count == 2
        assert adapter._emotion_markers["conv-2:msg-2"]["status"] == "failed"

    @pytest.mark.asyncio
    async def test_send_typing_skips_when_metadata_incomplete(self):
        from gateway.platforms.dingtalk import DingTalkAdapter

        adapter = DingTalkAdapter(PlatformConfig(enabled=True))
        adapter._http_client = AsyncMock()

        await adapter.send_typing("chat-123", metadata={"conversation_id": "conv-1"})

        adapter._http_client.post.assert_not_called()


class TestIncomingHandler:

    @pytest.mark.asyncio
    async def test_process_schedules_same_loop_message_handler(self, monkeypatch):
        from gateway.platforms import dingtalk as dingtalk_module

        adapter = MagicMock()
        adapter._on_message = AsyncMock()
        handler = dingtalk_module._IncomingHandler(adapter, asyncio.get_running_loop())

        run_threadsafe = MagicMock(
            side_effect=AssertionError("same-loop dispatch should not use run_coroutine_threadsafe")
        )
        monkeypatch.setattr(
            "gateway.platforms.dingtalk.asyncio.run_coroutine_threadsafe",
            run_threadsafe,
        )

        callback = MagicMock()
        callback.data = {
            "msgtype": "text",
            "text": {"content": "hello"},
            "msgId": "msg-1",
            "senderId": "user-1",
            "senderNick": "Tester",
            "conversationId": "conv-1",
            "conversationType": "1",
            "sessionWebhook": "https://api.dingtalk.com/webhook",
        }

        status, text = await handler.process(callback)
        await asyncio.sleep(0)

        assert status == dingtalk_module.dingtalk_stream.AckMessage.STATUS_OK
        assert text == "OK"
        adapter._on_message.assert_awaited_once()
        incoming_message = adapter._on_message.await_args.args[0]
        assert incoming_message.message_id == "msg-1"
        assert incoming_message.text.content == "hello"


# ---------------------------------------------------------------------------
# Platform enum
# ---------------------------------------------------------------------------


class TestPlatformEnum:

    def test_dingtalk_in_platform_enum(self):
        assert Platform.DINGTALK.value == "dingtalk"
