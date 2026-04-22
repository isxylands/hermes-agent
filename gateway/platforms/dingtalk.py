"""
DingTalk platform adapter using Stream Mode.

Uses dingtalk-stream SDK for real-time message reception without webhooks.
Responses are sent via DingTalk's session webhook (markdown format).

Requires:
    pip install dingtalk-stream httpx
    DINGTALK_CLIENT_ID and DINGTALK_CLIENT_SECRET env vars

Configuration in config.yaml:
    platforms:
      dingtalk:
        enabled: true
        extra:
          client_id: "your-app-key"      # or DINGTALK_CLIENT_ID env var
          client_secret: "your-secret"   # or DINGTALK_CLIENT_SECRET env var
"""

import asyncio
import contextlib
import json
import logging
import os
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from urllib.parse import quote_plus

try:
    import dingtalk_stream
    from dingtalk_stream import ChatbotHandler, ChatbotMessage
    DINGTALK_STREAM_AVAILABLE = True
except ImportError:
    DINGTALK_STREAM_AVAILABLE = False
    dingtalk_stream = None  # type: ignore[assignment]

try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False
    httpx = None  # type: ignore[assignment]

try:
    import websockets
    WEBSOCKETS_AVAILABLE = True
except ImportError:
    WEBSOCKETS_AVAILABLE = False
    websockets = None  # type: ignore[assignment]

from gateway.config import Platform, PlatformConfig
from gateway.platforms.helpers import MessageDeduplicator
from gateway.platforms.base import (
    BasePlatformAdapter,
    MessageEvent,
    MessageType,
    SendResult,
)

logger = logging.getLogger(__name__)

MAX_MESSAGE_LENGTH = 20000
RECONNECT_BACKOFF = [2, 5, 10, 30, 60]
_SESSION_WEBHOOKS_MAX = 500
_DINGTALK_WEBHOOK_RE = re.compile(r"^https://(?:o?api)\.dingtalk\.com/")
_DINGTALK_OAUTH_URL = "https://api.dingtalk.com/v1.0/oauth2/accessToken"
_DINGTALK_EMOTION_REPLY_URL = "https://api.dingtalk.com/v1.0/robot/emotion/reply"
_DINGTALK_EMOTION_TEXT = "收到"
_DINGTALK_EMOTION_ENABLED_ENV = "HERMES_DINGTALK_EMOJI_TYPING_ENABLED"
_EMOTION_MARKERS_MAX = 5000
_EMOTION_MARKERS_TTL_SECONDS = 24 * 60 * 60


def _env_flag_enabled(name: str, default: bool = True) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def check_dingtalk_requirements() -> bool:
    """Check if DingTalk dependencies are available and configured."""
    if not DINGTALK_STREAM_AVAILABLE or not HTTPX_AVAILABLE:
        return False
    if not os.getenv("DINGTALK_CLIENT_ID") or not os.getenv("DINGTALK_CLIENT_SECRET"):
        return False
    return True


class DingTalkAdapter(BasePlatformAdapter):
    """DingTalk chatbot adapter using Stream Mode.

    The dingtalk-stream SDK maintains a long-lived WebSocket connection.
    Incoming messages arrive via a ChatbotHandler callback. Replies are
    sent via the incoming message's session_webhook URL using httpx.
    """

    MAX_MESSAGE_LENGTH = MAX_MESSAGE_LENGTH

    def __init__(self, config: PlatformConfig):
        super().__init__(config, Platform.DINGTALK)

        extra = config.extra or {}
        self._client_id: str = extra.get("client_id") or os.getenv("DINGTALK_CLIENT_ID", "")
        self._client_secret: str = extra.get("client_secret") or os.getenv("DINGTALK_CLIENT_SECRET", "")

        self._stream_client: Any = None
        self._stream_task: Optional[asyncio.Task] = None
        self._stream_keepalive_task: Optional[asyncio.Task] = None
        self._stream_background_tasks: set[asyncio.Task] = set()
        self._http_client: Optional["httpx.AsyncClient"] = None

        # Message deduplication
        self._dedup = MessageDeduplicator(max_size=1000)
        # Map chat_id -> session_webhook for reply routing
        self._session_webhooks: Dict[str, str] = {}
        self._emoji_typing_enabled = _env_flag_enabled(_DINGTALK_EMOTION_ENABLED_ENV, default=True)
        self._emotion_markers: Dict[str, Dict[str, Any]] = {}
        self._access_token: str = ""
        self._access_token_expires_at: float = 0.0

    # -- Connection lifecycle -----------------------------------------------

    @staticmethod
    def _raw_message_value(raw_message: Any, attr_name: str, *dict_keys: str) -> str:
        value: Any = ""
        if raw_message is not None and not isinstance(raw_message, dict):
            value = getattr(raw_message, attr_name, "")
        if isinstance(raw_message, dict):
            for key in dict_keys:
                dict_value = raw_message.get(key, "")
                if dict_value:
                    value = dict_value
                    break
        if isinstance(value, (int, float)):
            return str(value)
        if isinstance(value, str):
            return value.strip()
        return ""

    def _build_response_metadata(self, event: MessageEvent) -> Optional[Dict[str, Any]]:
        metadata = super()._build_response_metadata(event) or {}
        raw_message = getattr(event, "raw_message", None)
        chat_id = event.source.chat_id if event.source else None

        session_webhook = self._raw_message_value(raw_message, "session_webhook", "sessionWebhook", "session_webhook")
        incoming_message_id = self._raw_message_value(raw_message, "message_id", "msgId", "message_id")
        conversation_id = self._raw_message_value(raw_message, "conversation_id", "conversationId", "conversation_id")
        robot_code = self._raw_message_value(raw_message, "robot_code", "robotCode", "robot_code")

        if session_webhook and _DINGTALK_WEBHOOK_RE.match(session_webhook):
            metadata["session_webhook"] = session_webhook
            if chat_id:
                self._session_webhooks[chat_id] = session_webhook
        elif chat_id:
            cached = self._session_webhooks.get(chat_id)
            if cached:
                metadata["session_webhook"] = cached

        incoming_message_id = getattr(event, "message_id", None) or incoming_message_id
        if incoming_message_id:
            metadata["incoming_message_id"] = str(incoming_message_id)
        if conversation_id:
            metadata["conversation_id"] = conversation_id
        if robot_code or self._client_id:
            metadata["robot_code"] = robot_code or self._client_id

        return metadata or None

    def _prune_emotion_markers(self, now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        cutoff = now - _EMOTION_MARKERS_TTL_SECONDS
        stale_keys = [
            key
            for key, state in self._emotion_markers.items()
            if float(state.get("updated_at", 0.0)) < cutoff
        ]
        for key in stale_keys:
            self._emotion_markers.pop(key, None)
        while len(self._emotion_markers) > _EMOTION_MARKERS_MAX:
            self._emotion_markers.pop(next(iter(self._emotion_markers)), None)

    async def _get_access_token(self) -> str:
        if not self._http_client:
            raise RuntimeError("HTTP client not initialized")
        now = time.time()
        if self._access_token and self._access_token_expires_at > now + 60:
            return self._access_token

        resp = await self._http_client.post(
            _DINGTALK_OAUTH_URL,
            json={"appKey": self._client_id, "appSecret": self._client_secret},
            timeout=10.0,
        )
        resp.raise_for_status()
        payload = resp.json()
        access_token = str(payload.get("accessToken") or "").strip()
        if not access_token:
            raise RuntimeError(f"Missing accessToken in DingTalk OAuth response: {payload}")
        expire_in = int(payload.get("expireIn") or 7200)
        self._access_token = access_token
        self._access_token_expires_at = now + max(expire_in, 60)
        return access_token

    async def _send_received_emotion(
        self,
        incoming_message_id: str,
        conversation_id: str,
        robot_code: str,
    ) -> None:
        if not self._http_client:
            raise RuntimeError("HTTP client not initialized")

        access_token = await self._get_access_token()
        payload = {
            "robotCode": robot_code,
            "openMsgId": incoming_message_id,
            "openConversationId": conversation_id,
            "emotionType": 2,
            "emotionName": _DINGTALK_EMOTION_TEXT,
            "textEmotion": {
                "emotionId": "2659900",
                "emotionName": _DINGTALK_EMOTION_TEXT,
                "text": _DINGTALK_EMOTION_TEXT,
                "backgroundId": "im_bg_1",
            },
        }
        resp = await self._http_client.post(
            _DINGTALK_EMOTION_REPLY_URL,
            json=payload,
            headers={
                "x-acs-dingtalk-access-token": access_token,
                "Content-Type": "application/json",
            },
            timeout=10.0,
        )
        resp.raise_for_status()

    async def connect(self) -> bool:
        """Connect to DingTalk via Stream Mode."""
        if not DINGTALK_STREAM_AVAILABLE:
            logger.warning("[%s] dingtalk-stream not installed. Run: pip install dingtalk-stream", self.name)
            return False
        if not HTTPX_AVAILABLE:
            logger.warning("[%s] httpx not installed. Run: pip install httpx", self.name)
            return False
        if not WEBSOCKETS_AVAILABLE:
            logger.warning("[%s] websockets not installed. Run: pip install websockets", self.name)
            return False
        if not self._client_id or not self._client_secret:
            logger.warning("[%s] DINGTALK_CLIENT_ID and DINGTALK_CLIENT_SECRET required", self.name)
            return False

        try:
            self._http_client = httpx.AsyncClient(timeout=30.0)

            credential = dingtalk_stream.Credential(self._client_id, self._client_secret)
            self._stream_client = dingtalk_stream.DingTalkStreamClient(credential)

            # Capture the current event loop for cross-thread dispatch
            loop = asyncio.get_running_loop()
            handler = _IncomingHandler(self, loop)
            self._stream_client.register_callback_handler(
                dingtalk_stream.ChatbotMessage.TOPIC, handler
            )
            logger.debug(
                "[%s] Registered DingTalk callback topics: %s",
                self.name,
                list(self._stream_client.callback_handler_map.keys()),
            )

            self._stream_task = asyncio.create_task(self._run_stream())
            self._mark_connected()
            logger.info("[%s] Connected via Stream Mode", self.name)
            return True
        except Exception as e:
            logger.error("[%s] Failed to connect: %s", self.name, e)
            return False

    async def _run_stream(self) -> None:
        """Run the DingTalk stream client with adapter-controlled reconnects."""
        backoff_idx = 0
        while self._running and self._stream_client is not None:
            try:
                logger.debug("[%s] Starting stream client...", self.name)
                self._stream_client.pre_start()
                connection = await asyncio.to_thread(self._stream_client.open_connection)
                if not self._running:
                    return
                if not connection:
                    raise RuntimeError("open connection failed")

                endpoint = connection.get("endpoint")
                ticket = connection.get("ticket")
                if not endpoint or not ticket:
                    raise RuntimeError(f"invalid connection payload: {connection!r}")

                logger.info("[%s] endpoint is %s", self.name, connection)
                uri = f"{endpoint}?ticket={quote_plus(ticket)}"
                async with websockets.connect(uri) as websocket:
                    self._stream_client.websocket = websocket
                    backoff_idx = 0
                    self._stream_keepalive_task = asyncio.create_task(
                        self._stream_client.keepalive(websocket)
                    )
                    async for raw_message in websocket:
                        if not self._running:
                            break
                        json_message = json.loads(raw_message)
                        task = asyncio.create_task(
                            self._stream_client.background_task(json_message)
                        )
                        self._track_stream_background_task(task)
            except asyncio.CancelledError:
                return
            except Exception as e:
                if not self._running:
                    return
                logger.warning("[%s] Stream client error: %s", self.name, e)
            finally:
                await self._close_stream_websocket()
                await self._cancel_stream_keepalive_task()

            if not self._running:
                return

            delay = RECONNECT_BACKOFF[min(backoff_idx, len(RECONNECT_BACKOFF) - 1)]
            logger.info("[%s] Reconnecting in %ds...", self.name, delay)
            await asyncio.sleep(delay)
            backoff_idx += 1

    def _track_stream_background_task(self, task: asyncio.Task) -> None:
        """Keep stream-dispatch tasks alive until they finish."""
        self._stream_background_tasks.add(task)
        task.add_done_callback(self._stream_background_tasks.discard)

    async def _cancel_stream_keepalive_task(self) -> None:
        task = self._stream_keepalive_task
        if not task:
            return
        self._stream_keepalive_task = None
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def _cancel_stream_background_tasks(self) -> None:
        tasks = list(self._stream_background_tasks)
        if not tasks:
            return
        self._stream_background_tasks.clear()
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _close_stream_websocket(self) -> None:
        if not self._stream_client:
            return
        websocket = getattr(self._stream_client, "websocket", None)
        if websocket is None:
            return
        try:
            await websocket.close()
        except Exception:
            logger.debug("[%s] Error while closing DingTalk websocket", self.name, exc_info=True)
        finally:
            self._stream_client.websocket = None

    async def disconnect(self) -> None:
        """Disconnect from DingTalk."""
        self._running = False
        self._mark_disconnected()

        await self._close_stream_websocket()
        await self._cancel_stream_keepalive_task()
        await self._cancel_stream_background_tasks()

        if self._stream_task:
            self._stream_task.cancel()
            try:
                await self._stream_task
            except asyncio.CancelledError:
                pass
            self._stream_task = None

        if self._http_client:
            await self._http_client.aclose()
            self._http_client = None

        self._stream_client = None
        self._session_webhooks.clear()
        self._emotion_markers.clear()
        self._access_token = ""
        self._access_token_expires_at = 0.0
        self._dedup.clear()
        logger.info("[%s] Disconnected", self.name)

    # -- Inbound message processing -----------------------------------------

    async def _on_message(self, message: "ChatbotMessage") -> None:
        """Process an incoming DingTalk chatbot message."""
        msg_id = getattr(message, "message_id", None) or uuid.uuid4().hex
        if self._dedup.is_duplicate(msg_id):
            logger.debug("[%s] Duplicate message %s, skipping", self.name, msg_id)
            return

        text = self._extract_text(message)
        if not text:
            logger.debug("[%s] Empty message, skipping", self.name)
            return

        # Chat context
        conversation_id = getattr(message, "conversation_id", "") or ""
        conversation_type = getattr(message, "conversation_type", "1")
        is_group = str(conversation_type) == "2"
        sender_id = getattr(message, "sender_id", "") or ""
        sender_nick = getattr(message, "sender_nick", "") or sender_id
        sender_staff_id = getattr(message, "sender_staff_id", "") or ""

        chat_id = conversation_id or sender_id
        chat_type = "group" if is_group else "dm"

        # Store session webhook for reply routing (validate origin to prevent SSRF)
        session_webhook = getattr(message, "session_webhook", None) or ""
        if session_webhook and chat_id and _DINGTALK_WEBHOOK_RE.match(session_webhook):
            if len(self._session_webhooks) >= _SESSION_WEBHOOKS_MAX:
                # Evict oldest entry to cap memory growth
                try:
                    self._session_webhooks.pop(next(iter(self._session_webhooks)))
                except StopIteration:
                    pass
            self._session_webhooks[chat_id] = session_webhook
            logger.debug("[%s] Cached session webhook for %s", self.name, chat_id)

        source = self.build_source(
            chat_id=chat_id,
            chat_name=getattr(message, "conversation_title", None),
            chat_type=chat_type,
            user_id=sender_id,
            user_name=sender_nick,
            user_id_alt=sender_staff_id if sender_staff_id else None,
        )

        # Parse timestamp
        create_at = getattr(message, "create_at", None)
        try:
            timestamp = datetime.fromtimestamp(int(create_at) / 1000, tz=timezone.utc) if create_at else datetime.now(tz=timezone.utc)
        except (ValueError, OSError, TypeError):
            timestamp = datetime.now(tz=timezone.utc)

        event = MessageEvent(
            text=text,
            message_type=MessageType.TEXT,
            source=source,
            message_id=msg_id,
            raw_message=message,
            timestamp=timestamp,
        )

        logger.debug("[%s] Message from %s in %s: %s",
                      self.name, sender_nick, chat_id[:20] if chat_id else "?", text[:50])
        await self.handle_message(event)

    @staticmethod
    def _extract_text(message: "ChatbotMessage") -> str:
        """Extract plain text from a DingTalk chatbot message."""
        get_text_list = getattr(message, "get_text_list", None)
        if callable(get_text_list):
            try:
                text_list = get_text_list() or []
            except Exception:
                text_list = []
            if text_list:
                joined = "\n".join(
                    str(part).strip() for part in text_list if str(part).strip()
                ).strip()
                if joined:
                    return joined

        text = getattr(message, "text", None) or ""
        if isinstance(text, dict):
            content = text.get("content", "").strip()
        elif hasattr(text, "content"):
            content = str(getattr(text, "content", "")).strip()
        elif isinstance(text, str):
            content = text.strip()
        else:
            content = ""

        # Fall back to test doubles / alternate rich-text payload shapes if present.
        if not content:
            rich_text = getattr(message, "rich_text", None)
            if rich_text and isinstance(rich_text, list):
                parts = [item["text"] for item in rich_text
                         if isinstance(item, dict) and item.get("text")]
                content = " ".join(parts).strip()

        if not content:
            rich_text_content = getattr(message, "rich_text_content", None)
            rich_text_list = getattr(rich_text_content, "rich_text_list", None)
            if rich_text_list:
                parts = [item["text"] for item in rich_text_list
                         if isinstance(item, dict) and item.get("text")]
                content = " ".join(parts).strip()
        return content

    # -- Outbound messaging -------------------------------------------------

    async def send(
        self,
        chat_id: str,
        content: str,
        reply_to: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SendResult:
        """Send a markdown reply via DingTalk session webhook."""
        metadata = metadata or {}

        session_webhook = metadata.get("session_webhook") or self._session_webhooks.get(chat_id)
        if not session_webhook:
            return SendResult(success=False,
                              error="No session_webhook available. Reply must follow an incoming message.")

        if not self._http_client:
            return SendResult(success=False, error="HTTP client not initialized")

        payload = {
            "msgtype": "markdown",
            "markdown": {"title": "Hermes", "text": content[:self.MAX_MESSAGE_LENGTH]},
        }

        try:
            resp = await self._http_client.post(session_webhook, json=payload, timeout=15.0)
            if resp.status_code < 300:
                return SendResult(success=True, message_id=uuid.uuid4().hex[:12])
            body = resp.text
            logger.warning("[%s] Send failed HTTP %d: %s", self.name, resp.status_code, body[:200])
            return SendResult(success=False, error=f"HTTP {resp.status_code}: {body[:200]}")
        except httpx.TimeoutException:
            return SendResult(success=False, error="Timeout sending message to DingTalk")
        except Exception as e:
            logger.error("[%s] Send error: %s", self.name, e)
            return SendResult(success=False, error=str(e))

    async def send_typing(self, chat_id: str, metadata=None) -> None:
        """Send a one-shot DingTalk emoji receipt on the incoming message."""
        if not self._emoji_typing_enabled:
            logger.debug("[%s] DingTalk emoji typing disabled via %s", self.name, _DINGTALK_EMOTION_ENABLED_ENV)
            return
        metadata = metadata or {}
        incoming_message_id = str(metadata.get("incoming_message_id") or "").strip()
        conversation_id = str(metadata.get("conversation_id") or "").strip()
        robot_code = str(metadata.get("robot_code") or self._client_id or "").strip()
        if not incoming_message_id or not conversation_id or not robot_code:
            logger.debug(
                "[%s] Skip DingTalk emoji typing due to incomplete metadata: incoming_message_id=%r conversation_id=%r robot_code=%r",
                self.name,
                incoming_message_id,
                conversation_id,
                robot_code,
            )
            return

        now = time.time()
        self._prune_emotion_markers(now)
        emotion_key = f"{conversation_id}:{incoming_message_id}"
        if emotion_key in self._emotion_markers:
            logger.debug("[%s] DingTalk emoji typing already processed for %s", self.name, emotion_key)
            return

        try:
            await self._send_received_emotion(incoming_message_id, conversation_id, robot_code)
            self._emotion_markers[emotion_key] = {
                "key": emotion_key,
                "status": "sent",
                "created_at": now,
                "updated_at": now,
            }
            logger.info("[%s] Sent DingTalk receipt emoji '%s' for %s", self.name, _DINGTALK_EMOTION_TEXT, emotion_key)
        except Exception as exc:
            self._emotion_markers[emotion_key] = {
                "key": emotion_key,
                "status": "failed",
                "created_at": now,
                "updated_at": now,
            }
            logger.warning(
                "[%s] DingTalk emoji typing failed for %s: %s",
                self.name,
                emotion_key,
                exc,
            )
        finally:
            self._prune_emotion_markers()

    async def stop_typing(self, chat_id: str) -> None:
        """No-op remotely; only prune local DingTalk emoji typing cache."""
        self._prune_emotion_markers()

    async def get_chat_info(self, chat_id: str) -> Dict[str, Any]:
        """Return basic info about a DingTalk conversation."""
        return {"name": chat_id, "type": "group" if "group" in chat_id.lower() else "dm"}


# ---------------------------------------------------------------------------
# Internal stream handler
# ---------------------------------------------------------------------------

class _IncomingHandler(ChatbotHandler if DINGTALK_STREAM_AVAILABLE else object):
    """dingtalk-stream ChatbotHandler that forwards messages to the adapter."""

    def __init__(self, adapter: DingTalkAdapter, loop: asyncio.AbstractEventLoop):
        if DINGTALK_STREAM_AVAILABLE:
            super().__init__()
        self._adapter = adapter
        self._loop = loop

    @staticmethod
    def _log_async_task_result(task: asyncio.Task) -> None:
        try:
            task.result()
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("[DingTalk] Error processing incoming message")

    @staticmethod
    def _log_threadsafe_result(future) -> None:
        try:
            future.result()
        except Exception:
            logger.exception("[DingTalk] Error processing incoming message")

    async def process(self, message):
        """Schedule DingTalk callback processing and acknowledge immediately.

        The SDK awaits this coroutine before sending the ACK payload. We keep the
        ACK path fast by dispatching Hermes processing in the background and
        returning STATUS_OK immediately.
        """
        loop = self._loop
        if loop is None or loop.is_closed():
            logger.error("[DingTalk] Event loop unavailable, cannot dispatch message")
            return dingtalk_stream.AckMessage.STATUS_OK, "OK"

        try:
            incoming_message = dingtalk_stream.ChatbotMessage.from_dict(message.data)
        except Exception:
            logger.exception("[DingTalk] Failed to decode callback payload: %r", message)
            return dingtalk_stream.AckMessage.STATUS_OK, "OK"

        if logger.isEnabledFor(logging.DEBUG):
            try:
                logger.debug(
                    "[%s] DingTalk callback payload: %s",
                    self._adapter.name,
                    json.dumps(incoming_message.to_dict(), ensure_ascii=False),
                )
            except Exception:
                logger.debug(
                    "[%s] DingTalk callback payload could not be serialized",
                    self._adapter.name,
                    exc_info=True,
                )

        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if running_loop is loop:
            task = loop.create_task(self._adapter._on_message(incoming_message))
            task.add_done_callback(self._log_async_task_result)
        else:
            future = asyncio.run_coroutine_threadsafe(
                self._adapter._on_message(incoming_message), loop
            )
            future.add_done_callback(self._log_threadsafe_result)

        return dingtalk_stream.AckMessage.STATUS_OK, "OK"
