"""Focused tests for SparkLLMClient connection behavior."""

import asyncio
import json

import websockets

from app.config import Settings
from app.llm.base import LLMMessage
from app.llm.spark_client import SparkLLMClient


class _FakeWebSocket:
    def __init__(self) -> None:
        self.sent_messages = []
        self._frames = [
            json.dumps(
                {
                    "header": {"code": 0, "status": 2},
                    "payload": {
                        "choices": {
                            "status": 2,
                            "text": [{"content": "测试成功"}],
                        }
                    },
                },
                ensure_ascii=False,
            )
        ]

    async def send(self, payload: str) -> None:
        self.sent_messages.append(payload)

    async def recv(self) -> str:
        return self._frames.pop(0)


class _FakeConnection:
    def __init__(self, websocket):
        self.websocket = websocket

    async def __aenter__(self):
        return self.websocket

    async def __aexit__(self, exc_type, exc, tb):
        return False


def test_spark_client_disables_keepalive_ping(monkeypatch) -> None:
    captured_kwargs = {}
    fake_websocket = _FakeWebSocket()

    def fake_connect(url, **kwargs):
        captured_kwargs["url"] = url
        captured_kwargs["kwargs"] = kwargs
        return _FakeConnection(fake_websocket)

    monkeypatch.setattr(websockets, "connect", fake_connect)

    client = SparkLLMClient(
        Settings(
            SPARK_APP_ID="app12345",
            SPARK_API_KEY="key12345",
            SPARK_API_SECRET="secret12345",
        )
    )
    response = asyncio.run(
        client.generate([LLMMessage(role="user", content="请只回复：测试成功")])
    )

    assert response.content == "测试成功"
    assert captured_kwargs["kwargs"]["ping_interval"] is None
    assert captured_kwargs["kwargs"]["ping_timeout"] is None
    assert fake_websocket.sent_messages
