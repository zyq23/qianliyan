"""Spark WebSocket client.

Implementation based on the official iFlytek Spark WebSocket documentation:
- WebSocket chat request/response format
- URL authentication with host/date/request-line HMAC-SHA256 signing
"""

import base64
import hashlib
import hmac
import json
from datetime import datetime
from time import mktime
from urllib.parse import urlencode, urlparse
from wsgiref.handlers import format_date_time

import websockets
from websockets.exceptions import InvalidStatus

from app.config import Settings
from app.llm.base import BaseLLMClient, LLMMessage, LLMResponse


class SparkLLMClient(BaseLLMClient):
    """Minimal Spark chat client using WebSocket transport."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def generate(self, messages):
        request_url = self._build_authenticated_url()
        payload = self._build_payload(messages)

        final_content = []
        raw_chunks = []

        try:
            async with websockets.connect(
                request_url,
                ping_interval=None,
                ping_timeout=None,
            ) as websocket:
                await websocket.send(json.dumps(payload))

                while True:
                    frame = await websocket.recv()
                    data = json.loads(frame)
                    raw_chunks.append(data)

                    header = data.get("header", {})
                    code = header.get("code", 0)
                    if code != 0:
                        raise RuntimeError(
                            "Spark request failed with code {0}: {1}".format(
                                code, header.get("message", "")
                            )
                        )

                    payload = data.get("payload", {})
                    choices = payload.get("choices", {})
                    text_items = choices.get("text", [])
                    for item in text_items:
                        final_content.append(item.get("content", ""))

                    if header.get("status") == 2 or choices.get("status") == 2:
                        break
        except InvalidStatus as exc:
            raise RuntimeError(self._format_handshake_error(exc)) from exc

        return LLMResponse(
            content="".join(final_content).strip(),
            raw={"chunks": raw_chunks},
        )

    def _build_authenticated_url(self) -> str:
        parsed = urlparse(self.settings.spark_api_base)
        host = parsed.netloc
        path = parsed.path
        date = format_date_time(mktime(datetime.now().timetuple()))

        signature_origin = "host: {0}\n".format(host)
        signature_origin += "date: {0}\n".format(date)
        signature_origin += "GET {0} HTTP/1.1".format(path)

        digest = hmac.new(
            self.settings.spark_api_secret.encode("utf-8"),
            signature_origin.encode("utf-8"),
            digestmod=hashlib.sha256,
        ).digest()
        signature = base64.b64encode(digest).decode("utf-8")
        authorization_origin = (
            'api_key="{0}", algorithm="hmac-sha256", headers="host date request-line", '
            'signature="{1}"'
        ).format(self.settings.spark_api_key, signature)
        authorization = base64.b64encode(
            authorization_origin.encode("utf-8")
        ).decode("utf-8")

        query = urlencode(
            {
                "authorization": authorization,
                "date": date,
                "host": host,
            }
        )
        return "{0}?{1}".format(self.settings.spark_api_base, query)

    def _build_payload(self, messages):
        return {
            "header": {
                "app_id": self.settings.spark_app_id,
                "uid": self.settings.spark_uid,
            },
            "parameter": {
                "chat": {
                    "domain": self.settings.spark_domain,
                    "temperature": self.settings.spark_temperature,
                    "max_tokens": self.settings.spark_max_tokens,
                }
            },
            "payload": {
                "message": {
                    "text": [message.model_dump() for message in messages],
                }
            },
        }

    def _format_handshake_error(self, exc: InvalidStatus) -> str:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        body = getattr(getattr(exc, "response", None), "body", b"")
        body_text = ""
        if isinstance(body, (bytes, bytearray)):
            body_text = bytes(body).decode("utf-8", errors="ignore").strip()
        elif body:
            body_text = str(body).strip()

        if status_code == 401 and "HMAC signature does not match" in body_text:
            return (
                "Spark authentication failed: HMAC signature does not match. "
                "Check whether SPARK_APP_ID / SPARK_API_KEY / SPARK_API_SECRET belong to the same app "
                "and whether SPARK_API_SECRET was copied correctly."
            )

        if status_code is not None:
            return "Spark handshake failed with HTTP {0}: {1}".format(
                status_code,
                body_text or str(exc),
            )

        return "Spark handshake failed: {0}".format(exc)
