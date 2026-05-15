"""Minimal Spark handshake probe for local diagnostics."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import hmac
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from time import mktime
from typing import Optional
from urllib.parse import urlencode, urlparse
from wsgiref.handlers import format_date_time

import websockets

from app.config import Settings


@dataclass(frozen=True)
class ProbeVariant:
    label: str
    add_spaces_after_commas: bool = True
    use_utc_now: bool = False


def build_authenticated_url(
    settings: Settings,
    secret_key: bytes,
    variant: ProbeVariant,
) -> str:
    parsed = urlparse(settings.spark_api_base)
    host = parsed.netloc
    path = parsed.path
    if variant.use_utc_now:
        timestamp = datetime.now(timezone.utc).timestamp()
        date = format_date_time(timestamp)
    else:
        date = format_date_time(mktime(datetime.now().timetuple()))

    signature_origin = "host: {0}\n".format(host)
    signature_origin += "date: {0}\n".format(date)
    signature_origin += "GET {0} HTTP/1.1".format(path)

    digest = hmac.new(
        secret_key,
        signature_origin.encode("utf-8"),
        digestmod=hashlib.sha256,
    ).digest()
    signature = base64.b64encode(digest).decode("utf-8")
    if variant.add_spaces_after_commas:
        authorization_origin = (
            'api_key="{0}", algorithm="hmac-sha256", headers="host date request-line", '
            'signature="{1}"'
        ).format(settings.spark_api_key, signature)
    else:
        authorization_origin = (
            'api_key="{0}",algorithm="hmac-sha256",headers="host date request-line",'
            'signature="{1}"'
        ).format(settings.spark_api_key, signature)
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
    return "{0}?{1}".format(settings.spark_api_base, query)


async def probe_once(
    settings: Settings,
    secret_key: bytes,
    variant: ProbeVariant,
) -> None:
    request_url = build_authenticated_url(settings, secret_key, variant)
    payload = {
        "header": {
            "app_id": settings.spark_app_id,
            "uid": settings.spark_uid,
        },
        "parameter": {
            "chat": {
                "domain": settings.spark_domain,
                "temperature": settings.spark_temperature,
                "max_tokens": 128,
            }
        },
        "payload": {
            "message": {
                "text": [
                    {"role": "system", "content": "你是测试助手。"},
                    {"role": "user", "content": "请只回复：测试成功"},
                ]
            }
        },
    }

    print("=== {0} ===".format(variant.label))
    try:
        async with websockets.connect(request_url) as websocket:
            await websocket.send(json.dumps(payload, ensure_ascii=False))
            frame = await websocket.recv()
            print("status=ok")
            print(str(frame)[:500])
    except Exception as exc:  # pragma: no cover - diagnostic path only
        print("status=error")
        print("error_type={0}".format(type(exc).__name__))
        print("error={0}".format(exc))
        response = getattr(exc, "response", None)
        body: Optional[bytes] = getattr(response, "body", None) if response else None
        if body:
            print("response_body={0}".format(body[:500]))


async def main_async(try_decoded_secret: bool) -> None:
    settings = Settings()
    variants = [
        ProbeVariant(label="raw-secret|spaces|local-now"),
        ProbeVariant(label="raw-secret|no-spaces|local-now", add_spaces_after_commas=False),
        ProbeVariant(label="raw-secret|spaces|utc-now", use_utc_now=True),
        ProbeVariant(
            label="raw-secret|no-spaces|utc-now",
            add_spaces_after_commas=False,
            use_utc_now=True,
        ),
    ]
    for variant in variants:
        await probe_once(
            settings,
            settings.spark_api_secret.encode("utf-8"),
            variant=variant,
        )

    if not try_decoded_secret:
        return

    try:
        decoded_secret = base64.b64decode(settings.spark_api_secret)
    except Exception as exc:  # pragma: no cover - diagnostic path only
        print("=== decoded-secret ===")
        print("status=skip")
        print("reason=decode_failed:{0}".format(exc))
        return

    decoded_variants = [
        ProbeVariant(label="decoded-secret|spaces|local-now"),
        ProbeVariant(
            label="decoded-secret|no-spaces|local-now",
            add_spaces_after_commas=False,
        ),
    ]
    for variant in decoded_variants:
        await probe_once(settings, decoded_secret, variant=variant)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Probe Spark handshake status.")
    parser.add_argument(
        "--no-decoded-secret",
        action="store_true",
        help="Only test the raw SPARK_API_SECRET value.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    asyncio.run(main_async(try_decoded_secret=not args.no_decoded_secret))


if __name__ == "__main__":
    main()
