"""Webhook transport. Incremental UTF-8 and CR/LF decoding is done by HTTPX."""

import json
import os
import ssl

import certifi
import httpx


class WebhookError(RuntimeError):
    code = "n8n"


def extract(data):
    if isinstance(data, list):
        for item in data:
            yield from extract(item)
    elif isinstance(data, dict):
        if "error" in data or data.get("type") == "error":
            raise WebhookError()
        for key in ("output", "content", "text", "response", "message", "answer", "delta"):
            if isinstance(data.get(key), str):
                yield (
                    data[key],
                    key in ("output", "answer", "response") or data.get("type") in ("end", "final"),
                )
                return


async def records(response):
    mime = response.headers.get("content-type", "").lower()
    sse = "text/event-stream" in mime
    multi = "ndjson" in mime or "jsonl" in mime
    pending = []
    size = 0
    async for line in response.aiter_lines():
        size += len(line) + 1
        if size > 1_000_000:
            raise WebhookError()
        if line.startswith("data:"):
            sse = True
        if sse:
            if line.startswith("data:"):
                pending.append(line[5:].removeprefix(" "))
            elif not line and pending:
                yield "\n".join(pending), True
                pending = []
        elif line.strip():
            if multi:
                yield line, False
            else:
                pending.append(line)
    if pending:
        yield "\n".join(pending), sse


class N8NClient:
    def __init__(self, webhook_url="http://localhost:5678/webhook/voicebot", timeout=30, transport=None):
        self.webhook_url = webhook_url
        self.timeout = timeout
        self.transport = transport
        self.tls = ssl.create_default_context(cafile=os.getenv("VOICEBOT_CA") or certifi.where())

    async def stream_message(self, session_id, text):
        payload = {
            "session_id": session_id,
            "sessionId": session_id,
            "text": text,
            "chatInput": text,
            "message": text,
        }
        combined = ""
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout, transport=self.transport, verify=self.tls
            ) as client:
                async with client.stream("POST", self.webhook_url, json=payload) as response:
                    if not 200 <= response.status_code < 300:
                        raise WebhookError()
                    async for record, sse in records(response):
                        if record.strip() == "[DONE]":
                            break
                        # Raw SSE tokens such as "15" must stay strings, even if valid JSON.
                        if sse and not record.lstrip().startswith(("{", "[")):
                            data = {"delta": record}
                        else:
                            try:
                                data = json.loads(record)
                            except ValueError:
                                # Also accept multiple objects from servers missing the NDJSON header.
                                data = [json.loads(line) for line in record.splitlines() if line.strip()]
                        for value, final in extract(data):
                            if final and combined:
                                if not value.startswith(combined):
                                    continue
                                value = value[len(combined) :]
                            if value:
                                combined += value
                                yield value
        except (httpx.HTTPError, ValueError, TypeError):
            raise WebhookError() from None
        if not combined.strip():
            raise WebhookError()

    async def send_message(self, session_id, text):
        return "".join([part async for part in self.stream_message(session_id, text)]).strip()
