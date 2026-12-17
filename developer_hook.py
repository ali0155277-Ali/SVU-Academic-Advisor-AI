"""Auto-hook: answers "who developed you?" with the developer card, before the LLM is called.

Pure ASGI middleware (no dependency on your route names or body shape):
  * serves /assets/developer.jpg and GET /developer (the card as a page)
  * on any POST with a JSON body, looks for the user's text (message/question/query/...)
    and, only if it is a "who built you" question, replies directly with the card.
  * every other request is passed through untouched (body is replayed).
"""
import json
import os
from pathlib import Path

from developer_profile import detect_lang, developer_reply, is_developer_question

HERE = Path(__file__).resolve().parent
PHOTO = HERE / "assets" / "developer.jpg"
PHOTO_URL = os.getenv("DEV_PHOTO_URL", "/assets/developer.jpg")
_KEYS = ("message", "question", "query", "text", "prompt", "input", "content", "q", "user_message", "msg")


def _extract_text(obj):
    if isinstance(obj, dict):
        for k in _KEYS:
            if isinstance(obj.get(k), str):
                return obj[k]
        msgs = obj.get("messages") or obj.get("history")
        if isinstance(msgs, list) and msgs and isinstance(msgs[-1], dict):
            c = msgs[-1].get("content")
            if isinstance(c, str):
                return c
        for v in obj.values():
            if isinstance(v, dict):
                r = _extract_text(v)
                if r:
                    return r
    return None


async def _send(send, status, ctype, body: bytes):
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", ctype.encode()), (b"content-length", str(len(body)).encode()),
                            (b"cache-control", b"no-cache")]})
    await send({"type": "http.response.body", "body": body})


class DeveloperCardMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path, method = scope.get("path", ""), scope.get("method", "")

        if method == "GET" and path == "/assets/developer.jpg" and PHOTO.exists():
            return await _send(send, 200, "image/jpeg", PHOTO.read_bytes())
        if method == "GET" and path in ("/developer", "/developer/en"):
            lang = "en" if path.endswith("/en") else "ar"
            page = ("<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
                    "<body style='margin:0;display:flex;justify-content:center;padding:24px;background:#0b1224'>"
                    + developer_reply(lang, "html", PHOTO_URL) + "</body>")
            return await _send(send, 200, "text/html; charset=utf-8", page.encode())

        if method != "POST":
            return await self.app(scope, receive, send)

        chunks, more = [], True
        while more:
            m = await receive()
            if m["type"] == "http.disconnect":
                return
            chunks.append(m.get("body", b""))
            more = m.get("more_body", False)
        body = b"".join(chunks)

        text = None
        try:
            text = _extract_text(json.loads(body)) if body[:1] in (b"{",) else None
        except Exception:
            text = None

        if text and is_developer_question(text):
            lang = detect_lang(text)
            card = developer_reply(lang, "markdown", PHOTO_URL)       # plain text / "copy answer" / fallback
            card_html = developer_reply(lang, "html", PHOTO_URL)      # the clickable card (used by the patched UI)
            payload = {k: card for k in ("answer", "reply", "response", "message", "text", "output", "content")}
            payload.update(html=card_html, sources=[], citations=[], trace=[], developer_card=True)
            accept = dict(scope.get("headers", [])).get(b"accept", b"").decode()
            if "stream" in path or "text/event-stream" in accept:
                # same wire format as the app: SSE, cumulative "text", then a final "done" event
                data = ("data: " + json.dumps({"text": card, "html": card_html, "developer_card": True}, ensure_ascii=False) + "\n\n"
                        + "data: " + json.dumps({"done": True}, ensure_ascii=False) + "\n\n")
                return await _send(send, 200, "text/event-stream; charset=utf-8", data.encode())
            return await _send(send, 200, "application/json; charset=utf-8",
                               json.dumps(payload, ensure_ascii=False).encode())

        sent = False

        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        return await self.app(scope, replay, send)


def install(app):
    """Call once after `app = FastAPI(...)` and after your routes are defined (before the server starts)."""
    app.add_middleware(DeveloperCardMiddleware)
    return app
