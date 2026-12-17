"""Host / Origin 検証ミドルウェア。DNS リバインディングとクロスサイトの単純リクエストからローカル API を守る。"""

from __future__ import annotations

import json

from starlette.types import ASGIApp, Receive, Scope, Send

LOOPBACK_NAMES = ("127.0.0.1", "localhost", "[::1]")
STATE_CHANGING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
# Starlette TestClient の既定 Host。外部ページが名乗らせられる名前ではないため常に許可する
TEST_HOST = "testserver"


def build_allowed_hosts(port: int, dev_origins: list[str] | None = None) -> frozenset[str]:
    """許可する Host ヘッダー値。自分自身は `<ループバック名>:<port>`、開発時は DEV_ORIGINS の host:port も足す。"""
    hosts = {f"{name}:{port}" for name in LOOPBACK_NAMES}
    hosts.add(TEST_HOST)
    for origin in dev_origins or []:
        hosts.add(origin.split("://", 1)[-1])
    return frozenset(hosts)


def build_allowed_origins(port: int, dev_origins: list[str] | None = None) -> frozenset[str]:
    """状態変更要求で許可する Origin。自分自身と開発時の DEV_ORIGINS。"""
    origins = {f"http://{name}:{port}" for name in LOOPBACK_NAMES}
    origins.add(f"http://{TEST_HOST}")
    origins.update(dev_origins or [])
    return frozenset(origins)


class HostOriginGuardMiddleware:
    """全ルート（SSE・静的配信を含む）に Host を、状態変更要求には Origin も検証する純 ASGI ミドルウェア。

    Origin 無しの要求（curl・テスト等の非ブラウザ）は通す。ブラウザは POST/PUT に必ず Origin を付けるため、
    クロスサイトの要求は Origin が許可外（"null" を含む）で拒否される。
    """

    def __init__(
        self, app: ASGIApp, allowed_hosts: frozenset[str], allowed_origins: frozenset[str]
    ) -> None:
        self.app = app
        self.allowed_hosts = allowed_hosts
        self.allowed_origins = allowed_origins

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}
        host = headers.get("host", "").lower()
        origin = headers.get("origin")
        reason: str | None = None
        if host not in self.allowed_hosts:
            reason = "invalid host"
        elif (
            origin is not None
            and (scope["type"] == "websocket" or scope["method"] in STATE_CHANGING_METHODS)
            and origin.lower() not in self.allowed_origins
        ):
            reason = "invalid origin"
        if reason is None:
            await self.app(scope, receive, send)
            return
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        body = json.dumps({"code": "FORBIDDEN", "message": reason}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 403,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
