"""FastAPI dependencies."""

from __future__ import annotations

import hmac
import re
from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, Header, Request

from decisense.api.context import AppContext
from decisense.common.errors import AuthenticationError

VISITOR_ID = re.compile(r"[A-Za-z0-9-]{8,64}")


def get_context(request: Request) -> AppContext:
    ctx: AppContext = request.app.state.ctx
    return ctx


Context = Annotated[AppContext, Depends(get_context)]


def get_principal(
    ctx: Context,
    x_api_key: Annotated[str | None, Header()] = None,
    x_decisense_visitor: Annotated[str | None, Header()] = None,
) -> str:
    """Resolve the identity of the caller.

    This is the single seam for authentication. Without an API key configured, access
    is anonymous. With one, the caller must present it; the web app is the only holder
    and names the browser it acts for in `X-DeciSense-Visitor`, so each visitor gets a
    private workspace (every repository query filters on the returned principal). An
    OAuth/JWT verifier returning a user id could replace this function unchanged.
    """
    expected = ctx.settings.api_key.get_secret_value()
    if not expected:
        return "anonymous"
    if x_api_key is None or not hmac.compare_digest(x_api_key.encode(), expected.encode()):
        raise AuthenticationError("A valid X-API-Key header is required.")
    if x_decisense_visitor and VISITOR_ID.fullmatch(x_decisense_visitor):
        return f"visitor:{x_decisense_visitor}"
    return "default"


Principal = Annotated[str, Depends(get_principal)]


def _client(request: Request, principal: str, forwarded: str | None) -> str:
    # Behind the web app every request comes from its server, so the browser's address
    # travels in a header; it is trusted only from a caller that presented the API key.
    if principal != "anonymous" and forwarded:
        return forwarded[:64]
    return request.client.host if request.client else "unknown"


def _limit(kind: str) -> Callable[..., None]:
    def check(
        request: Request,
        ctx: Context,
        principal: Principal,
        x_decisense_client_ip: Annotated[str | None, Header()] = None,
    ) -> None:
        ctx.rate_limits[kind].hit(_client(request, principal, x_decisense_client_ip))

    return check


AnalysisLimit = Depends(_limit("analyses"))
DatasetLimit = Depends(_limit("datasets"))
