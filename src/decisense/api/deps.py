"""FastAPI dependencies."""

from __future__ import annotations

import hmac
from typing import Annotated

from fastapi import Depends, Header, Request

from decisense.api.context import AppContext
from decisense.common.errors import AuthenticationError


def get_context(request: Request) -> AppContext:
    ctx: AppContext = request.app.state.ctx
    return ctx


Context = Annotated[AppContext, Depends(get_context)]


def get_principal(
    ctx: Context,
    x_api_key: Annotated[str | None, Header()] = None,
) -> str:
    """Resolve the identity of the caller.

    This is the single seam for authentication. The MVP supports anonymous
    access (default) or one static API key. Replacing this function with an
    OAuth/JWT verifier that returns a user id gives per-user isolation, because
    every repository query already filters on the returned principal.
    """
    expected = ctx.settings.api_key.get_secret_value()
    if not expected:
        return "anonymous"
    if x_api_key is None or not hmac.compare_digest(x_api_key.encode(), expected.encode()):
        raise AuthenticationError("A valid X-API-Key header is required.")
    return "default"


Principal = Annotated[str, Depends(get_principal)]
