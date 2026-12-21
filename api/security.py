from secrets import compare_digest

from fastapi import Depends, HTTPException, Request
from fastapi.security import APIKeyHeader


api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False
)


def require_api_key(
    request: Request,
    api_key: str | None = Depends(api_key_header)
):

    expected_key = request.app.state.api_key

    if api_key is None or not compare_digest(
        api_key.encode("utf-8"),
        expected_key.encode("utf-8")
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key"
        )