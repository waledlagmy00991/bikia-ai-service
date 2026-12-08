import hmac

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import AI_SERVICE_API_KEY


_bearer = HTTPBearer(auto_error=False)


def require_api_key(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> None:
    if not AI_SERVICE_API_KEY:
        raise HTTPException(status_code=503, detail="AI service API key is not configured")
    if credentials is None or not hmac.compare_digest(
        credentials.credentials,
        AI_SERVICE_API_KEY,
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
