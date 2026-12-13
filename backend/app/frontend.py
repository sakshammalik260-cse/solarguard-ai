"""Serve the compiled React application on the API origin in production."""

from pathlib import Path

from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException


class FrontendFiles(StaticFiles):
    """Return the SPA shell for browser routes while preserving API 404 JSON."""

    def __init__(self, directory: Path) -> None:
        super().__init__(directory=str(directory), html=True)
        self.index = directory / "index.html"

    async def get_response(self, path: str, scope: dict):
        normalized = path.lstrip("/")
        request_path = scope.get("path", "").lstrip("/")
        if request_path == "api" or request_path.startswith("api/"):
            return JSONResponse(
                {
                    "error": {"code": "NOT_FOUND", "message": "API route not found", "details": {}},
                    "request_id": scope.get("state", {}).get("request_id", ""),
                },
                status_code=404,
            )
        try:
            return await super().get_response(path, scope)
        except HTTPException as exc:
            if exc.status_code != 404:
                raise
        if "." not in normalized:
            return FileResponse(self.index)
        raise HTTPException(status_code=404)
