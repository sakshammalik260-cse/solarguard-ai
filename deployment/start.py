"""Bounded production entrypoint for the single-origin demonstration."""

import os
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parent
if not (ROOT / "backend").is_dir():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))



def main() -> None:
    port = int(os.environ.get("PORT", "10000"))
    if not 1 <= port <= 65535:
        raise ValueError("PORT must be between 1 and 65535")
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",  # noqa: S104 - container platform requires this bind
        port=port,
        workers=1,
        log_level="info",
        access_log=False,
    )


if __name__ == "__main__":
    main()
