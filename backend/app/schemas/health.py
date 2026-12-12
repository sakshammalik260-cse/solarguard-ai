"""Health endpoint response schema."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Response model for the v1 health check endpoint."""

    status: Literal["ok"] = Field(description="Service availability indicator.")
    service: str = Field(description="Application service name.")
    version: str = Field(description="Current backend API version.")
    environment: str = Field(description="Runtime environment name.")
    timestamp_utc: datetime = Field(description="Current server timestamp in UTC.")
