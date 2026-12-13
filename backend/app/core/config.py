"""Environment-driven application configuration."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed backend settings loaded from environment variables or root .env."""

    app_name: str = "SolarGuard AI"
    app_env: str = "development"
    app_version: str = "0.7.0"
    app_edition: str | None = None

    backend_host: str = "127.0.0.1"
    backend_port: int = 8000

    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    artifact_root: Path = Path(__file__).resolve().parents[3]
    artifact_profile: str = "local"
    frontend_dist: Path | None = None
    max_request_body_bytes: int = Field(default=1_048_576, ge=1024, le=10_485_760)

    @field_validator("artifact_root")
    @classmethod
    def absolute_artifact_root(cls, value: Path) -> Path:
        if not value.is_absolute():
            raise ValueError("ARTIFACT_ROOT must be an absolute path")
        return value

    @field_validator("frontend_dist")
    @classmethod
    def absolute_frontend_dist(cls, value: Path | None) -> Path | None:
        if value is not None and not value.is_absolute():
            raise ValueError("FRONTEND_DIST must be an absolute path")
        return value

    @field_validator("artifact_profile")
    @classmethod
    def valid_artifact_profile(cls, value: str) -> str:
        if value not in ("local", "deployment", "demo"):
            raise ValueError("ARTIFACT_PROFILE must be local, deployment, or demo")
        return value

    @model_validator(mode="after")
    def edition_matches_artifacts(self) -> "Settings":
        if self.app_edition is not None and (
            self.app_edition not in ("academic", "public_demo")
            or (self.app_edition == "public_demo") != (self.artifact_profile == "demo")
        ):
            raise ValueError("APP_EDITION must match the artifact profile")
        return self

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[3] / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origins_list(self) -> list[str]:
        """Return parsed non-empty CORS origin URLs."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
