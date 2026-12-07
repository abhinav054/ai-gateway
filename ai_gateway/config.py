from __future__ import annotations

from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator


class ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Route(ConfigModel):
    name: str = Field(min_length=1)
    provider: Literal["openai", "anthropic", "groq", "openrouter", "together", "custom", "deploymate"] = "custom"
    api_key: str = Field(default="", repr=False)
    base_url: str = ""
    api_type: Literal["openai", "claude_messages"] = "openai"
    models: list[str] = Field(default_factory=list)

    @field_validator("models")
    @classmethod
    def valid_models(cls, value: list[str]) -> list[str]:
        if any(not pattern.strip() or pattern != pattern.strip() for pattern in value):
            raise ValueError("model patterns must be nonempty without surrounding whitespace")
        return value

    @field_validator("name")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("base_url")
    @classmethod
    def http_url(cls, value: str) -> str:
        if not value:
            return value
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("base_url must be an HTTP or HTTPS URL")
        return value.rstrip("/")

    @model_validator(mode="after")
    def validate_credentials(self) -> Route:
        if self.provider == "deploymate":
            if self.api_key or self.base_url:
                raise ValueError("deploymate routes do not accept credentials or a URL")
        elif not self.api_key.strip() or not self.base_url:
            raise ValueError("provider API key and base URL are required")
        return self


class Guardrail(ConfigModel):
    name: str = Field(min_length=1)
    type: Literal["token_usage_limit"] = "token_usage_limit"
    enabled: StrictBool = True
    config: dict

    @field_validator("config")
    @classmethod
    def token_limit(cls, value: dict) -> dict:
        limit = value.get("max_total_tokens")
        if type(limit) is not int or limit < 0:
            raise ValueError("max_total_tokens must be a non-negative integer")
        if "include_request_estimate" in value and type(value["include_request_estimate"]) is not bool:
            raise ValueError("include_request_estimate must be a boolean")
        return value


class RateLimiting(ConfigModel):
    enabled: StrictBool = True
    default_retry_after_seconds: float = Field(default=60, gt=0, allow_inf_nan=False)


class GatewayConfig(ConfigModel):
    key_api_enabled: StrictBool = False
    load_balancing_enabled: StrictBool = True
    session_aware: StrictBool = True
    default_route: str | None = None
    guardrails_enabled: StrictBool = True
    rate_limiting: RateLimiting = Field(default_factory=RateLimiting)


class Gateway(ConfigModel):
    id: str = Field(default_factory=lambda: "gw-" + uuid4().hex, min_length=1, pattern=r"^[a-zA-Z0-9_-]+$")
    name: str | None = None
    routes: list[Route] = Field(default_factory=list)
    guardrails: list[Guardrail] = Field(default_factory=list)
    config: GatewayConfig = Field(default_factory=GatewayConfig)

    @model_validator(mode="after")
    def validate_names(self) -> Gateway:
        names = [route.name for route in self.routes]
        if len(names) != len(set(names)):
            raise ValueError("route names must be unique within a gateway")
        if any("," in name or name != name.strip() for name in names):
            raise ValueError("route names cannot contain commas or surrounding whitespace")
        guardrails = [guardrail.name for guardrail in self.guardrails]
        if len(guardrails) != len(set(guardrails)):
            raise ValueError("guardrail names must be unique within a gateway")
        if self.config.default_route is not None and self.config.default_route not in names:
            raise ValueError("default_route must name a route in this gateway")
        return self

    def public_dict(self) -> dict:
        return self.model_dump(exclude={"routes": {"__all__": {"api_key"}}})
