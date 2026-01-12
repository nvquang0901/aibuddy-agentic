"""Base models for AI Buddy."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel as PydanticBaseModel, ConfigDict


class BaseModel(PydanticBaseModel):
    """Base model with common configuration."""

    model_config = ConfigDict(
        populate_by_name=True,
        use_enum_values=True,
        arbitrary_types_allowed=True,
    )


class TimestampedModel(BaseModel):
    """Model with timestamp fields."""

    created_at: datetime = datetime.utcnow()
    updated_at: datetime | None = None


class ResponseModel(BaseModel):
    """Standard API response model."""

    success: bool = True
    data: Any = None
    error: str | None = None
