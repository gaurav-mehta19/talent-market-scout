from typing import Any

from pydantic import BaseModel, Field


class StartRunRequest(BaseModel):
    request: str = Field(min_length=2, max_length=500)
    user_id: str = Field(default="default", min_length=1, max_length=64, pattern=r"^[\w.@-]+$")
    require_plan_approval: bool = True


class ResumeRunRequest(BaseModel):
    response: Any = None


class ErrorResponse(BaseModel):
    detail: str
