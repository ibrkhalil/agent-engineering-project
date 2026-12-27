from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = None
    user_id: str = "demo-user"   # used by long-term memory


class ChatResponse(BaseModel):
    thread_id: str
    status: str = "done"           # "done" or "pending_approval"
    answer: str = ""
    approval: dict | None = None   # the actions a person must review, when pending


class ApprovalRequest(BaseModel):
    decision: Literal["approve", "edit", "reject"]
    args: dict | None = None       # the corrected arguments, for "edit"
    message: str | None = None     # the reason, for "reject"
