from pydantic import BaseModel, Field
from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4
sources: list[dict] = Field(default_factory=list)
document_id: str | None = None
latency: float | None = None


def current_time():
    return datetime.now(timezone.utc)


class Message(BaseModel):

    id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    role: Literal["user", "assistant"]
    content: str

    created_at: datetime = Field(
        default_factory=current_time
    )


class Conversation(BaseModel):

    id: str = Field(
        default_factory=lambda: str(uuid4()),
        alias="_id"
    )

    title: str = "New Conversation"

    created_at: datetime = Field(
        default_factory=current_time
    )

    updated_at: datetime = Field(
        default_factory=current_time
    )

    messages: list[Message] = Field(
        default_factory=list
    )


class ConversationCreate(BaseModel):
    title: str = Field(
        default="New Conversation",
        min_length=1,
        max_length=100
    )


class ConversationRename(BaseModel):
    title: str = Field(min_length=1, max_length=100)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)