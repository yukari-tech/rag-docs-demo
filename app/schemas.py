from pydantic import BaseModel


class AskRequest(BaseModel):
    question: str


class SourceChunk(BaseModel):
    title: str
    snippet: str
    score: float


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
