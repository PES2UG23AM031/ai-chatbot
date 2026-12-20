from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    session_id: str = Field(default="default", max_length=100)


class ChatResponse(BaseModel):
    response: str
    intent: str
    confidence: float
    source: str
    suggestions: list[str] = []


class FeedbackRequest(BaseModel):
    session_id: str = Field(default="default", max_length=100)
    message: str
    response: str
    rating: int = Field(..., ge=1, le=5)
    comment: str | None = None


class TrainResponse(BaseModel):
    best_model: str
    accuracy: float
    macro_f1: float
    compared_models: dict[str, dict[str, float]]
