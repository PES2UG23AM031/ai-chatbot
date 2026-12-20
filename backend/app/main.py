from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .config import CONFIDENCE_THRESHOLD, FAQ_CSV_PATH
from .database import init_db, save_conversation, save_feedback, stats
from .faq_service import FAQService, refresh_faq_table
from .model_service import IntentModelService, train_model
from .schemas import ChatRequest, ChatResponse, FeedbackRequest, TrainResponse

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    if FAQ_CSV_PATH.exists():
        refresh_faq_table(FAQ_CSV_PATH)
    yield


app = FastAPI(title="AI Student Query Chatbot API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model_service = IntentModelService()
faq_service = FAQService()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    try:
        intent, confidence = model_service.predict(payload.message)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    source = "intent_model"
    answer = faq_service.answer_for_intent(intent)
    if confidence < CONFIDENCE_THRESHOLD or not answer:
        fallback, similarity = faq_service.fallback_answer(payload.message)
        if fallback:
            answer = fallback
            confidence = round(max(confidence, similarity), 4)
            source = "semantic_similarity"
        else:
            answer = (
                "I could not match that confidently. Please contact the academic helpdesk at "
                "helpdesk@university.edu or call +91-80-1234-5678 for a verified answer."
            )
            intent = "fallback"
            source = "fallback"

    suggestions = [item["question"] for item in faq_service.search(payload.message, limit=3)]
    save_conversation(payload.session_id, payload.message, answer, intent, confidence, source)
    return ChatResponse(response=answer, intent=intent, confidence=confidence, source=source, suggestions=suggestions)


@app.get("/faq")
def faq(q: str = "", limit: int = 10) -> dict[str, object]:
    if q:
        return {"items": faq_service.search(q, limit=limit)}
    return {"items": faq_service.df.head(limit).to_dict(orient="records")}


@app.post("/feedback")
def feedback(payload: FeedbackRequest) -> dict[str, str]:
    save_feedback(payload.session_id, payload.message, payload.response, payload.rating, payload.comment)
    return {"status": "saved"}


@app.post("/train", response_model=TrainResponse)
def train() -> TrainResponse:
    metrics = train_model(FAQ_CSV_PATH)
    model_service.load()
    faq_service.load()
    refresh_faq_table(FAQ_CSV_PATH)
    return TrainResponse(**metrics)


@app.post("/upload_dataset")
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, object]:
    if not file.filename or not file.filename.lower().endswith((".csv", ".json")):
        raise HTTPException(status_code=400, detail="Upload a CSV or JSON dataset.")
    content = await file.read()
    with NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as temp:
        temp.write(content)
        temp_path = Path(temp.name)
    try:
        if file.filename.lower().endswith(".csv"):
            df = pd.read_csv(temp_path)
        else:
            df = pd.read_json(temp_path)
        required = {"question", "answer", "intent"}
        if not required.issubset(df.columns):
            raise HTTPException(status_code=400, detail=f"Dataset must include columns: {sorted(required)}")
        if "category" not in df.columns:
            df["category"] = df["intent"]
        df.to_csv(FAQ_CSV_PATH, index=False)
        df.to_json(FAQ_CSV_PATH.with_suffix(".json"), orient="records", indent=2)
        faq_service.load()
        count = refresh_faq_table(FAQ_CSV_PATH)
        return {"status": "uploaded", "rows": count}
    finally:
        temp_path.unlink(missing_ok=True)


@app.get("/stats")
def get_stats() -> dict[str, object]:
    return {**stats(), "model": model_service.metrics}
