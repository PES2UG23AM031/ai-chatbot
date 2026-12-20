from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATASETS_DIR = BASE_DIR / "datasets"
MODELS_DIR = BASE_DIR / "models"
DB_PATH = BASE_DIR / "data" / "chatbot.db"
MODEL_PATH = MODELS_DIR / "best_model.pkl"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"
METRICS_PATH = MODELS_DIR / "training_metadata.json"
FAQ_CSV_PATH = DATASETS_DIR / "college_faq.csv"
FAQ_JSON_PATH = DATASETS_DIR / "college_faq.json"

CONFIDENCE_THRESHOLD = 0.42
SIMILARITY_THRESHOLD = 0.28
