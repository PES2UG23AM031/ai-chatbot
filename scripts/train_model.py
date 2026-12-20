import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.database import init_db
from app.faq_service import refresh_faq_table
from app.model_service import train_model


def main() -> None:
    metrics = train_model()
    init_db()
    refresh_faq_table()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
