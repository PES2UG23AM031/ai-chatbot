from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets" / "external"


def main() -> None:
    DATASETS.mkdir(parents=True, exist_ok=True)
    print(
        "Optional public dataset download steps:\n"
        "1. Install Kaggle CLI: pip install kaggle\n"
        "2. Add kaggle.json API token to your user .kaggle directory.\n"
        "3. Run: kaggle datasets download -d bitext/bitext-gen-ai-chatbot-customer-support-dataset -p datasets/external --unzip\n"
        "4. Run: kaggle datasets download -d elvinagammed/chatbots-intent-recognition-dataset -p datasets/external --unzip\n"
        "5. Normalize columns to question,answer,intent,category before merging with college_faq_dataset.csv.\n"
        "The core project is fully functional with the included 500+ row college dataset."
    )


if __name__ == "__main__":
    main()
