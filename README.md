# AI Student Query Chatbot

![React](https://img.shields.io/badge/React-18_TypeScript-61DAFB?logo=react&logoColor=0f172a)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Linear_SVM-F7931E?logo=scikitlearn&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

Full-stack AI-powered student/customer helpdesk chatbot combining a **React + TypeScript + Vite + Tailwind** frontend with a **FastAPI** backend, **SQLite** conversation storage, **TF-IDF + Linear SVM** intent routing, semantic FAQ fallback, and Docker Compose deployment.

## Model Performance

Evaluated on a stratified 80/20 split of **773 support queries across 73 intents** (618 train / 155 test). See [`reports/model_training_report.md`](reports/model_training_report.md) for the full classification report and plots.

| Model | Vectorizer | Accuracy | Precision | Recall | F1 Score |
| --- | --- | :---: | :---: | :---: | :---: |
| **Linear SVM (selected)** | Unigram `(1, 1)` | **0.9871** | **0.9914** | **0.9871** | **0.9862** |
| Random Forest | Unigram `(1, 1)` | 0.9871 | 0.9914 | 0.9871 | 0.9862 |
| Logistic Regression | Unigram `(1, 1)` | 0.9806 | 0.9866 | 0.9806 | 0.9792 |
| Multinomial Naive Bayes | Unigram `(1, 1)` | 0.9419 | 0.9312 | 0.9419 | 0.9295 |

## Key Features

- **NLP Pipeline** — Lowercasing, cleanup, NLTK tokenization, stopword removal, WordNet lemmatization, and persisted TF-IDF vectorizer + label encoder.
- **Confidence Scoring & Fallback** — Semantic-similarity FAQ fallback and searchable FAQ directory.
- **Persistence & Retraining** — Conversation history and feedback stored in SQLite; supports dataset upload and live retraining via API.
- **Responsive UI** — Dark/light mode React chatbot interface with browser voice input and speech output.
- **Containerized & Tested** — `docker-compose.yml` for one-command startup plus automated FastAPI `pytest` test suite.

## Project Structure

```text
ai-student-query-chatbot/
├── backend/              # FastAPI service, schemas, SQLite DB & ML pipeline
├── frontend/             # React 18 + TypeScript + Vite + Tailwind UI
├── datasets/             # Canonical 773-question, 73-intent dataset
├── models/               # Serialized model, TF-IDF vectorizer & metadata
├── reports/              # Metrics, confusion matrix & comparison plots
├── scripts/              # Dataset generation & model training scripts
├── tests/test_api.py     # API reliability tests
└── docker-compose.yml
```

## Quick Start

### With Docker

```bash
docker compose up --build
```

- Frontend: `http://localhost:5173`
- Backend API: `http://localhost:8000`

### Local Development

```bash
# Backend
python -m venv .venv
source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000

# Frontend (new terminal)
cd frontend
npm install
npm run dev
```

### Run Tests & Retrain

```bash
pytest tests
python scripts/train_model.py
```
