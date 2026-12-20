# Architecture

The system is split into deployable frontend and backend services.

- Frontend: React + Vite + TypeScript + Tailwind CSS
- Backend: FastAPI REST API
- ML: Scikit-learn TF-IDF pipeline with intent classification
- Database: SQLite for conversation history, feedback, and FAQ rows
- Deployment: Dockerfiles and docker-compose

Request flow:

1. User submits text or browser voice transcript.
2. Backend preprocesses the text and predicts an intent.
3. If confidence is high, the mapped FAQ response is returned.
4. If confidence is low, cosine similarity over FAQ vectors selects the closest answer.
5. Conversation and optional feedback are saved to SQLite.
6. Admins can upload datasets and retrain the model through API/UI controls.
