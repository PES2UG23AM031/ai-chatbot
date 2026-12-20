# Final Report: AI Student Query Chatbot

## Objective

The project implements an AI-powered student query chatbot for a college or university helpdesk. It answers common academic and administrative questions using NLP-based intent classification, FAQ response mapping, semantic fallback, and a deployable web interface.

## Technology Stack

- React, Vite, TypeScript, Tailwind CSS
- Python, FastAPI
- SQLite
- Pandas, NLTK, Scikit-learn, Joblib
- TF-IDF, Logistic Regression, Naive Bayes, SVM, Random Forest
- Docker and docker-compose

## Implemented Modules

- Dataset generator with 500+ college FAQ Q&A pairs in CSV and JSON
- NLP preprocessing with cleaning, tokenization, stopword removal, and lemmatization
- Model training script that compares four classifiers and saves the best model
- REST APIs for chat, FAQ search, feedback, training, dataset upload, and stats
- SQLite persistence for conversations, feedback, and FAQ entries
- Responsive chatbot UI with voice input, speech output, dark/light mode, suggestions, feedback, and admin dashboard
- Deployment-ready Docker configuration

## Dataset Coverage

The custom dataset covers admissions, courses, fees, scholarships, hostel, transport, placements, internships, attendance, exams, library, faculty, events, certificates, campus rules, and contacts.

## Result

The trained model is saved under `models/`. Runtime confidence scores are returned with each answer, and low-confidence predictions use semantic FAQ similarity as a fallback.

## Future Enhancements

- Add authentication for admin endpoints
- Integrate live ERP/student portal data
- Add multilingual support
- Add analytics dashboards for unresolved queries
