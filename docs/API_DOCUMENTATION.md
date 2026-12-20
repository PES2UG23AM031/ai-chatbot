# API Documentation

Base URL: `http://localhost:8000`

## `POST /chat`

Request:

```json
{"message":"How do I get my hall ticket?","session_id":"student-1"}
```

Response:

```json
{"response":"...","intent":"exam_query","confidence":0.91,"source":"intent_model","suggestions":["..."]}
```

## `GET /faq`

Query parameters: `q` optional search text, `limit` result count.

## `POST /feedback`

Request:

```json
{"session_id":"student-1","message":"...","response":"...","rating":5,"comment":"Helpful"}
```

## `POST /train`

Retrains the classifier, compares Logistic Regression, Naive Bayes, SVM, and Random Forest, and saves the best model.

## `POST /upload_dataset`

Multipart upload of CSV or JSON with required columns: `question`, `answer`, `intent`, `category`.

## `GET /stats`

Returns conversation, feedback, FAQ, and model metrics.
