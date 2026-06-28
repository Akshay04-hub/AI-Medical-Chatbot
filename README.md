# AI-Powered Medical Chatbot using BioBERT for Disease Prediction and Healthcare Recommendation

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Backend-000000?logo=flask&logoColor=white)
![React](https://img.shields.io/badge/React-Frontend-61DAFB?logo=react&logoColor=0b1021)
![MongoDB](https://img.shields.io/badge/MongoDB-Database-47A248?logo=mongodb&logoColor=white)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface&logoColor=black)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

An end-to-end AI-powered healthcare chatbot that understands natural language symptom descriptions, predicts possible diseases, recommends medicines for minor conditions, suggests specialist consultation for severe conditions, stores patient chat history, and answers general medical questions.

> [!IMPORTANT]
> This project is for educational and preliminary guidance purposes only. It is **not** a substitute for licensed medical advice, diagnosis, or treatment. Users should consult qualified healthcare professionals.

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Tech Stack](#tech-stack)
- [Datasets](#datasets)
- [Main Features](#main-features)
- [System Workflow](#system-workflow)
- [Suggested Project Structure](#suggested-project-structure)
- [Installation and Setup](#installation-and-setup)
- [API and Security Notes](#api-and-security-notes)
- [Future Enhancements](#future-enhancements)
- [License](#license)

## Project Overview

This chatbot combines NLP + ML + web development to deliver a practical healthcare assistant:

- Extracts medically relevant symptoms from user text using **BioBERT/Transformers**.
- Predicts likely diseases from extracted symptoms using ML classifiers.
- Applies confidence and severity logic to provide safer recommendations.
- Suggests medicines for minor conditions and specialist doctors for severe cases.
- Supports optional **Ayurvedic** and **Homeopathic** guidance.
- Stores user chat history and responses in MongoDB.
- Provides medical FAQ responses from a healthcare Q&A dataset.

## Objectives

- Build an intelligent medical chatbot.
- Use BioBERT for medical symptom extraction from user text.
- Predict diseases using Machine Learning.
- Recommend medicines for minor diseases.
- Recommend specialist doctors for severe diseases.
- Store chat history.
- Provide optional Ayurvedic and Homeopathic suggestions.
- Answer general medical FAQs.
- Build a secure authentication system.

## Tech Stack

| Layer | Technologies |
|---|---|
| Frontend | React.js, HTML, CSS, JavaScript |
| Backend | Python, Flask |
| Machine Learning | Scikit-learn, Random Forest, XGBoost (optional) |
| NLP | BioBERT, Transformers, spaCy |
| Database | MongoDB |
| Authentication | JWT, bcrypt |

## Datasets

The project uses the following datasets:

1. **Disease Symptom Description Dataset**
2. **Symptom2Disease Dataset**
3. **Medical QA Dataset**
4. **Drug Review Dataset**

Current workspace dataset folders:

- `dataset/disease_prediction/`
- `dataset/drug_review/`
- `dataset/medical_qa/`
- `dataset/symptom2Disease/`

## Main Features

### Core Functionalities

- User Registration
- Login
- JWT Authentication
- Chat Interface
- BioBERT-based Symptom Extraction
- Disease Prediction
- Confidence Threshold (80%)
- Severity Classification
- Medicine Recommendation
- Doctor Recommendation
- Ayurvedic Recommendation
- Homeopathic Recommendation
- Medical FAQ
- Chat History
- MongoDB Storage

### Feature Summary Table

| Feature | Description |
|---|---|
| Authentication | Secure signup/login with JWT + bcrypt password hashing |
| Symptom NLP | BioBERT/Transformers extracts symptoms from free-text input |
| Disease Prediction | ML model predicts disease from symptom vector |
| Confidence Guardrail | Recommendation flow gated by confidence threshold (>= 80%) |
| Severity Engine | Classifies disease as minor/severe to choose safe next step |
| Recommendation System | Medicines for minor cases, specialist referral for severe cases |
| Alternative Suggestions | Optional Ayurvedic/Homeopathic suggestions |
| Medical FAQ | Answers common healthcare questions from QA dataset |
| History & Analytics | Stores chats and predictions for longitudinal tracking |

## System Workflow

```text
User Login
	|
Enter Symptoms
	|
BioBERT Extracts Symptoms
	|
ML Model Predicts Disease
	|
Confidence Score Computation
	|
If confidence >= 80%
	|
Severity Detection
  / \
 /   \
Minor  Severe
  |      |
Medicine  Specialist Doctor
Recommendation Recommendation
		\   /
Optional Ayurveda/Homeopathy
			 |
Store Chat History in MongoDB
```

## Suggested Project Structure

```text
MEDICAL CHATBOT/
|-- README.md
|-- backend/
|   |-- app.py
|   |-- config.py
|   |-- requirements.txt
|   |-- .env.example
|   |-- routes/
|   |   |-- auth_routes.py
|   |   |-- chat_routes.py
|   |   |-- recommendation_routes.py
|   |   `-- faq_routes.py
|   |-- controllers/
|   |   |-- auth_controller.py
|   |   |-- chat_controller.py
|   |   `-- recommendation_controller.py
|   |-- services/
|   |   |-- symptom_extraction_service.py
|   |   |-- disease_prediction_service.py
|   |   |-- medicine_recommendation_service.py
|   |   |-- doctor_recommendation_service.py
|   |   `-- faq_service.py
|   |-- models/
|   |   |-- user_model.py
|   |   |-- chat_history_model.py
|   |   `-- prediction_model.py
|   |-- ml/
|   |   |-- train_disease_model.py
|   |   |-- inference.py
|   |   `-- preprocess.py
|   `-- utils/
|       |-- jwt_utils.py
|       |-- password_utils.py
|       `-- logger.py
|-- frontend/
|   |-- package.json
|   |-- public/
|   |   `-- index.html
|   `-- src/
|       |-- main.jsx
|       |-- App.jsx
|       |-- api/
|       |   `-- client.js
|       |-- pages/
|       |   |-- Login.jsx
|       |   |-- Register.jsx
|       |   `-- Chat.jsx
|       |-- components/
|       |   |-- ChatWindow.jsx
|       |   |-- MessageBubble.jsx
|       |   `-- Navbar.jsx
|       `-- styles/
|           `-- app.css
|-- dataset/
|   |-- disease_prediction/
|   |   |-- dataset.csv
|   |   |-- symptom_Description.csv
|   |   |-- symptom_precaution.csv
|   |   `-- Symptom-severity.csv
|   |-- drug_review/
|   |   |-- drugsComTrain_raw.csv
|   |   `-- drugsComTest_raw.csv
|   |-- medical_qa/
|   |   `-- train.csv
|   `-- symptom2Disease/
|       `-- Symptom2Disease.csv
|-- models/
|   |-- disease_classifier.pkl
|   |-- symptom_vectorizer.pkl
|   `-- label_encoder.pkl
`-- docs/
	 |-- architecture.md
	 |-- api-spec.md
	 `-- model-evaluation.md
```

## Installation and Setup

### 1. Prerequisites

Install the following:

- Python 3.10+
- Node.js 18+ and npm
- MongoDB Community Edition (or MongoDB Atlas)
- Git

### 2. Clone the Project

```bash
git clone <your-repository-url>
cd "MEDICAL CHATBOT"
```

### 3. Backend Setup (Flask + ML)

```bash
cd backend
python -m venv venv
```

Activate virtual environment:

```bash
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# Windows (CMD)
venv\Scripts\activate.bat

# macOS/Linux
source venv/bin/activate
```

Install Python dependencies:

```bash
pip install --upgrade pip
pip install flask flask-cors pymongo python-dotenv pyjwt bcrypt
pip install scikit-learn xgboost pandas numpy joblib
pip install transformers torch spacy
```

If you maintain a dependency file:

```bash
pip freeze > requirements.txt
pip install -r requirements.txt
```

Run backend server:

```bash
python app.py
```

### 4. Frontend Setup (React)

```bash
cd ../frontend
npm install
npm run dev
```

If using Create React App instead of Vite:

```bash
npm start
```

### 5. MongoDB Setup

Option A: Local MongoDB

```bash
# Start MongoDB service (example)
mongod
```

Option B: MongoDB Atlas

- Create a cluster on MongoDB Atlas.
- Add database user and IP whitelist.
- Copy connection URI.

Create `.env` in `backend/`:

```env
FLASK_ENV=development
PORT=5000
MONGO_URI=mongodb://localhost:27017/medical_chatbot
JWT_SECRET=your_super_secret_key
JWT_EXPIRES_IN=1d
```

## API and Security Notes

- Use `bcrypt` for password hashing.
- Use short-lived JWT access tokens and secure secret management.
- Validate/sanitize user input at API boundaries.
- Add rate-limiting for chat/prediction endpoints.
- Log model confidence and fallback to safe messaging when confidence is low.
- Show clear disclaimer prompts before presenting recommendations.

## Future Enhancements

- Voice-enabled chatbot with speech-to-text and text-to-speech. 🎙️
- Multilingual medical conversation support. 🌐
- Image-assisted diagnosis support (e.g., skin conditions) with computer vision. 🩺
- Wearable device integration (heart rate, SpO2, activity insights). ⌚
- Personalized risk scoring using longitudinal patient history.
- Retrieval-augmented medical QA with trusted clinical sources.
- Continuous learning pipeline with clinician-in-the-loop review.
- Cloud deployment (Docker + Kubernetes + CI/CD + monitoring). ☁️
- Explainable AI dashboard for prediction transparency.
- Role-based access for doctors, admins, and patients.

## License

This project is licensed under the **MIT License**.

---

Built as a final-year AI internship project focused on practical healthcare assistance, responsible AI usage, and deployable full-stack ML architecture.
