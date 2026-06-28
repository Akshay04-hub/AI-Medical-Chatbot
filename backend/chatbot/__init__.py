"""
chatbot/__init__.py — Chatbot Package
=======================================
This package will house the conversational logic in Module 4:

    chatbot/
    ├── __init__.py              ← This file
    ├── chatbot_service.py       ← Orchestrates intent → NLP → ML → response
    ├── session_manager.py       ← Persists multi-turn conversation sessions
    ├── intent_classifier.py     ← Maps user input to intent (symptom/qa/drug)
    └── response_builder.py      ← Formats ML & NLP outputs into chat messages

Planned route prefix: /api/v1/chatbot
"""
