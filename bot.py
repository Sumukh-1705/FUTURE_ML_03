"""Intent classification and replies for the support chatbot."""
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

THRESHOLD = 0.4
DATA = Path(__file__).with_name("customer_support.csv")

RESPONSES = {
    "greeting": "Hello! I can help with orders, refunds and passwords. What do you need?",
    "reset_password": "Click 'Forgot Password' on the login page and follow the emailed link. Check your spam folder too.",
    "shipping": "Shipping usually takes 3-5 business days. Send your order ID (for example ORD12345) to check it.",
    "refund": "Refunds are available within 30 days of purchase. Start one from the Returns Center with your order ID.",
    "contact": "You can reach our team at support@example.com (demo address).",
    "goodbye": "Happy to help. Have a great day!",
    "unknown": "I'm not sure I understood. Ask me about orders, refunds or passwords, or type 'contact support'.",
}


def build_model():
    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2)),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)),  # tolerates typos
    )
    return make_pipeline(features, LogisticRegression(C=10, max_iter=1000))


def train():
    df = pd.read_csv(DATA)
    return build_model().fit(df["text"], df["category"])


def reply(model, text):
    order = re.search(r"\bORD\d{5}\b", text, re.IGNORECASE)
    if order:
        return f"I found order ID {order.group().upper()}. This demo has no live order database, so please check the Orders tab."
    probs = model.predict_proba([text])[0]
    if probs.max() < THRESHOLD:
        return RESPONSES["unknown"]
    return RESPONSES[model.classes_[probs.argmax()]]
