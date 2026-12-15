# Customer Support Chatbot

A Streamlit chatbot that classifies a customer's message into an intent (greeting, password, shipping, refund, contact, goodbye) and replies from a fixed FAQ response list.

## How it works
- Word and character TF-IDF features with Logistic Regression.
- 90 hand-written example phrases (15 per intent).
- Order IDs such as `ORD12345` are detected with a pattern match.
- Messages below 0.4 confidence get a fallback reply.

## Evaluation
5-fold cross-validation accuracy: about 90% on the hand-written phrases. This is a small dataset, so real-world accuracy is likely lower.

## Limitations
- No live order database; contact details are placeholders.
- Some off-topic messages are misclassified (for example, "tell me a joke").

## Run
```
pip install -r requirements.txt
streamlit run chatbot.py
```

## Live demo
Add the link after deploying.
