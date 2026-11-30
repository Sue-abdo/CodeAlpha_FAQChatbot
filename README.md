# 🎓 CodeAlpha_FAQChatbot

A chatbot that answers **student / university support FAQs**. It preprocesses text with **NLTK**, represents questions with **TF-IDF**, and matches a user's question to the most similar FAQ using **cosine similarity**. Includes a command-line interface and a **Streamlit** chat UI.

Built as **Task 2: Chatbot for FAQs** for the CodeAlpha Artificial Intelligence internship.

## Features
- 32 FAQs across registration, fees, scholarships, documents, exams, grades, IT support, library, housing, and more
- NLP preprocessing: lowercasing, cleaning, tokenization, stopword removal, lemmatization, and synonym mapping
- Cosine-similarity matching with a confidence threshold (the bot says so when it is not sure instead of guessing)
- "Did you mean...?" suggestions for low-confidence questions
- Small talk handling (greetings, thanks, goodbye)
- Streamlit chat UI with match details and example questions
- Evaluation script to measure accuracy

## Project Structure
```
CodeAlpha_FAQChatbot/
├── data/
│   └── faqs.csv          # FAQ dataset (id, category, question, answer)
├── src/
│   ├── __init__.py
│   ├── preprocess.py     # NLTK text preprocessing
│   └── chatbot.py        # TF-IDF + cosine similarity matching
├── app.py                # Streamlit chat UI
├── main.py               # Command-line chatbot
├── evaluate.py           # Accuracy evaluation on paraphrased questions
├── requirements.txt
└── README.md
```

## Installation
```bash
git clone https://github.com/<your-username>/CodeAlpha_FAQChatbot.git
cd CodeAlpha_FAQChatbot
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
NLTK data (punkt, stopwords, wordnet) is downloaded automatically on the first run.

## Usage
**Chat UI (Streamlit):**
```bash
streamlit run app.py
```

**Command line:**
```bash
python main.py
```

**Evaluate accuracy:**
```bash
python evaluate.py
```

## How It Works
1. **Preprocess** each FAQ question: lowercase, strip punctuation, tokenize, remove stopwords, lemmatize, map synonyms (e.g. "class" -> "course", "enroll" -> "register").
2. **Vectorize** all FAQ questions with TF-IDF (unigrams + bigrams).
3. When the user asks something, apply the **same preprocessing** and vectorize it.
4. Compute **cosine similarity** against every FAQ question.
5. If the best score is above the threshold (default 0.25), return that FAQ's answer. Otherwise return a fallback message with up to 3 suggestions.

## Evaluation
`evaluate.py` tests 36 paraphrased questions (33 in-scope, 3 out-of-scope that should trigger the fallback).

| Metric | Result |
|--------|--------|
| Accuracy | **34 / 36 (94.4%)** |

Known failures:
- *"When are the final exams?"* is matched to the missed-exam FAQ instead of the exam-schedule FAQ, because TF-IDF only sees the shared word "exam".
- *"I need extra exam time because of a disability"* is matched to the missed-exam FAQ, because "accommodations" never appears in the question.

These are the limits of keyword-based matching, since TF-IDF does not understand meaning.

## Customization
- **Change the topic:** edit `data/faqs.csv` (keep the columns `id,category,question,answer`).
- **Tune strictness:** change `threshold` in `FAQChatbot(...)`. Higher means fewer wrong answers but more fallbacks.
- **Add synonyms:** extend `SYNONYMS` and `PHRASE_REPLACEMENTS` in `src/preprocess.py`.

## Future Improvements
- Replace TF-IDF with sentence embeddings (e.g. `sentence-transformers`) to understand meaning
- Support Arabic questions
- Log unanswered questions to find missing FAQs
- Deploy on Streamlit Community Cloud

## Tech Stack
Python, NLTK, scikit-learn, pandas, Streamlit

## Author
Soha Abdo - CodeAlpha AI Internship