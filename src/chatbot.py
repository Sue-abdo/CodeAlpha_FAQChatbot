"""FAQ chatbot: matches a user question to the most similar FAQ entry
using TF-IDF vectors and cosine similarity."""

from dataclasses import dataclass, field
from typing import List, Optional

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .preprocess import preprocess

FALLBACK_MESSAGE = (
    "Sorry, I couldn't find a matching answer. "
    "Could you rephrase your question or contact Student Services directly?"
)

GREETINGS = {"hi", "hello", "hey", "good morning", "good afternoon", "good evening", "salam"}
THANKS = {"thanks", "thank you", "thx", "thank you so much"}
GOODBYES = {"bye", "goodbye", "see you", "see you later"}


@dataclass
class BotResponse:
    answer: str
    matched_id: Optional[int] = None
    matched_question: Optional[str] = None
    score: float = 0.0
    is_fallback: bool = False
    suggestions: List[str] = field(default_factory=list)


class FAQChatbot:
    def __init__(self, csv_path: str, threshold: float = 0.25, top_k: int = 3):
        self.threshold = threshold
        self.top_k = top_k

        self.df = pd.read_csv(csv_path)
        missing = {"id", "question", "answer"} - set(self.df.columns)
        if missing:
            raise ValueError(f"FAQ file is missing columns: {missing}")

        self.df["clean_question"] = self.df["question"].apply(preprocess)
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(self.df["clean_question"])

    # ------------------------------------------------------------------ #
    def _small_talk(self, text: str) -> Optional[str]:
        t = text.lower().strip(" !.?")
        if t in GREETINGS:
            return "Hello! I'm the student support assistant. Ask me about registration, fees, exams, IT help and more."
        if t in THANKS:
            return "You're welcome! Let me know if you have any other questions."
        if t in GOODBYES:
            return "Goodbye! Good luck with your studies."
        return None

    # ------------------------------------------------------------------ #
    def get_response(self, user_question: str) -> BotResponse:
        if not user_question or not user_question.strip():
            return BotResponse(answer="Please type a question.", is_fallback=True)

        small_talk = self._small_talk(user_question)
        if small_talk:
            return BotResponse(answer=small_talk)

        cleaned = preprocess(user_question)
        if not cleaned:
            return BotResponse(answer=FALLBACK_MESSAGE, is_fallback=True)

        vec = self.vectorizer.transform([cleaned])
        scores = cosine_similarity(vec, self.matrix)[0]
        ranked = scores.argsort()[::-1]
        best = ranked[0]
        best_score = float(scores[best])

        if best_score < self.threshold:
            suggestions = [
                self.df.loc[i, "question"]
                for i in ranked[: self.top_k]
                if scores[i] > 0.05
            ]
            return BotResponse(
                answer=FALLBACK_MESSAGE,
                score=best_score,
                is_fallback=True,
                suggestions=suggestions,
            )

        row = self.df.loc[best]
        return BotResponse(
            answer=row["answer"],
            matched_id=int(row["id"]),
            matched_question=row["question"],
            score=best_score,
        )

    def get_answer(self, user_question: str) -> str:
        """Convenience wrapper that returns only the answer text."""
        return self.get_response(user_question).answer