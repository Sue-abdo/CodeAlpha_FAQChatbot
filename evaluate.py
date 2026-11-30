"""Evaluate the chatbot on paraphrased questions.

Each test is (user question, expected FAQ id). An expected id of None means the
question is out of scope and the bot should fall back.

Run with:  python evaluate.py
"""

from src.chatbot import FAQChatbot

TESTS = [
    ("How can I sign up for my classes this semester?", 1),
    ("I want to enroll in courses", 1),
    ("how to withdraw from a course", 2),
    ("When is the last day to register?", 3),
    ("Where do I pay my tuition?", 4),
    ("Is it possible to pay fees in installments?", 5),
    ("I want my money back for tuition", 6),
    ("Are there any scholarships?", 7),
    ("How to apply for financial aid", 8),
    ("I need a copy of my transcript", 9),
    ("Can I get a letter proving I am enrolled?", 10),
    ("I lost my student ID card", 11),
    ("How do I get my graduation certificate?", 12),
    ("When are the final exams?", 13),
    ("I missed my exam, what now?", 14),
    ("Where can I see my grades?", 15),
    ("I want to appeal my grade", 16),
    ("How do you calculate GPA?", 17),
    ("How do I reach my academic advisor?", 18),
    ("How many absences are allowed?", 19),
    ("I want to switch my major", 20),
    ("What do I need to graduate?", 21),
    ("I forgot my portal password", 22),
    ("How do I get on the campus wifi?", 23),
    ("How do I log in to my university email?", 24),
    ("What time does the library open?", 25),
    ("Can I borrow a book from the library?", 26),
    ("How do I apply for a dorm room?", 27),
    ("I need to talk to a counselor", 28),
    ("How do I join a club?", 29),
    ("Where can I find internships?", 30),
    ("I need extra exam time because of a disability", 31),
    ("How can I reach student services?", 32),
    # out-of-scope questions: the bot should fall back
    ("What is the weather like today?", None),
    ("Who won the football match yesterday?", None),
    ("Tell me a joke about pizza", None),
]


def main() -> None:
    bot = FAQChatbot("data/faqs.csv")
    correct = 0
    failures = []

    for question, expected in TESTS:
        response = bot.get_response(question)
        predicted = None if response.is_fallback else response.matched_id
        if predicted == expected:
            correct += 1
        else:
            failures.append((question, expected, predicted, response.score))

    total = len(TESTS)
    print(f"Accuracy: {correct}/{total} = {correct / total:.1%}")
    if failures:
        print("\nFailures:")
        for question, expected, predicted, score in failures:
            print(f"  - '{question}' expected={expected} predicted={predicted} score={score:.2f}")


if __name__ == "__main__":
    main()