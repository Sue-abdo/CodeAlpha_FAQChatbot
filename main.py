"""Command-line interface for the FAQ chatbot."""

from src.chatbot import FAQChatbot


def main() -> None:
    bot = FAQChatbot("data/faqs.csv")
    print("Student Support Chatbot (type 'quit' to exit)")
    print("-" * 50)

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Goodbye!")
            break

        if question.lower() in {"quit", "exit", "q"}:
            print("Bot: Goodbye!")
            break

        response = bot.get_response(question)
        print(f"Bot: {response.answer}")
        if response.matched_question:
            print(f"     [matched: \"{response.matched_question}\" | score: {response.score:.2f}]")
        if response.suggestions:
            print("     Did you mean:")
            for s in response.suggestions:
                print(f"       - {s}")
        print()


if __name__ == "__main__":
    main()