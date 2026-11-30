"""Streamlit chat UI for the FAQ chatbot.

Run with:  streamlit run app.py
"""

import streamlit as st

from src.chatbot import FAQChatbot

st.set_page_config(page_title="Student Support Chatbot", page_icon="🎓")

EXAMPLES = [
    "How do I register for courses?",
    "How can I pay my tuition fees?",
    "How do I reset my portal password?",
    "How can I get my transcript?",
    "What are the library opening hours?",
]

WELCOME = {
    "role": "assistant",
    "content": "Hi! 👋 I'm the student support assistant. Ask me about registration, "
    "fees, exams, documents, IT help and more.",
}


@st.cache_resource
def load_bot() -> FAQChatbot:
    return FAQChatbot("data/faqs.csv")


bot = load_bot()

if "messages" not in st.session_state:
    st.session_state.messages = [WELCOME]

# ---------------------------- sidebar ---------------------------------- #
with st.sidebar:
    st.header("Try asking")
    for example in EXAMPLES:
        if st.button(example, use_container_width=True):
            st.session_state.pending = example
    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = [WELCOME]
        st.rerun()

# ------------------------------ main ----------------------------------- #
st.title("🎓 Student Support Chatbot")
st.caption("Answers are matched to the most similar FAQ using TF-IDF and cosine similarity.")

pending = st.session_state.pop("pending", None)
user_input = st.chat_input("Type your question here...") or pending

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    response = bot.get_response(user_input)
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response.answer,
            "meta": {
                "matched_question": response.matched_question,
                "score": response.score,
                "suggestions": response.suggestions,
            },
        }
    )

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        meta = msg.get("meta")
        if meta and meta["matched_question"]:
            with st.expander("Match details"):
                st.write(f"**Matched FAQ:** {meta['matched_question']}")
                st.write(f"**Confidence:** {meta['score']:.0%}")
        if meta and meta["suggestions"]:
            st.write("**Did you mean:**")
            for s in meta["suggestions"]:
                st.write(f"- {s}")