import streamlit as st
import requests

BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="LocalMind AI",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 LocalMind AI")
st.caption("Privacy-focused local AI assistant")

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None


def api(method, endpoint, **kwargs):

    with requests.Session() as session:

        session.trust_env = False

        response = session.request(
            method,
            BASE_URL + endpoint,
            timeout=150,
            allow_redirects=False,
            **kwargs
        )

        response.raise_for_status()

        return response.json()


try:

    # Retrieve previous conversations
    conversations = api("GET", "/conversations")

    # Sidebar
    with st.sidebar:

        st.header("Conversations")

        if st.button("➕ New Chat"):

            chat = api(
                "POST",
                "/conversations",
                json={"title": "New Chat"}
            )

            st.session_state.conversation_id = chat["_id"]

            st.rerun()

        for chat in conversations:

            if st.button(
                chat["title"],
                key=chat["_id"]
            ):

                st.session_state.conversation_id = chat["_id"]

    # Retrieve messages
    conversation_id = st.session_state.conversation_id

    if conversation_id:

        conversation = api(
            "GET",
            f"/conversations/{conversation_id}"
        )

        for message in conversation["messages"]:

            with st.chat_message(message["role"]):

                st.text(message["content"])

    # User input
    question = st.chat_input(
        "Ask LocalMind anything...",
        max_chars=4000
    )

    if question:

        if not conversation_id:

            chat = api(
                "POST",
                "/conversations",
                json={"title": question[:40]}
            )

            conversation_id = chat["_id"]

            st.session_state.conversation_id = conversation_id

        with st.chat_message("user"):

            st.text(question)

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                response = api(
                    "POST",
                    f"/conversations/{conversation_id}/chat",
                    json={"question": question}
                )

                st.text(response["answer"])

        st.rerun()

except requests.RequestException as e:

    st.error(f"Backend request failed: {e}")