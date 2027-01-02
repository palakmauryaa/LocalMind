import streamlit as st
import requests
from pathlib import Path

BASE_URL = os.getenv(
    "LOCALMIND_API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

st.set_page_config(
    page_title="LocalMind AI",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 LocalMind AI")
st.caption("Privacy-focused local AI assistant")

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None

if "active_document" not in st.session_state:
    st.session_state.active_document = None


def api(method, endpoint, **kwargs):

    with requests.Session() as session:
        session.trust_env = False

        response = session.request(
            method,
            BASE_URL + endpoint,
            timeout=300,
            allow_redirects=False,
            **kwargs
        )

        response.raise_for_status()

        return response.json()


def display_message(message):

    with st.chat_message(message["role"]):

        st.text(message["content"])

        if message.get("latency") is not None:
            st.caption(f"Response time: {message['latency']}s")

        if message.get("sources"):

            with st.expander("Document Sources"):

                for source in message["sources"]:

                    st.write("Page:", source.get("page", "N/A"))
                    st.write("Similarity:", source.get("similarity", "N/A"))
                    st.text(source.get("text", ""))
                    st.divider()


try:

    conversations = api("GET", "/conversations")

    with st.sidebar:

        if Path("logo.png").exists():
            st.image("logo.png", width=100)

        st.header("Conversations")

        if st.button("New Chat"):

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
                key=f"chat_{chat['_id']}"
            ):

                st.session_state.conversation_id = chat["_id"]

        conversation_id = st.session_state.conversation_id

        # Chat management
        if conversation_id:

            with st.expander("Manage Conversation"):

                new_title = st.text_input(
                    "New title",
                    key=f"title_{conversation_id}"
                )

                if st.button("Rename") and new_title.strip():

                    api(
                        "PATCH",
                        f"/conversations/{conversation_id}",
                        json={"title": new_title.strip()}
                    )

                    st.rerun()

                confirm = st.checkbox(
                    "Confirm deletion",
                    key=f"delete_{conversation_id}"
                )

                if st.button("Delete Chat", disabled=not confirm):

                    api(
                        "DELETE",
                        f"/conversations/{conversation_id}"
                    )

                    st.session_state.conversation_id = None

                    st.rerun()

        st.divider()

        # Chat mode
        mode = st.radio(
            "Chat Mode",
            ["General Chat", "Document Chat"]
        )

        # PDF uploader
        uploaded_file = st.file_uploader(
            "Upload PDF",
            type=["pdf"]
        )

        if uploaded_file and st.button("Process Document"):

            with st.spinner("Extracting text..."):

                upload_response = api(
                    "POST",
                    "/upload",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "application/pdf"
                        )
                    }
                )

            document_id = upload_response["document_id"]

            with st.spinner("Generating embeddings..."):

                index_response = api(
                    "POST",
                    f"/documents/{document_id}/index"
                )

            st.session_state.active_document = upload_response

            st.success(
                f"Indexed {index_response['total_chunks']} chunks"
            )

        active_document = st.session_state.active_document

        if active_document:

            st.success("Document ready")
            st.write(active_document["filename"])

            if st.button("Detach Document"):
                st.session_state.active_document = None
                st.rerun()

    # Display previous messages
    conversation_id = st.session_state.conversation_id

    if conversation_id:

        conversation = api(
            "GET",
            f"/conversations/{conversation_id}"
        )

        for message in conversation["messages"]:
            display_message(message)

    document_ready = st.session_state.active_document is not None

    if mode == "Document Chat" and not document_ready:
        st.info("Upload and process a PDF to begin.")

    question = st.chat_input(
        "Ask LocalMind anything...",
        max_chars=1000 if mode == "Document Chat" else 4000,
        disabled=(mode == "Document Chat" and not document_ready)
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

        with st.spinner("Generating answer..."):

            if mode == "General Chat":

                response = api(
                    "POST",
                    f"/conversations/{conversation_id}/chat",
                    json={"question": question}
                )

            else:

                response = api(
                    "POST",
                    "/rag/ask",
                    json={
                        "document_id":
                            st.session_state.active_document["document_id"],
                        "conversation_id": conversation_id,
                        "question": question
                    }
                )

        st.rerun()

except requests.RequestException as e:

    st.error(f"Backend request failed: {e}")