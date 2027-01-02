from database import conversations
from chat_schemas import Conversation, Message, current_time
from fastapi import HTTPException
import os
import requests

LLM_MODEL = os.getenv(
    "LOCALMIND_MODEL",
    "qwen2.5:1.5b"
)
OLLAMA_URL = os.getenv(
    "LOCALMIND_OLLAMA_URL",
    "http://127.0.0.1:11434"
).rstrip("/") + "/api/chat"



def create_conversation(title):

    conversation = Conversation(title=title)

    document = conversation.model_dump(by_alias=True)

    conversations.insert_one(document)

    return document


def get_all_conversations():

    return list(
        conversations.find(
            {},
            {"messages": 0}
        ).sort("updated_at", -1)
    )


def get_conversation(conversation_id):

    conversation = conversations.find_one(
        {"_id": conversation_id}
    )

    if conversation is None:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found"
        )

    return conversation
def rename_conversation(conversation_id, title):

    result = conversations.update_one(
        {"_id": conversation_id},
        {
            "$set": {
                "title": title,
                "updated_at": current_time()
            }
        }
    )

    if result.matched_count == 0:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found"
        )

    return {"message": "Conversation renamed"}


def delete_conversation(conversation_id):

    result = conversations.delete_one(
        {"_id": conversation_id}
    )

    if result.deleted_count == 0:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found"
        )

    return {"message": "Conversation deleted"}
def save_turn(
    conversation_id,
    user_message: Message,
    assistant_message: Message
):

    result = conversations.update_one(
        {"_id": conversation_id},
        {
            "$push": {
                "messages": {
                    "$each": [
                        user_message.model_dump(),
                        assistant_message.model_dump()
                    ]
                }
            },
            "$set": {
                "updated_at": current_time()
            }
        }
    )

    if result.matched_count == 0:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found"
        )
def get_history(conversation_id, limit=6):

    conversation = get_conversation(conversation_id)

    messages = conversation["messages"][-limit:]

    return [
        {
            "role": msg["role"],
            "content": msg["content"]
        }
        for msg in messages
    ]


def generate_answer(question, history, context=None):

    messages = [
        {
            "role": "system",
            "content": "You are LocalMind, a helpful assistant."
        }
    ]

    messages.extend(history)

    if context is not None:
        question = (
            "Answer using the following document context. "
            "If the answer is not present, say so.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}"
        )

    messages.append({
        "role": "user",
        "content": question
    })

    try:
        with requests.Session() as session:

            session.trust_env = False

            response = session.post(
                "http://127.0.0.1:11434/api/chat",
                json={
                    "model": LLM_MODEL,
                    "messages": messages,
                    "stream": False
                },
                timeout=120,
                allow_redirects=False
            )

            response.raise_for_status()

            return response.json()["message"]["content"]

    except (requests.RequestException, KeyError, ValueError) as e:

        raise HTTPException(
            status_code=502,
            detail="Could not generate a response from Ollama"
        ) from e