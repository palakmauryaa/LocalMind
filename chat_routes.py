from fastapi import APIRouter

from chat_schemas import (
    ConversationCreate,
    ConversationRename,
    ChatRequest,
    Message
)

from chat_service import (
    create_conversation,
    get_all_conversations,
    get_conversation,
    rename_conversation,
    delete_conversation,
    get_history,
    generate_answer,
    save_turn
)

router = APIRouter(
    prefix="/conversations",
    tags=["Chat History"]
)


@router.post("", status_code=201)
def create(request: ConversationCreate):

    return create_conversation(request.title)


@router.get("")
def list_conversations():

    return get_all_conversations()


@router.get("/{conversation_id}")
def get_chat(conversation_id: str):

    return get_conversation(conversation_id)


@router.patch("/{conversation_id}")
def rename(
    conversation_id: str,
    request: ConversationRename
):

    return rename_conversation(
        conversation_id,
        request.title
    )


@router.delete("/{conversation_id}")
def delete(conversation_id: str):

    return delete_conversation(conversation_id)


@router.post("/{conversation_id}/chat")
def chat(
    conversation_id: str,
    request: ChatRequest
):

    history = get_history(conversation_id)

    user_message = Message(
        role="user",
        content=request.question
    )

    answer = generate_answer(
        request.question,
        history
    )

    assistant_message = Message(
        role="assistant",
        content=answer
    )

    save_turn(
        conversation_id,
        user_message,
        assistant_message
    )

    return {
        "conversation_id": conversation_id,
        "answer": answer
    }