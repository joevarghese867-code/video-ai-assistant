"""
api/routes/chat.py

POST /chat/{video_id}
Multi-turn Q&A about the video using Gemini 2.5 Flash via LangChain.
"""

import os
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

from api.pipeline_runner import get_status, get_state, get_chat_history, set_chat_history

router = APIRouter()

MODEL = "gemini-2.5-flash"


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    video_id: str
    question: str
    answer:   str
    turn:     int   # which turn in the conversation this is


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_model() -> ChatGoogleGenerativeAI:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set")
    return ChatGoogleGenerativeAI(model=MODEL, google_api_key=api_key, temperature=0.3)


def _build_system_context(report: dict, combined_analysis: dict) -> str:
    """Build system context string from report and timeline."""
    lines = []
    lines.append("You are an intelligent video assistant with full knowledge of the video content.")
    lines.append("Answer questions accurately and cite specific timestamps when relevant.")
    lines.append("If something is not covered in the video, say so clearly.")
    lines.append("")

    info = report.get("video_info", {})
    lines.append(f"Title    : {report.get('title')}")
    lines.append(f"Duration : {info.get('duration')}  |  Language: {info.get('language')}  |  Tone: {info.get('tone')}")
    lines.append("")

    lines.append(f"SUMMARY\n{report.get('summary', '')}\n")
    lines.append("TOPICS: " + ", ".join(report.get("topics", [])))
    lines.append("")

    lines.append("CHAPTERS")
    for ch in report.get("chapters", []):
        lines.append(f"  [{ch['start_time']} → {ch['end_time']}] {ch['title']}: {ch['summary']}")
    lines.append("")

    lines.append("KEY MOMENTS")
    for km in report.get("key_moments", []):
        lines.append(f"  [{km['timestamp']}] {km['title']}: {km['description']}")
    lines.append("")

    lines.append("KEYWORDS: " + ", ".join(report.get("keywords", [])))
    lines.append("")

    timeline = combined_analysis.get("timeline", [])
    if timeline:
        lines.append("FULL TRANSCRIPT WITH TIMESTAMPS")
        for entry in timeline:
            if entry.get("speech"):
                lines.append(f"  [{entry['timestamp']}] {entry['speech']}")
            if entry.get("on_screen_text"):
                lines.append(f"    ON SCREEN: {entry['on_screen_text']}")

    return "\n".join(lines)


def _build_chain():
    prompt = ChatPromptTemplate.from_messages([
        ("system", "{system_context}"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])
    model = _load_model()
    return prompt | model


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------

@router.post("/chat/{video_id}", response_model=ChatResponse)
async def chat(video_id: str, request: ChatRequest):
    """
    Ask a question about the video. Maintains full conversation history
    per video_id so follow-up questions work naturally.
    """
    # Check pipeline status
    status = get_status(video_id)
    if not status:
        raise HTTPException(status_code=404, detail=f"No pipeline found for video_id '{video_id}'.")
    if status["status"] != "completed":
        raise HTTPException(status_code=202, detail=f"Pipeline not ready yet: {status['step']} ({status['progress']}%)")

    # Get state
    state = get_state(video_id)
    if not state or not state.get("report") or not state.get("combined_analysis"):
        raise HTTPException(status_code=404, detail="Report or analysis not found.")

    # Get existing chat history for this video
    chat_history = get_chat_history(video_id)

    try:
        system_context = _build_system_context(state["report"], state["combined_analysis"])
        chain = _build_chain()

        response = chain.invoke({
            "system_context": system_context,
            "chat_history":   chat_history,
            "question":       request.message,
        })

        answer = response.content.strip()

        # Update chat history
        chat_history.append(HumanMessage(content=request.message))
        chat_history.append(AIMessage(content=answer))
        set_chat_history(video_id, chat_history)

        turn = len(chat_history) // 2

        return ChatResponse(
            video_id=video_id,
            question=request.message,
            answer=answer,
            turn=turn,
        )

    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")