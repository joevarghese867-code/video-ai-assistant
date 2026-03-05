"""
nodes/qa.py

LangGraph Node: Q&A (Multi-turn Chat)
After the report is shown to the user, starts a conversation loop
where the user can ask questions about the video.
Uses Gemini 2.5 Flash via LangChain with ChatPromptTemplate
and MessagesPlaceholder for clean chat history management.
"""

import os
from pathlib import Path

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

from state import VideoState


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL = "gemini-2.5-flash"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_gemini_model() -> ChatGoogleGenerativeAI:
    """Initialize Gemini model via LangChain."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set in .env file")
    return ChatGoogleGenerativeAI(
        model=MODEL,
        google_api_key=api_key,
        temperature=0.3,
    )


def _build_system_context(report: dict, combined_analysis: dict) -> str:
    """
    Build the system context string from the report and full transcript.
    This is injected once into the system prompt.
    """
    lines = []

    lines.append("You are an intelligent video assistant. A user has uploaded a video")
    lines.append("and you have full knowledge of its contents. Answer questions accurately")
    lines.append("and cite specific timestamps when relevant.")
    lines.append("If something is not covered in the video, say so clearly.")
    lines.append("")

    # Video info
    info = report.get("video_info", {})
    lines.append("═" * 50)
    lines.append("VIDEO INFORMATION")
    lines.append("═" * 50)
    lines.append(f"Title    : {report.get('title')}")
    lines.append(f"Duration : {info.get('duration')}")
    lines.append(f"Language : {info.get('language')}")
    lines.append(f"Tone     : {info.get('tone')}")
    lines.append("")

    # Summary
    lines.append("SUMMARY")
    lines.append("─" * 50)
    lines.append(report.get("summary", ""))
    lines.append("")

    # Topics
    lines.append("TOPICS COVERED")
    lines.append("─" * 50)
    lines.append(", ".join(report.get("topics", [])))
    lines.append("")

    # Chapters
    lines.append("CHAPTERS")
    lines.append("─" * 50)
    for ch in report.get("chapters", []):
        lines.append(f"[{ch['start_time']} → {ch['end_time']}] {ch['title']}")
        lines.append(f"  {ch['summary']}")
    lines.append("")

    # Key moments
    lines.append("KEY MOMENTS")
    lines.append("─" * 50)
    for km in report.get("key_moments", []):
        lines.append(f"[{km['timestamp']}] {km['title']}: {km['description']}")
    lines.append("")

    # Keywords
    lines.append("KEYWORDS")
    lines.append("─" * 50)
    lines.append(", ".join(report.get("keywords", [])))
    lines.append("")

    # Full transcript with timestamps
    timeline = combined_analysis.get("timeline", [])
    if timeline:
        lines.append("FULL TRANSCRIPT WITH TIMESTAMPS")
        lines.append("─" * 50)
        for entry in timeline:
            if entry.get("speech"):
                lines.append(f"[{entry['timestamp']}] {entry['speech']}")
            if entry.get("on_screen_text"):
                lines.append(f"  ON SCREEN: {entry['on_screen_text']}")
        lines.append("")

    return "\n".join(lines)


def _build_prompt_template() -> ChatPromptTemplate:
    """
    Build a ChatPromptTemplate with:
    - system: video context injected once
    - MessagesPlaceholder: full chat history
    - human: current user question
    """
    return ChatPromptTemplate.from_messages([
        ("system", "{system_context}"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])


def _print_separator():
    print("\n" + "─" * 60)


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

def qa_node(state: VideoState) -> VideoState:
    """
    LangGraph node — interactive multi-turn Q&A about the video.

    Inputs from state:  report, combined_analysis, video_filename
    Outputs to state:   qa_history, qa_error
    """
    report            = state.get("report")
    combined_analysis = state.get("combined_analysis")
    video_filename    = state.get("video_filename", "video")

    if not report:
        return {**state, "qa_error": "No report found in state — run report_node first"}
    if not combined_analysis:
        return {**state, "qa_error": "No combined_analysis found in state"}

    print("\n" + "═" * 60)
    print(f"💬  VIDEO Q&A — {Path(video_filename).stem}")
    print("═" * 60)
    print("You can now ask anything about this video.")
    print("Type 'exit' or 'quit' to end the session.")
    print("─" * 60)

    try:
        model           = _load_gemini_model()
        prompt          = _build_prompt_template()
        chain           = prompt | model
        system_context  = _build_system_context(report, combined_analysis)

        # Chat history as LangChain message objects
        chat_history = []

        

        while True:
            try:
                user_input = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n[qa] Session ended.")
                break

            if not user_input:
                continue

            if user_input.lower() in ("exit", "quit", "q"):
                print("\n[qa] Session ended.")
                break

            # Invoke the chain with full context
            response = chain.invoke({
                "system_context": system_context,
                "chat_history":   chat_history,
                "question":       user_input,
            })

            answer = response.content.strip()

            # Update chat history with LangChain message objects
            chat_history.append(HumanMessage(content=user_input))
            chat_history.append(AIMessage(content=answer))
            

            _print_separator()
            print(f"AI: {answer}")
            _print_separator()

        return {
            **state,
            "qa_history": [m.dict() for m in chat_history],  # serialize for state
            "qa_error":   None,
        }

    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        print(f"[qa] ❌ Error: {error_msg}")
        return {
            **state,
            "qa_history": None,
            "qa_error":   error_msg,
        }