# 🎬 Video AI Assistant

An end-to-end AI-powered video understanding pipeline built with **LangGraph**, **Gemini 2.5 Flash**, and **FastAPI**. Upload any video or YouTube URL and get automatic transcription, visual analysis, on-screen text extraction, structured summaries, and an interactive Q&A chatbot — all grounded in the actual video content.

![Pipeline Diagram](pipeline_diagram.png)  ![Swagger UI — All Available Endpoints](Swagger.png)

---

## ✨ Features

- 🎞️ **Video Processing** — extracts audio, frames, and detects scene cuts automatically
- 🎙️ **Speech-to-Text** — word-level timestamps using Whisper (runs fully locally)
- 👁️ **Visual Understanding** — Gemini 2.5 Flash describes what's happening in each scene
- 🔤 **OCR** — extracts and deduplicates on-screen text with fuzzy matching
- 🔗 **Content Combination** — merges transcript + visuals + OCR into a unified timeline
- 📋 **Smart Report** — clean summary, topics, chapters, key moments, and keywords
- 💬 **Multi-turn Q&A** — ask anything about the video with full conversation history
- ⚡ **FastAPI Backend** — async pipeline with background processing and real-time status polling

---

## 🏗️ Architecture

The project has two entry points that share the same underlying nodes:

### CLI (local testing)
```
graph.py → LangGraph StateGraph → all nodes → report → interactive Q&A in terminal
```

### API (production)
```
POST /upload → pipeline_runner.py → nodes directly → in-memory store
GET  /status → poll progress (0–100%)
GET  /report → structured video report
POST /chat   → multi-turn Q&A
```

> **Why two entry points?**
> The API runs each node individually so it can provide granular progress updates to the frontend. `graph.py` uses the full LangGraph `StateGraph` and is ideal for local development and testing.

---

## 🔄 Pipeline

```
ingest_video()          ← pre-graph utility (YouTube download or file upload)
       ↓
video_processing_node   ← ffmpeg, opencv, scenedetect
       ↓
transcription_node      ← faster-whisper (local, no API needed)
       ↓
frame_analysis_node     ← Gemini 2.5 Flash (1 frame per scene)
       ↓
ocr_node                ← EasyOCR + fuzzy deduplication
       ↓
combination_node        ← Gemini 2.5 Flash (text only, single API call)
       ↓
report_node             ← pure formatting, no AI
       ↓
qa_node / chat route    ← Gemini 2.5 Flash + LangChain ChatPromptTemplate
```

All nodes share a single `VideoState` TypedDict defined in `state.py`.

---

## 📁 Project Structure

```
video-ai-assistant/
├── api/
│   ├── main.py                  ← FastAPI app
│   ├── pipeline_runner.py       ← background thread + in-memory store
│   └── routes/
│       ├── upload.py            ← POST /upload
│       ├── status.py            ← GET  /status/{video_id}
│       ├── report.py            ← GET  /report/{video_id}
│       └── chat.py              ← POST /chat/{video_id}
├── nodes/
│   ├── video_processing.py
│   ├── transcription.py
│   ├── frame_analysis.py
│   ├── ocr.py
│   ├── combination.py
│   ├── report.py
│   └── qa.py
├── utils/
│   └── video_ingestion.py       ← YouTube download + file upload handler
├── tests/
│   ├── test_video_ingestion.py
│   ├── test_video_processing.py
│   ├── test_transcription.py
│   ├── test_frame_analysis.py
│   ├── test_ocr.py
│   ├── test_combination.py
│   ├── test_report.py
│   └── test_qa.py
├── data/                        ← downloaded/uploaded videos
├── state.py                     ← shared VideoState TypedDict
├── graph.py                     ← CLI entry point (LangGraph pipeline)
├── requirements.txt
└── .env
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.11+
- [ffmpeg](https://ffmpeg.org/download.html) installed and on PATH
- A [Google AI Studio](https://aistudio.google.com) API key (free tier)

### Installation

```bash
# Clone the repo
git clone https://github.com/joevarghese867-code/video-ai-assistant.git
cd video-ai-assistant

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate       # Windows
source .venv/bin/activate    # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

### Environment Setup

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_google_ai_studio_key_here
```

Get your free API key at [aistudio.google.com](https://aistudio.google.com) — no credit card required.

---

## 💻 Usage

### Option 1 — CLI (end-to-end terminal demo)

```bash
# YouTube URL
python graph.py "https://www.youtube.com/watch?v=your_video_id"

# Local file
python graph.py "path/to/your/video.mp4"
```

The pipeline runs all nodes, prints the report, then drops into an interactive Q&A session in the terminal.

### Option 2 — FastAPI Backend

```bash
uvicorn api.main:app --reload
```

Open **http://localhost:8000/docs** for the interactive Swagger UI.

**Typical API flow:**

```bash
# 1. Upload a YouTube URL
curl -X POST http://localhost:8000/upload \
  -F "url=https://www.youtube.com/watch?v=your_video_id"
# → { "video_id": "yt_abc123" }

# 2. Poll for status
curl http://localhost:8000/status/yt_abc123
# → { "status": "running", "step": "transcribing audio", "progress": 40 }

# 3. Get report when completed
curl http://localhost:8000/report/yt_abc123
# → { "summary": "...", "topics": [...], "chapters": [...] }

# 4. Ask questions
curl -X POST http://localhost:8000/chat/yt_abc123 \
  -H "Content-Type: application/json" \
  -d '{"message": "What are the main topics covered?"}'
# → { "answer": "The main topics are..." }
```

### Option 3 — Run individual nodes (for development)

Each node can be tested independently without re-running the full pipeline:

```bash
python -m tests.test_transcription   # only transcription
python -m tests.test_frame_analysis  # only frame analysis
python -m tests.test_ocr             # only OCR
python -m tests.test_combination     # only combination
python -m tests.test_report          # only report
python -m tests.test_qa              # only Q&A
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Pipeline orchestration | LangGraph |
| LLM framework | LangChain |
| Visual understanding | Gemini 2.5 Flash |
| Speech-to-text | faster-whisper (Whisper small, local) |
| OCR | EasyOCR |
| Video processing | ffmpeg-python, opencv-python |
| Scene detection | PySceneDetect |
| YouTube download | yt-dlp |
| API framework | FastAPI |
| Fuzzy text matching | thefuzz |

---

## 📊 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/upload` | Upload YouTube URL or video file |
| `GET` | `/status/{video_id}` | Poll pipeline progress |
| `GET` | `/report/{video_id}` | Get structured video report |
| `POST` | `/chat/{video_id}` | Ask a question about the video |

Full interactive docs available at `/docs` when the server is running.

---

## 🔮 Future Enhancements

### RAG-powered Q&A
Currently the Q&A node sends the full transcript and timeline as context in every message. This works well for short videos but hits token limits for longer content (lectures, documentaries, long tutorials).

A natural next step is replacing this with a **RAG (Retrieval-Augmented Generation)** pipeline:

- Chunk the transcript and timeline into smaller segments
- Embed each chunk using a text embedding model (e.g. `text-embedding-004` from Google or `text-embedding-3-small` from OpenAI)
- Store embeddings in a vector database (e.g. ChromaDB, FAISS, or Pinecone)
- At query time, retrieve only the most relevant chunks based on the user's question
- Pass only the retrieved chunks as context to Gemini instead of the full transcript

This would make the Q&A node scale to videos of any length with no token limit issues, faster response times, and more precise answers grounded in the most relevant parts of the video.

Possible stack: `LangChain` + `ChromaDB` + `Google text-embedding-004`

## ⚠️ Notes

- **Gemini free tier**: Gemini 2.5 Flash has a limit of 20 requests/day on the free tier. For longer videos with many scenes, consider using diffrent model
- **First run**: EasyOCR and faster-whisper download their models on first run (~100MB + ~240MB). These are cached automatically.
- **ffmpeg**: Must be installed as a system binary. Cannot be installed via pip.
- **Pipeline state**: The API stores pipeline state in memory. Restarting the server clears all state.

---

## 📄 License

MIT License — feel free to use, modify, and distribute.