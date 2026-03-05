"""
api/main.py

FastAPI application entry point.

Run:
    uvicorn api.main:app --reload

Docs:
    http://localhost:8000/docs
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import upload, status, report, chat

app = FastAPI(
    title="Video AI Assistant",
    description="Upload a video or YouTube URL and get AI-powered insights — summary, chapters, key moments, and Q&A.",
    version="1.0.0",
)

# CORS — allow all origins for local dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ────────────────────────────────────────────────────────────────
app.include_router(upload.router, tags=["Upload"])
app.include_router(status.router, tags=["Status"])
app.include_router(report.router, tags=["Report"])
app.include_router(chat.router,   tags=["Chat"])


@app.get("/", tags=["Health"])
async def root():
    return {
        "name":    "Video AI Assistant",
        "status":  "running",
        "docs":    "/docs",
    }