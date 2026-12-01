"""Serves index.html and the Python AI from one place.

  uvicorn server:app --host 0.0.0.0 --port 7860

The page asks /api/health; if it answers, a "Python AI" switch appears in the chat.
Each chat request carries the user's data, remembered values and pending state,
so the server keeps no per-user state and many people can use it at once.
"""
import os
import threading
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from blankmind import Brain

brain = Brain(None,
              os.getenv("BLANKMIND_EMBED", "sentence-transformers/all-MiniLM-L6-v2"),
              os.getenv("BLANKMIND_LLM", "Qwen/Qwen2.5-0.5B-Instruct"),
              use_llm=os.getenv("BLANKMIND_NO_LLM") != "1")
lock = threading.Lock()
app = FastAPI()


class Chat(BaseModel):
    data: str
    message: str
    vars: dict = {}
    pending: Optional[str] = None


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/chat")
def chat(c: Chat):
    with lock:
        reply, vars_, pending = brain.chat(c.message, c.data, c.vars, c.pending)
        evidence = list(brain.last_evidence)
    return {"reply": reply, "vars": vars_, "pending": pending, "evidence": evidence}


@app.get("/")
def index():
    return FileResponse("index.html")
