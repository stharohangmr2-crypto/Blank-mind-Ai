---
title: Blank Mind
emoji: 🧠
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---

# Blank Mind

An AI that only knows your data. `index.html` is the Data Studio and chat; `server.py` runs the Python RAG AI
(Sentence Transformers + scikit-learn + a small local language model) from the same place.

Run locally: `pip install -r requirements.txt` then `uvicorn server:app --port 7860` and open http://localhost:7860
Terminal chat: `python blankmind.py`
