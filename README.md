---
title: Blank Mind
emoji: 🧠
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---

# Blank Mind

An AI that only knows your data. `index.html` is the Data Studio and chat; `server.py` runs the Python AI
(Sentence Transformers + scikit-learn + a knowledge graph + a small local language model) from the same place.

- Web + Python together: `pip install -r requirements.txt`, then `uvicorn server:app --port 7860`, open http://localhost:7860
- Terminal chat: `python blankmind.py` (reads every `.txt` file in `databases/`; add a file = add a database)
- Commands in the terminal chat: `/learn Nepal | capital | Kathmandu`, `/add <text>`, `/show`, `/quit`
