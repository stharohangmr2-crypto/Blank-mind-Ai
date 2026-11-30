#!/usr/bin/env python3
"""Blank Mind (Python edition): a RAG assistant that only knows your data.

Pipeline:  question -> Sentence Transformers embedding -> scikit-learn cosine search
           -> retrieved facts -> small local LLM (Hugging Face transformers) -> answer

Data file format (same as the Blank Mind web Studio):
  * A line at the left edge is a question; an indented line is its answer.
    Several questions in a row share the answers below them.
  * [Greetings] ... [/Greetings] defines a list. Use {{Greeting}} in questions/answers.
  * [Facts] ... [/Facts] holds plain sentences the AI answers from (RAG).
  * {{name}} in a question captures a word; {{remember}} in an answer makes it
    ask, then remember what you reply.

Usage:
  pip install -r requirements.txt
  python blankmind.py                       # interactive chat
  python blankmind.py --ask "Why is Nepal famous?"
  python blankmind.py --no-llm              # retrieval only, no generation
  python blankmind.py --llm Qwen/Qwen2.5-1.5B-Instruct   # bigger = better answers

On a phone, run it free in Google Colab: upload this file, requirements.txt and
my-ai-data.txt, then run  !pip install -q -r requirements.txt  and  !python blankmind.py --ask "..."
"""
import argparse
import json
import random
import re
import unicodedata
from pathlib import Path

TAG = re.compile(r"\{\{\s*(\w+)\s*\}\}")
REMEMBER = re.compile(r"\s*\{\{\s*remember\s*\}\}", re.I)
PRON = {"my", "your", "me", "you", "i", "we"}
HIGH, LOW, FACT_MIN = 0.78, 0.55, 0.30   # tune these if it answers too eagerly or too rarely


def norm(s):
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s)).strip()


def lk(name):
    return re.sub(r"s$", "", re.sub(r"[^a-z0-9]", "", name.lower()))


def pron(s):
    return frozenset(w for w in norm(s).split() if w in PRON)


def label_rows(lines):
    """Turn raw lines into (kind, text): Q, A, item, block_start, block_end."""
    rows, in_block = [], False
    for raw in lines:
        t = raw.strip()
        if in_block:
            if re.fullmatch(r"\[/[^\]]*\]", t):
                in_block = False
                rows.append(("block_end", t))
            else:
                rows.append(("item", t))
            continue
        m = re.fullmatch(r"\[([^\]/][^\]]*)\]", t)
        if m:
            in_block = True
            rows.append(("block_start", m.group(1).strip()))
            continue
        m = re.match(r"^\s*([QA]):\s*(.*)$", raw, re.I)
        if m:
            rows.append((m.group(1).upper(), m.group(2).strip()))
            continue
        rows.append(("A" if raw[:1].isspace() else "Q", t))
    return rows


class KB:
    """Parsed data file: question/answer pairs, lists and facts."""

    def __init__(self, text):
        self.lists, self.facts, groups = {}, [], []
        g, cur = None, None
        for kind, val in label_rows(text.split("\n")):
            if kind == "block_start":
                cur = lk(val)
                self.lists[cur] = []
            elif kind == "block_end":
                cur = None
            elif kind == "item":
                if cur is not None and val:
                    self.lists[cur].append(val)
            elif kind == "Q":
                if g is None or g["a"]:
                    g = {"q": [], "a": []}
                    groups.append(g)
                if val:
                    g["q"].append(val)
            elif kind == "A" and g is not None and val:
                g["a"].append(val)
        for k, items in self.lists.items():
            if "fact" in k:
                for it in items:
                    self.facts += [s.strip() for s in re.findall(r"[^.!?]+[.!?]*", it) if len(s.strip()) > 2]
        self.plain, self.templates = [], []
        for g in groups:
            for q in g["q"] if g["a"] else []:
                p = {"q": q, "a": g["a"], "remembers": any(REMEMBER.search(a) for a in g["a"]),
                     "key": (norm(TAG.sub("", q)).split() or ["it"])[-1]}
                t = self._template(q)
                if t:
                    p.update(names=t[0], rx=t[1], fb=t[2])
                    self.templates.append(p)
                else:
                    self.plain.append(p)

    def _template(self, q):
        names = [n.lower() for n in TAG.findall(q) if n.lower() != "remember"]
        if not names:
            return None
        s = norm(TAG.sub(lambda m: "" if m.group(1).lower() == "remember" else " zzcap ", q))
        parts = [re.escape(p) for p in s.split("zzcap")]
        rx, has_list = parts[0], False
        for i, n in enumerate(names):
            items = self.lists.get(lk(n))
            has_list = has_list or bool(items)
            grp = ("(" + "|".join(sorted((re.escape(norm(x)) for x in items), key=len, reverse=True)) + ")"
                   if items else "(.+?)")
            rx += grp + parts[i + 1]
        fb = not s.replace("zzcap", "").strip() and not has_list   # a question that is only {{tag}}
        return names, re.compile("^" + rx + "$"), fb


class Brain:
    def __init__(self, path, embed_name, llm_name, use_llm=True):
        from sentence_transformers import SentenceTransformer
        self.path = Path(path) if path else None          # None = server mode (data comes with each request)
        self.mem_path = self.path.with_suffix(".memory.json") if self.path else None
        self.vars = json.loads(self.mem_path.read_text("utf-8")) if self.mem_path and self.mem_path.exists() else {}
        self.pending, self.gen = None, None
        print(f"Loading embedding model {embed_name} ...")
        self.embedder = SentenceTransformer(embed_name)
        if use_llm:
            from transformers import pipeline
            import torch
            print(f"Loading language model {llm_name} (first run downloads it) ...")
            self.gen = pipeline("text-generation", model=llm_name, device=0 if torch.cuda.is_available() else -1)
        self._h = None
        if self.path:
            self.reload()

    # ---------- indexing ----------
    def embed(self, texts):
        return self.embedder.encode(texts, normalize_embeddings=True)

    def reload(self, text=None):
        self.kb = KB(self.path.read_text("utf-8") if text is None else text)
        self.q_emb = self.embed([p["q"] for p in self.kb.plain]) if self.kb.plain else None
        self.f_emb = self.embed(self.kb.facts) if self.kb.facts else None
        print(f"Learned {len(self.kb.plain) + len(self.kb.templates)} questions and {len(self.kb.facts)} facts.")

    def save(self):
        if not self.path:
            return
        self.mem_path.write_text(json.dumps(self.vars, ensure_ascii=False, indent=1), "utf-8")

    # ---------- retrieval ----------
    def best_pair(self, text):
        from sklearn.metrics.pairwise import cosine_similarity
        if self.q_emb is None:
            return None
        sims = cosine_similarity(self.embed([text]), self.q_emb)[0]
        for i, p in enumerate(self.kb.plain):          # "my name" must not match "your name"
            if pron(p["q"]) != pron(text):
                sims[i] *= 0.8
        i = int(sims.argmax())
        return self.kb.plain[i], float(sims[i])

    def retrieve(self, text, k=3):
        from sklearn.metrics.pairwise import cosine_similarity
        if self.f_emb is None:
            return []
        sims = cosine_similarity(self.embed([text]), self.f_emb)[0]
        order = sims.argsort()[::-1][:k]
        top = sims[order[0]]
        keep = [i for i in order if sims[i] >= max(FACT_MIN, top - 0.15)]
        return [self.kb.facts[i] for i in sorted(keep)]

    def generate(self, question, facts):
        if self.gen is None:
            return " ".join(facts)
        context = "\n".join(f"- {f}" for f in facts)
        messages = [
            {"role": "system", "content": (
                "You are Blank Mind, an assistant with no knowledge of your own. Answer ONLY from the facts "
                "provided. Reword them into one natural, concise answer. Never add information that is not in "
                "the facts. If the facts do not answer the question, reply exactly: I don't know that yet.")},
            {"role": "user", "content": f"Facts:\n{context}\n\nQuestion: {question}"},
        ]
        out = self.gen(messages, max_new_tokens=120, do_sample=False, return_full_text=False)
        g = out[0]["generated_text"]
        return (g[-1]["content"] if isinstance(g, list) else g).strip()

    # ---------- tags and memory ----------
    def fill(self, t):
        def rep(m):
            k = m.group(1).lower()
            if k == "remember":
                return ""
            items = self.kb.lists.get(lk(k))
            if items:
                return random.choice(items)
            return self.vars.get(k) or ("friend" if k == "name" else "")
        return TAG.sub(rep, t)

    def pick(self, p):
        if p["remembers"] and self.vars.get(p["key"]):
            return f"Your {p['key']} is {self.vars[p['key']]}."
        a = random.choice(p["a"])
        if REMEMBER.search(a):
            self.pending = p["key"]
        return self.fill(REMEMBER.sub("", a))

    def extract(self, key, text):
        n = norm(text)
        for t in self.kb.templates:
            if key in t["names"]:
                m = t["rx"].match(n)
                if m:
                    return m.group(t["names"].index(key) + 1).title()
        v = re.sub(r"[.!?]+$", "", text.strip())
        v = re.sub(r"^(?:i am from|i am in|i am|i'm from|i'm|im|my \w+ is|it is|it's|its|call me|this is|"
                   r"i live in|from|in)\s+", "", v, flags=re.I)
        return v.title() if key == "name" else v

    # ---------- stateless entry point used by server.py ----------
    def chat(self, text, data, vars_, pending):
        h = hash(data)
        if h != self._h:                      # only re-embed when the data changed
            self._h = h
            self.reload(data)
        self.vars, self.pending = dict(vars_ or {}), pending
        out = self.reply(text)
        return out, self.vars, self.pending

    # ---------- the reply ----------
    def reply(self, text):
        n = norm(text)
        if self.pending:
            key, self.pending = self.pending, None
            if not text.strip().endswith("?"):
                self.vars[key] = self.extract(key, text)
                self.save()
                return f"Got it! I'll remember your {key} is {self.vars[key]}."
        if not n:
            return "Say something and I'll try to match it to what you taught me."
        for p in self.kb.plain:                       # 1. exact question
            if norm(p["q"]) == n:
                return self.pick(p)
        for t in self.kb.templates:                   # 2. "I am {{name}}" style
            m = None if t["fb"] else t["rx"].match(n)
            if m:
                for k, v in zip(t["names"], m.groups()):
                    if lk(k) not in self.kb.lists:
                        self.vars[k] = v.title()
                self.save()
                return self.pick(t)
        best = self.best_pair(text)                   # 3. same meaning, different words
        if best and best[1] >= HIGH:
            return self.pick(best[0])
        facts = self.retrieve(text)                   # 4. RAG: retrieve facts, then generate
        if facts:
            return self.generate(text, facts)
        for t in self.kb.templates:                   # 5. catch-all {{name}} row
            if t["fb"]:
                k = t["names"][0]
                old = self.vars.get(k)
                self.vars[k] = text.strip().title()
                out = self.pick(t)
                if old is None:
                    del self.vars[k]
                else:
                    self.vars[k] = old
                return out
        if best and best[1] >= LOW:
            return f"I'm not sure I understood. Did you mean: {best[0]['q']}?"
        return None

    def teach(self, question, answer):
        text = self.path.read_text("utf-8")
        with self.path.open("a", encoding="utf-8") as f:
            f.write(("" if text.endswith("\n") else "\n") + f"{question}\n    {answer}\n")
        self.reload()


def main():
    ap = argparse.ArgumentParser(description="Blank Mind: RAG that only knows your data")
    ap.add_argument("--data", default="my-ai-data.txt")
    ap.add_argument("--embed", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--llm", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--no-llm", action="store_true", help="retrieval only, no generation")
    ap.add_argument("--ask", help="answer one question and exit")
    a = ap.parse_args()
    brain = Brain(a.data, a.embed, a.llm, use_llm=not a.no_llm)
    if a.ask:
        print(brain.reply(a.ask) or "I don't know that yet.")
        return
    print("Chat with Blank Mind. Type 'quit' to leave.")
    while True:
        try:
            q = input("\nyou > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"quit", "exit"}:
            break
        r = brain.reply(q)
        if r is None:
            print("mind > I don't know that yet.")
            ans = input("       Teach me the answer (Enter to skip): ").strip()
            if ans:
                brain.teach(q, ans)
                print("mind > Learned it. Ask me again.")
        else:
            print("mind >", r)


if __name__ == "__main__":
    main()
