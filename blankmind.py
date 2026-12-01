#!/usr/bin/env python3
"""Blank Mind (Python edition): graph-assisted RAG that only knows your data.

Pipeline:  question -> embeddings (Sentence Transformers + scikit-learn) finds similar facts
           -> knowledge graph adds connected facts (multi-hop) -> small local LLM writes the answer
           -> the evidence used is kept so you can see where the answer came from

Data: a file, or a folder of .txt files (each one is a separate database; drop files in or out).
  * A line at the left edge is a question; an indented line is its answer.
  * [Facts] ... [/Facts] holds plain sentences the AI answers from.
  * [Greetings] ... [/Greetings] defines a list; use {{Greeting}}. {{name}} / {{remember}} work too.

Usage:
  pip install -r requirements.txt
  python blankmind.py                          # chat using the databases/ folder
  python blankmind.py --ask "Which country is Kathmandu the capital of?" --evidence
  python blankmind.py --no-llm                 # retrieval only, no generation
  python blankmind.py --llm Qwen/Qwen2.5-1.5B-Instruct   # bigger model = better answers

Chat commands:  /learn Nepal | capital | Kathmandu    /add <any pasted text>    /show    /quit
"""
import argparse
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

from graph import Graph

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
    """Parsed data: question/answer pairs, lists and facts."""

    def __init__(self, text):
        self.lists, self.facts, groups = {}, [], []
        g, cur = None, None
        for kind, val in label_rows(text.split("\n")):
            if kind == "block_start":
                cur = lk(val)
                self.lists.setdefault(cur, [])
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
        self.path = Path(path) if path else None          # None = server mode (data arrives with each request)
        if self.path and not self.path.exists() and not self.path.suffix:
            self.path.mkdir(parents=True)
        base = (self.path / "state" if self.path.is_dir() else self.path) if self.path else None
        self.mem_path = base.with_suffix(".memory.json") if base else None
        self.cache_path = base.with_suffix(".embeddings.json") if base else None
        self.vars = json.loads(self.mem_path.read_text("utf-8")) if self.mem_path and self.mem_path.exists() else {}
        self.cache = json.loads(self.cache_path.read_text("utf-8")) if self.cache_path and self.cache_path.exists() else {}
        self.pending, self.gen, self.last_evidence, self._h = None, None, [], None
        print(f"Loading embedding model {embed_name} ...")
        self.embedder = SentenceTransformer(embed_name)
        if use_llm:
            from transformers import pipeline
            import torch
            print(f"Loading language model {llm_name} (first run downloads it) ...")
            self.gen = pipeline("text-generation", model=llm_name, device=0 if torch.cuda.is_available() else -1)
        if self.path:
            self.reload()

    # ---------- data and indexing ----------
    def read_data(self):
        if self.path.is_dir():
            return "\n".join(p.read_text("utf-8") for p in sorted(self.path.glob("*.txt")))
        return self.path.read_text("utf-8") if self.path.exists() else ""

    def embed(self, texts):
        """Embeddings with a cache, so only new sentences are ever re-embedded."""
        import numpy as np
        keys = [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in texts]
        todo = [(k, t) for k, t in zip(keys, texts) if k not in self.cache]
        if todo:
            for (k, _), v in zip(todo, self.embedder.encode([t for _, t in todo], normalize_embeddings=True)):
                self.cache[k] = [round(float(x), 5) for x in v]
            if self.cache_path:
                self.cache_path.write_text(json.dumps(self.cache), "utf-8")
        return np.array([self.cache[k] for k in keys], dtype="float32")

    def reload(self, text=None):
        self.kb = KB(self.read_data() if text is None else text)
        self.graph = Graph()
        for f in self.kb.facts:
            self.graph.add(f)
        self.q_emb = self.embed([p["q"] for p in self.kb.plain]) if self.kb.plain else None
        self.f_emb = self.embed(self.kb.facts) if self.kb.facts else None
        print(f"Learned {len(self.kb.plain) + len(self.kb.templates)} questions, {len(self.kb.facts)} facts, "
              f"{len(self.graph.edges)} relations.")

    def save(self):
        if self.mem_path:
            self.mem_path.write_text(json.dumps(self.vars, ensure_ascii=False, indent=1), "utf-8")

    # ---------- retrieval ----------
    def best_pair(self, text):
        from sklearn.metrics.pairwise import cosine_similarity
        if self.q_emb is None:
            return None
        sims = cosine_similarity(self.embedder.encode([text], normalize_embeddings=True), self.q_emb)[0]
        for i, p in enumerate(self.kb.plain):          # "my name" must not match "your name"
            if pron(p["q"]) != pron(text):
                sims[i] *= 0.8
        i = int(sims.argmax())
        return self.kb.plain[i], float(sims[i])

    def retrieve(self, text, k=3):
        from sklearn.metrics.pairwise import cosine_similarity
        if self.f_emb is None:
            return []
        sims = cosine_similarity(self.embedder.encode([text], normalize_embeddings=True), self.f_emb)[0]
        order = sims.argsort()[::-1][:k]
        top = sims[order[0]]
        keep = [i for i in order if sims[i] >= max(FACT_MIN, top - 0.15)]
        return [self.kb.facts[i] for i in sorted(keep)]

    def evidence(self, text, k=3, extra=4):
        """Similar sentences (meaning) plus connected sentences (graph, up to 2 hops from the question)."""
        base = self.retrieve(text, k)
        linked = self.graph.sentences(self.graph.neighbors(self.graph.entities_in(text), hops=2))
        ents = [e for s in base for e in self.graph.entities_in(s)]
        linked += self.graph.sentences(self.graph.neighbors(ents, hops=1, limit=4))
        out = []
        for s in base + linked:
            if s not in out:
                out.append(s)
        return out[:k + extra]

    def generate(self, question, facts):
        if self.gen is None:
            return " ".join(facts[:3])
        context = "\n".join(f"{i}. {f}" for i, f in enumerate(facts, 1))
        rels = "\n".join(f"- {r}" for r in self.graph.relations_for(facts))
        messages = [
            {"role": "system", "content": (
                "You are Blank Mind, an assistant with no knowledge of your own. Answer ONLY from the numbered "
                "facts. Relations show how facts connect: 'A -> capital of -> B' means A is the capital of B, so "
                "check the direction. If the question has a relation backwards, say what is true instead. "
                "Reword into one or two natural sentences and never add information that is not in the facts. "
                "If the facts do not answer the question, reply exactly: I don't know that yet.")},
            {"role": "user", "content": f"Facts:\n{context}\n\nRelations:\n{rels or '- none'}\n\nQuestion: {question}"},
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
        if h != self._h:                      # only rebuild when the data changed
            self._h = h
            self.reload(data)
        self.vars, self.pending = dict(vars_ or {}), pending
        out = self.reply(text)
        return out, self.vars, self.pending

    # ---------- the reply ----------
    def reply(self, text):
        self.last_evidence = []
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
        direct = self.graph.answer(text)              # 4. relation lookup, including backwards questions
        if direct:
            return direct
        ev = self.evidence(text)                      # 5. RAG: similar + connected facts, then generate
        if ev:
            self.last_evidence = ev
            return self.generate(text, ev)
        for t in self.kb.templates:                   # 6. catch-all {{name}} row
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

    # ---------- learning over time ----------
    def _append(self, block):
        target = self.path / "learned.txt" if self.path.is_dir() else self.path
        old = target.read_text("utf-8") if target.exists() else ""
        target.write_text(old + ("" if not old or old.endswith("\n") else "\n") + block + "\n", "utf-8")

    def learn_text(self, text):
        """Split pasted text into sentences, skip ones we already know, store the rest as facts."""
        known = {norm(f) for f in self.kb.facts}
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if len(s.strip()) > 2]
        new = [s for s in dict.fromkeys(sents) if norm(s) not in known]
        if new:
            self._append("[Facts]\n" + "\n".join(new) + "\n[/Facts]")
            self.reload()
        return len(new), len(sents) - len(new)

    def learn_fact(self, subject, relation, obj):
        return self.learn_text(f"{subject.strip()}'s {relation.strip()} is {obj.strip()}.")

    def teach(self, question, answer):
        if any(norm(p["q"]) == norm(question) for p in self.kb.plain + self.kb.templates):
            return False
        self._append(f"{question}\n    {answer}")
        self.reload()
        return True


def main():
    ap = argparse.ArgumentParser(description="Blank Mind: graph-assisted RAG that only knows your data")
    ap.add_argument("--data", default="databases", help="a data file or a folder of .txt databases")
    ap.add_argument("--embed", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--llm", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--no-llm", action="store_true", help="retrieval only, no generation")
    ap.add_argument("--evidence", action="store_true", help="show the facts each answer was built from")
    ap.add_argument("--ask", help="answer one question and exit")
    a = ap.parse_args()
    brain = Brain(a.data, a.embed, a.llm, use_llm=not a.no_llm)

    def show(r):
        print("mind >", r)
        if a.evidence and brain.last_evidence:
            print("       evidence:", " | ".join(brain.last_evidence))

    if a.ask:
        show(brain.reply(a.ask) or "I don't know that yet.")
        return
    print("Chat with Blank Mind.  /learn subject | relation | object   /add text   /show   /quit")
    while True:
        try:
            q = input("\nyou > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"/quit", "quit", "exit"}:
            break
        if q.startswith("/learn "):
            p = [x.strip() for x in q[7:].split("|")]
            if len(p) == 3 and all(p):
                n, d = brain.learn_fact(*p)
                print("mind >", "Learned it." if n else "I already know that.")
            else:
                print("mind > Use: /learn Nepal | capital | Kathmandu")
        elif q.startswith("/add "):
            n, d = brain.learn_text(q[5:])
            print(f"mind > Learned {n} new sentence(s), skipped {d} I already knew.")
        elif q == "/show":
            for f in brain.kb.facts:
                print(" -", f)
        else:
            r = brain.reply(q)
            if r is None:
                print("mind > I don't know that yet.")
                ans = input("       Teach me the answer (Enter to skip): ").strip()
                if ans:
                    print("mind >", "Learned it. Ask me again." if brain.teach(q, ans) else "I already have that question.")
            else:
                show(r)


if __name__ == "__main__":
    main()
