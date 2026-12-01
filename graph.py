"""Tiny knowledge graph for Blank Mind (pure Python, no dependencies).

Plain sentences become (subject, relation, object) edges, for example
  "Kathmandu is the capital of Nepal."  ->  Kathmandu --capital of--> Nepal
Every edge remembers the sentence it came from, so answers can show evidence.
"""
import re
from collections import defaultdict, deque
from difflib import SequenceMatcher

REL = (r"capital(?: city)?|largest city|biggest city|highest mountain|president|prime minister|"
       r"leader|king|queen|currency|official language|language|founder")


def _n(s):
    s = s.lower().replace("\u2019", "'").replace("'", " ")
    s = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s)).strip()
    return re.sub(r"^(the|a|an) ", "", s)


def _rel(r):
    return re.sub(r" city$", "", r.lower().strip()) + " of"


def extract(sentence, last=None):
    """Rule-based triple extraction. `last` is the previous subject, used for 'Its capital is X'."""
    s = sentence.strip().rstrip(".!? ").replace("\u2019", "'")
    m = re.match(rf"^(.+?) is (?:itself )?(?:an? |the )?({REL}) of (.+)$", s, re.I)
    if m:
        return [(m[1], _rel(m[2]), m[3])]
    m = re.match(r"^(?:its|their) ([a-z ]+?) is (.+)$", s, re.I)
    if m and last:
        return [(m[2], _rel(m[1]), last)]
    m = re.match(r"^(.+?)'s ([a-z ]+?) is (.+)$", s, re.I)
    if m:
        return [(m[3], _rel(m[2]), m[1])]
    m = re.match(r"^(.+?) is an? (.+?) (?:located |situated )?in (.+)$", s, re.I)
    if m:
        return [(m[1], "is a", m[2]), (m[1], "located in", m[3])]
    m = re.match(r"^(.+?) is (?:located |situated |found )?(?:in|within|near) (.+)$", s, re.I)
    if m:
        return [(m[1], "located in", m[2])]
    m = re.match(r"^(.+?) is an? (.+)$", s, re.I)
    if m:
        return [(m[1], "is a", m[2])]
    m = re.match(r"^(.+?) (has|have|contains|includes|borders) (.+)$", s, re.I)
    if m:
        return [(m[1], m[2].lower(), m[3])]
    return []


class Graph:
    def __init__(self):
        self.edges, self.index, self.last, self._seen = [], defaultdict(list), None, set()

    def add(self, sentence):
        key = _n(sentence)
        if key in self._seen:                       # duplicate sentence
            return []
        self._seen.add(key)
        triples = extract(sentence, self.last)
        if re.match(r"^(its|their)\b", sentence.strip(), re.I):     # a guessed "Its capital is X" must not
            triples = [t for t in triples if not any(                 # contradict what is already known
                e["a"].lower() == t[0].strip().lower() and e["r"] == t[1] for e in self.edges)]
        for a, r, b in triples:
            e = {"a": a.strip(), "r": r, "b": b.strip(), "src": sentence.strip()}
            self.edges.append(e)
            for ent in ((a,) if r == "is a" else (a, b)):
                if len(ent.split()) <= 4:
                    self.index[_n(ent)].append(e)
        if triples and not re.match(r"^(its|their)\b", sentence.strip(), re.I):
            self.last = triples[0][0].strip()
        return triples

    def entities_in(self, text):
        """Entities named in `text`, tolerant of small typos."""
        q = _n(text)
        toks, found = q.split(), []
        for ent in self.index:
            n = len(ent.split())
            if re.search(rf"\b{re.escape(ent)}\b", q):
                found.append(ent)
                continue
            for i in range(len(toks) - n + 1):
                if SequenceMatcher(None, " ".join(toks[i:i + n]), ent).ratio() >= 0.84:
                    found.append(ent)
                    break
        return found

    def neighbors(self, ents, hops=2, limit=8):
        """Edges around the entities, walking outward up to `hops` steps."""
        seen_e, seen_n, out = set(), set(ents), []
        dq = deque((e, 0) for e in ents)
        while dq and len(out) < limit:
            ent, d = dq.popleft()
            for e in self.index.get(ent, []):
                if id(e) in seen_e:
                    continue
                seen_e.add(id(e))
                out.append(e)
                if d + 1 < hops:
                    for x in (_n(e["a"]), _n(e["b"])):
                        if x not in seen_n and x in self.index:
                            seen_n.add(x)
                            dq.append((x, d + 1))
        return out

    @staticmethod
    def sentences(edges):
        out = []
        for e in edges:
            if e["src"] not in out:
                out.append(e["src"])
        return out

    def relations_for(self, sentences):
        keep, out = set(sentences), []
        for e in self.edges:
            line = f"{e['a']} -> {e['r']} -> {e['b']}"
            if e["src"] in keep and line not in out:
                out.append(line)
        return out

    def answer(self, question):
        """Direct relation lookups that need no language model, including reversed questions."""
        q = _n(question)
        for e in self.edges:
            if not e["r"].endswith(" of"):
                continue
            if f"{_n(e['r'])} {_n(e['b'])}" in q:                       # capital of Nepal
                return f"{e['a']} is the {e['r']} {e['b']}."
        for e in self.edges:
            if e["r"].endswith(" of") and f"{_n(e['r'])} {_n(e['a'])}" in q:   # capital of Kathmandu
                return f"{e['a']} is itself the {e['r']} {e['b']}."
        return None
