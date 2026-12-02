"""LLM fallback / reasoner (guide section 12.1 step 5b, 13.7, 15.9).

* AnthropicLLM  - used automatically when ANTHROPIC_API_KEY is set (pip install anthropic).
* OfflineReasoner - deterministic, regex-based stand-in so the POC runs without any key. It is deliberately
  simple; its only job is to exercise the fallback -> validate -> upsert -> rerun path.
Both obey the same contract and every proposal is validated against the source sentence by the caller.
Calls are budgeted per day and cached by chunk hash (12.8 cost creep).
"""
from __future__ import annotations

import json
import os
import re

from .util import sha

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def sentences(text: str) -> list[tuple[int, int, str]]:
    out, pos = [], 0
    for part in SENT_SPLIT.split(text):
        if not part.strip():
            continue
        i = text.find(part, pos)
        out.append((i, i + len(part), part))
        pos = i + len(part)
    return out


def sentence_of(text: str, a: int, b: int) -> tuple[int, int, str] | None:
    for s0, s1, s in sentences(text):
        if s0 <= a and b <= s1:
            return s0, s1, s
    return None


def supported_by(text: str, head: str, tail: str) -> str | None:
    """12.8: both ends of a proposed triple must occur in ONE source sentence; returns that sentence (the span)."""
    for _, _, s in sentences(text):
        if head.lower() in s.lower() and tail.lower() in s.lower():
            return s
    return None


class BaseReasoner:
    name = "base"
    calls = 0
    budget = 200
    cache: dict = {}

    def can_call(self) -> bool:
        return self.calls < self.budget

    def extract(self, chunk_text: str, entities: list[dict], ent_labels: list[str], rel_labels: list[str]) -> dict:
        raise NotImplementedError

    def choose(self, mention_text: str, ctx, candidates: list[dict]) -> str | None:
        return None

    def judge(self, sentence: str, head: str, relation: str, tail: str) -> bool | None:
        return None


_VERBS = [   # (regex, relation, description, head_types, tail_types, is_new_label)
    (r"\b(joined|works? (?:at|for)|employed (?:at|by))\b", "works at", "", ["person"], ["organization"], False),
    (r"\b(reports? to)\b", "reports to", "", ["person"], ["person"], False),
    (r"\b(approved|signed off(?: on)?)\b", "approved", "", ["person", "organization"], ["budget", "campaign", "document"], False),
    (r"\b(manages?|leads?|heads?|owns?)\b", "manages", "", ["person"], ["organization", "campaign", "budget"], False),
    (r"\b(is|are) (?:based|located) in\b", "located in", "", ["organization"], ["location"], False),
    (r"\b(attended|will attend|hosted|organi[sz]ed)\b", "attended", "Person attended or organised an event", ["person"], ["event"], True),
    (r"\b(funds?|funded|sponsors?|sponsored)\b", "funds", "Organization funds a campaign, event or product", ["organization"], ["campaign", "event", "product"], True),
]


class OfflineReasoner(BaseReasoner):
    name = "offline-rules"

    def extract(self, chunk_text, entities, ent_labels, rel_labels):
        triples, new_labels = [], {}
        self.calls += 1
        for s0, s1, s in sentences(chunk_text):
            in_s = [e for e in entities if s0 <= e["start"] and e["end"] <= s1 and e["label"] != "date"]
            for rx, rel, desc, ht, tt, is_new in _VERBS:
                m = re.search(rx, s, re.I)
                if not m:
                    continue
                vpos = s0 + m.start()
                heads = [e for e in in_s if e["end"] <= vpos]
                tails = [e for e in in_s if e["start"] >= s0 + m.end()]
                if heads and tails:
                    h, t = heads[-1], tails[0]
                    triples.append(dict(head=h["text"], head_type=h["label"], relation=rel, tail=t["text"],
                                        tail_type=t["label"], confidence=0.7))
                    if is_new:
                        new_labels[rel] = dict(name=rel, description=desc, head_types=ht, tail_types=tt)
        return dict(triples=triples, new_relation_types=list(new_labels.values()))


class AnthropicLLM(BaseReasoner):
    name = "anthropic"

    def __init__(self, model: str = "claude-haiku-5-5", budget: int = 200):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model, self.budget = model, budget
        self.cache = {}

    def _ask(self, system: str, user: str) -> dict | None:
        key = sha(system + user)
        if key in self.cache:
            return self.cache[key]
        if not self.can_call():
            return None
        self.calls += 1
        r = self.client.messages.create(model=self.model, max_tokens=1200, system=system,
                                        messages=[{"role": "user", "content": user}])
        txt = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        m = re.search(r"\{.*\}", txt, re.S)
        out = json.loads(m.group(0)) if m else None
        self.cache[key] = out
        return out

    def extract(self, chunk_text, entities, ent_labels, rel_labels):
        sys = ("Extract factual relations from the text. Reply with JSON only: "
               '{"triples":[{"head":str,"head_type":str,"relation":str,"tail":str,"tail_type":str,"confidence":0-1}],'
               '"new_relation_types":[{"name":str,"description":str,"head_types":[str],"tail_types":[str]}]}. '
               "Head and tail must be exact substrings of the text. Prefer the given relation labels; propose a new one "
               "only when none fits. Never invent facts.")
        usr = f"Entity types: {ent_labels}\nRelation types: {rel_labels}\nKnown entities: {[e['text'] for e in entities]}\nText:\n{chunk_text}"
        return self._ask(sys, usr) or dict(triples=[], new_relation_types=[])

    def choose(self, mention_text, ctx, candidates):
        sys = 'Pick which candidate entity the mention refers to. JSON only: {"id": "<candidate id or null>", "evidence": "<why>"}. Use null if unsure.'
        out = self._ask(sys, json.dumps(dict(mention=mention_text, text=ctx.chunk_text, candidates=candidates)))
        return out.get("id") if out else None

    def judge(self, sentence, head, relation, tail):
        sys = 'Does the sentence state this fact? JSON only: {"supported": true|false}.'
        out = self._ask(sys, f"Sentence: {sentence}\nFact: {head} | {relation} | {tail}")
        return bool(out.get("supported")) if out else None


class GroqLLM(AnthropicLLM):
    """Groq (OpenAI-compatible HTTP API). Reuses the prompts of AnthropicLLM; only the transport differs."""
    name = "groq"

    def __init__(self, model: str | None = None, budget: int = 200):
        self.key = os.environ["GROQ_API_KEY"]
        self.model = model or os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
        self.budget, self.cache = budget, {}

    def _ask(self, system: str, user: str) -> dict | None:
        import urllib.request
        key = sha(system + user)
        if key in self.cache:
            return self.cache[key]
        if not self.can_call():
            return None
        self.calls += 1
        body = json.dumps(dict(model=self.model, temperature=0, response_format={"type": "json_object"},
                               messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])).encode()
        req = urllib.request.Request("https://api.groq.com/openai/v1/chat/completions", data=body, headers={
            "Authorization": f"Bearer {self.key}", "Content-Type": "application/json", "User-Agent": "gliner-relex-poc"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                txt = json.loads(resp.read())["choices"][0]["message"]["content"]
            out = json.loads(txt)
        except Exception as exc:
            print(f"[llm] groq call failed ({exc.__class__.__name__}: {str(exc)[:80]})")
            out = None
        self.cache[key] = out
        return out


def make_reasoner(budget: int = 200) -> BaseReasoner:
    if os.environ.get("GROQ_API_KEY"):
        return GroqLLM(budget=budget)
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return AnthropicLLM(budget=budget)
        except Exception as exc:
            print(f"[llm] anthropic unavailable ({exc.__class__.__name__}); using offline rules")
    r = OfflineReasoner()
    r.budget = budget
    return r
