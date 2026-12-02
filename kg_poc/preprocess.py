"""Step 1-2 of the pipeline (guide section 8): clean and chunk emails, chats and PDFs.

* Emails: headers -> sender/recipients/date, drop quoted replies and signatures, "I" -> sender.
* Chats: every line keeps its speaker; "I/me/my" become the speaker, "you" becomes the other party (pronouns, section 9).
* PDFs: extract by section, drop repeated headers/footers/page numbers, tables handled separately.
* Chunks are 150-250 words with a small overlap and carry absolute character offsets for idempotent mention ids.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from email import policy
from email.parser import Parser
from email.utils import getaddresses, parsedate_to_datetime
from pathlib import Path


@dataclass
class Participant:
    name: str
    email: str = ""
    role: str = ""            # sender | recipient | speaker


@dataclass
class Document:
    id: str
    source: str               # email | chat | pdf
    text: str
    ts: str                   # ISO date of the document (used to resolve relative dates, 14.7)
    sender: Participant | None = None
    recipients: list = field(default_factory=list)
    subject: str = ""
    tables: list = field(default_factory=list)
    sections: list = field(default_factory=list)     # (start, end) spans in text
    path: str = ""


@dataclass
class Chunk:
    doc_id: str
    idx: int
    text: str
    start: int                 # absolute char offset in Document.text
    end: int


# ------------------------------------------------------------------ emails
_QUOTE_HDR = re.compile(r"^(On .{5,120} wrote:|-{2,}\s*Original Message\s*-{2,}|From:.*Sent:.*|_{5,})\s*$", re.I)
_SIG_START = re.compile(r"^(--\s*$|regards,?|best regards,?|thanks,?|thank you,?|warm regards,?|sent from my)", re.I)


def _strip_email_body(body: str) -> str:
    out = []
    for line in body.splitlines():
        s = line.strip()
        if _QUOTE_HDR.match(s):
            break                                   # everything below is a quoted reply
        if s.startswith(">"):
            continue
        if _SIG_START.match(s):
            break                                   # signature block
        out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def _short_name(name: str, email: str) -> str:
    if name:
        return name.strip().strip('"')
    local = email.split("@")[0]
    return " ".join(p.capitalize() for p in re.split(r"[._\-]", local) if p)


def parse_email(path: Path) -> Document:
    msg = Parser(policy=policy.default).parsestr(path.read_text(encoding="utf-8"))
    body = msg.get_body(preferencelist=("plain",))
    raw = body.get_content() if body else str(msg.get_payload())
    sender_pairs = getaddresses([msg.get("From", "")])
    sender = Participant(_short_name(*sender_pairs[0]) if sender_pairs else "", sender_pairs[0][1] if sender_pairs else "", "sender")
    recips = [Participant(_short_name(n, e), e, "recipient")
              for n, e in getaddresses(msg.get_all("To", []) + msg.get_all("Cc", [])) if e or n]
    try:
        ts = parsedate_to_datetime(msg.get("Date")).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        ts = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    text = _strip_email_body(raw)
    text = _replace_pronouns(text, speaker=sender.name, other=recips[0].name if len(recips) == 1 else None)
    return Document(path.stem, "email", text, ts, sender, recips, msg.get("Subject", ""), sections=[(0, len(text))], path=str(path))


# ------------------------------------------------------------------ chats
_CHAT_LINE = re.compile(r"^\s*(?:\[(?P<ts>[^\]]+)\]\s*)?(?P<who>[A-Za-z][\w .'\-]{0,40}?):\s+(?P<msg>.+)$")


def _replace_pronouns(text: str, speaker: str, other: str | None) -> str:
    if speaker:
        text = re.sub(r"\bI['’]m\b", f"{speaker} is", text)
        text = re.sub(r"\bI['’]ll\b", f"{speaker} will", text)
        text = re.sub(r"\bI['’]ve\b", f"{speaker} has", text)
        text = re.sub(r"\bI\b", speaker, text)
        text = re.sub(r"\bme\b", speaker, text)
        text = re.sub(r"\bmy\b", f"{speaker}'s", text, flags=re.I)
    if other:
        text = re.sub(r"\byou\b", other, text, flags=re.I)
        text = re.sub(r"\byour\b", f"{other}'s", text, flags=re.I)
    return text


def parse_chat(path: Path) -> Document:
    lines, speakers, first_ts = [], [], None
    for raw in path.read_text(encoding="utf-8").splitlines():
        m = _CHAT_LINE.match(raw)
        if not m:
            continue
        who, msg = m.group("who").strip(), m.group("msg").strip()
        if first_ts is None and m.group("ts"):
            first_ts = m.group("ts")
        if who not in speakers:
            speakers.append(who)
        other = next((s for s in speakers if s != who), None)
        if other is None and len(speakers) == 1:
            other = None
        lines.append((who, msg))
    out = []
    for who, msg in lines:
        other = next((s for s in speakers if s != who), None) if len(speakers) == 2 else None
        out.append(f"{who}: {_replace_pronouns(msg, who, other)}")
    text = "\n".join(out)
    ts = "2026-01-01T00:00:00Z"
    if first_ts:
        for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d", "%d/%m/%Y %H:%M"):
            try:
                ts = datetime.strptime(first_ts.strip(), fmt).strftime("%Y-%m-%dT%H:%M:%SZ"); break
            except ValueError:
                pass
    doc = Document(path.stem, "chat", text, ts, Participant(speakers[0], role="speaker") if speakers else None,
                   [Participant(s, role="speaker") for s in speakers[1:]], path=str(path), sections=[(0, len(text))])
    return doc


# ------------------------------------------------------------------ pdf
_HEADING = re.compile(r"^(\d+(\.\d+)*[.)]?\s+)?[A-Z][A-Za-z0-9 &/\-]{2,60}$")


def parse_pdf(path: Path, ts: str | None = None) -> Document:
    from pypdf import PdfReader
    pages = [(p.extract_text() or "").splitlines() for p in PdfReader(str(path)).pages]
    # repeated header/footer lines: appear (edges of the page) on >50% of pages
    edge_count: dict[str, int] = {}
    for lines in pages:
        for l in {x.strip() for x in lines[:2] + lines[-2:] if x.strip()}:
            edge_count[l] = edge_count.get(l, 0) + 1
    repeated = {l for l, c in edge_count.items() if len(pages) > 1 and c > len(pages) / 2}
    kept, tables = [], []
    for lines in pages:
        for l in lines:
            s = l.strip()
            if not s or s in repeated or re.fullmatch(r"(page\s*)?\d+(\s*of\s*\d+)?", s, re.I):
                continue
            if "|" in s or "\t" in s or len(re.findall(r"\s{3,}", s)) >= 2:
                tables.append(s)                 # tables are handled separately, never fed as prose
                continue
            kept.append(s)
    # sections by heading
    sections, cur = [], []
    for s in kept:
        if _HEADING.match(s) and not s.endswith(".") and len(s.split()) <= 8 and cur:
            sections.append(" ".join(cur)); cur = []
        elif _HEADING.match(s) and not cur:
            continue
        else:
            cur.append(s)
    if cur:
        sections.append(" ".join(cur))
    text, spans = "", []
    for sec in sections:
        start = len(text)
        text += sec + "\n\n"
        spans.append((start, start + len(sec)))
    ts = ts or datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%dT%H:%M:%SZ")
    return Document(path.stem, "pdf", text.rstrip(), ts, tables=tables, sections=spans, path=str(path))


def load_document(path: Path) -> Document:
    ext = path.suffix.lower()
    if ext == ".eml":
        return parse_email(path)
    if ext == ".pdf":
        return parse_pdf(path)
    if ext == ".txt":
        head = path.read_text(encoding="utf-8")[:400]
        return parse_email(path) if re.match(r"^(From|Subject|To|Date):", head) else parse_chat(path)
    raise ValueError(f"unsupported file {path}")


# ------------------------------------------------------------------ chunking
def chunk_document(doc: Document, max_words: int = 180, overlap: int = 30) -> list[Chunk]:
    chunks, idx = [], 0
    spans = doc.sections or [(0, len(doc.text))]
    for s0, s1 in spans:
        words = [(m.start() + s0, m.end() + s0) for m in re.finditer(r"\S+", doc.text[s0:s1])]
        i = 0
        while i < len(words):
            win = words[i:i + max_words]
            a, b = win[0][0], win[-1][1]
            chunks.append(Chunk(doc.id, idx, doc.text[a:b], a, b)); idx += 1
            if i + max_words >= len(words):
                break
            i += max_words - overlap
    return chunks
