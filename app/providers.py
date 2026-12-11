"""Embedding and LLM providers.

Production uses OpenAI via LangChain. The "fake" providers are deterministic and
offline, so tests, CI and the eval harness run without an API key.
"""
import hashlib
import json
import re
from typing import List, Optional, Protocol, Sequence, Tuple

import numpy as np

from app.config import FAKE_DIM, Settings
from app.models import ScoredChunk

ABSTAIN = "I don't know based on the provided documents."

_STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "has", "have", "how", "i", "in", "is", "it", "my", "of", "on", "or",
    "the", "to", "what", "when", "which", "who", "will", "with", "you", "me",
    "much", "many", "that", "this", "must", "should", "get", "there", "their",
}


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> List[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [_stem(w) for w in words if w not in _STOP]


class Embedder(Protocol):
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class LLM(Protocol):
    def generate(
        self, question: str, chunks: Sequence[ScoredChunk]
    ) -> Tuple[str, List[int]]:
        """Return (answer, 1-based indices of the chunks used)."""


class FakeEmbedder:
    """Hashed bag-of-words vectors. Lexical, but deterministic and free."""

    dim = FAKE_DIM

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                idx = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim
                out[row, idx] += 1.0
            norm = np.linalg.norm(out[row])
            if norm > 0:
                out[row] /= norm
        return out


class FakeLLM:
    """Extractive answerer: returns the best-matching sentence(s) from context."""

    def generate(
        self, question: str, chunks: Sequence[ScoredChunk]
    ) -> Tuple[str, List[int]]:
        q_tokens = set(tokenize(question))
        best: List[Tuple[int, int, str]] = []  # (overlap, chunk_idx, sentence)
        for idx, sc in enumerate(chunks, start=1):
            for line in re.split(r"\n|(?<=\.)\s+", sc.chunk.content):
                line = line.strip("-# \t")
                if not line:
                    continue
                overlap = len(q_tokens & set(tokenize(line)))
                best.append((overlap, idx, line))
        best.sort(key=lambda t: -t[0])
        if not best or best[0][0] < 2:
            return ABSTAIN, []
        top = [b for b in best[:1]]
        return " ".join(b[2] for b in top), sorted({b[1] for b in top})

    def propose_questions(
        self, sections: Sequence[Tuple[str, str]], n: int
    ) -> List[str]:
        return _fake_questions(sections, n)


SYSTEM_PROMPT = (
    "You answer questions about company policy using ONLY the numbered context "
    "passages. If the context does not contain the answer, set answer to "
    f"\"{ABSTAIN}\" and sources to []. Be concise. Respond with JSON: "
    '{"answer": string, "sources": [passage numbers you used]}.'
)


def build_prompt(question: str, chunks: Sequence[ScoredChunk]) -> str:
    context = "\n\n".join(
        f"[{i}] ({sc.chunk.source} - {sc.chunk.section})\n{sc.chunk.content}"
        for i, sc in enumerate(chunks, start=1)
    )
    return f"Context:\n{context}\n\nQuestion: {question}"


def parse_llm_output(raw: str, n_chunks: int) -> Tuple[str, List[int]]:
    """Parse the model's JSON reply; fall back to plain text with no sources."""
    try:
        data = json.loads(raw)
        answer = str(data.get("answer", "")).strip() or ABSTAIN
        used = [
            int(i) for i in data.get("sources", [])
            if isinstance(i, (int, float)) and 1 <= int(i) <= n_chunks
        ]
        return answer, sorted(set(used))
    except (ValueError, TypeError, AttributeError):
        return raw.strip() or ABSTAIN, []


def _interleave(groups: List[List[str]]) -> List[str]:
    """Round-robin across sections so suggestions cover the whole document."""
    out: List[str] = []
    for i in range(max((len(g) for g in groups), default=0)):
        out.extend(g[i] for g in groups if i < len(g))
    return out


def _fake_questions(sections: Sequence[Tuple[str, str]], n: int) -> List[str]:
    """Offline heuristic (no AI available).

    Natural questions come from section headings. For documents with no headings,
    fall back to questions built from each sentence's key words (clumsier, but they
    work for retrieval). Callers verify every question against the real search.
    """
    headed = [
        f"What does the document say about {h.lower()}?"
        for h, _ in sections
        if h.strip().lower() not in ("introduction", "")
    ]
    groups: List[List[str]] = []
    for heading, body in sections:
        qs: List[str] = []
        for line in re.split(r"\n|(?<=\.)\s+", body):
            line = line.strip("-# \t|")
            words = [
                w for w in re.findall(r"[A-Za-z][A-Za-z'-]+", line)
                if w.lower() not in _STOP
            ]
            if len(words) >= 3:
                qs.append("What does the document say about " + " ".join(words[:4]).lower() + "?")
        groups.append(qs)
    return list(dict.fromkeys(headed + _interleave(groups)))[: n * 3]


class OpenAIEmbedder:
    def __init__(self, settings: Settings):
        from langchain_openai import OpenAIEmbeddings

        self.dim = settings.embedding_dim
        self._emb = OpenAIEmbeddings(
            model=settings.embedding_model, api_key=settings.openai_api_key
        )

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return np.array(self._emb.embed_documents(list(texts)), dtype=np.float32)


class OpenAILLM:
    def __init__(self, settings: Settings):
        from langchain_openai import ChatOpenAI

        self._llm = ChatOpenAI(
            model=settings.chat_model,
            temperature=0,
            api_key=settings.openai_api_key,
        ).bind(response_format={"type": "json_object"})

    def generate(
        self, question: str, chunks: Sequence[ScoredChunk]
    ) -> Tuple[str, List[int]]:
        msg = self._llm.invoke(
            [("system", SYSTEM_PROMPT), ("human", build_prompt(question, chunks))]
        )
        return parse_llm_output(str(msg.content), len(chunks))

    def propose_questions(
        self, sections: Sequence[Tuple[str, str]], n: int
    ) -> List[str]:
        text = "\n\n".join(f"## {h}\n{b}" for h, b in sections)[:8000]
        msg = self._llm.invoke([
            ("system",
             f"Write {n * 2} distinct, natural questions a reader could ask that this document "
             "answers directly. Vary the topics; each must be answerable from the text alone; "
             'no yes/no questions. Respond with JSON: {"questions": [string, ...]}.'),
            ("human", text),
        ])
        try:
            qs = json.loads(str(msg.content)).get("questions", [])
        except (ValueError, AttributeError):
            return []
        return [q.strip() for q in qs if isinstance(q, str) and 3 <= len(q.strip()) <= 500]


def build_providers(settings: Settings) -> Tuple[Embedder, LLM]:
    if settings.provider == "openai":
        key = settings.openai_api_key.strip()
        if not key or key.upper().startswith(("SK-REPLACE", "YOUR", "SK-XXX")):
            raise RuntimeError(
                "PROVIDER=openai needs a real OPENAI_API_KEY in .env "
                "(it is empty or still the placeholder)."
            )
        return OpenAIEmbedder(settings), OpenAILLM(settings)
    return FakeEmbedder(), FakeLLM()


def is_abstention(answer: Optional[str]) -> bool:
    return not answer or answer.strip().lower().startswith("i don't know")
