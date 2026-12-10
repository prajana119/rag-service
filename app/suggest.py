"""Recommended questions for a document.

Candidates come from the LLM (or an offline heuristic). Every candidate is then
run through the real search + answer pipeline, and only questions that get a cited
answer *from that document* are kept. So a suggestion is never a dead end.
"""
from typing import List

from app.chain import RAGChain
from app.ingest import split_sections


def suggest_questions(chain: RAGChain, source: str, text: str, n: int = 3) -> List[str]:
    propose = getattr(chain.llm, "propose_questions", None)
    if propose is None:
        return []
    candidates = propose(split_sections(text), n)

    verified: List[str] = []
    seen = set()
    for q in candidates:
        key = q.lower().rstrip("?").strip()
        if key in seen:
            continue
        seen.add(key)
        result = chain.ask(q)
        if (
            not result.abstained
            and result.sources
            and result.sources[0].chunk.source == source
        ):
            verified.append(q)
            if len(verified) >= n:
                break
    return verified
