from dataclasses import dataclass, field
from typing import List, Optional

from app.models import ScoredChunk
from app.providers import ABSTAIN, LLM, Embedder, is_abstention
from app.store import VectorStore


@dataclass
class AnswerResult:
    answer: str
    sources: List[ScoredChunk] = field(default_factory=list)
    retrieved: List[ScoredChunk] = field(default_factory=list)
    abstained: bool = False


class RAGChain:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        llm: LLM,
        top_k: int = 4,
        min_score: float = 0.2,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.llm = llm
        self.top_k = top_k
        self.min_score = min_score

    def retrieve(self, question: str, k: Optional[int] = None) -> List[ScoredChunk]:
        vec = self.embedder.embed([question])[0]
        return self.store.search(vec, k or self.top_k)

    def ask(self, question: str, k: Optional[int] = None) -> AnswerResult:
        retrieved = self.retrieve(question, k)
        # Cheap guard: nothing relevant retrieved -> abstain without an LLM call.
        if not retrieved or retrieved[0].score < self.min_score:
            return AnswerResult(ABSTAIN, [], retrieved, abstained=True)

        answer, used = self.llm.generate(question, retrieved)
        if is_abstention(answer):
            return AnswerResult(ABSTAIN, [], retrieved, abstained=True)

        # Sources are the real retrieved chunks, never text the model made up.
        sources = [retrieved[i - 1] for i in used] or [retrieved[0]]
        return AnswerResult(answer, sources, retrieved, abstained=False)
