from app.models import Chunk, ScoredChunk
from app.providers import ABSTAIN, build_prompt, is_abstention, parse_llm_output


def test_answers_with_real_source(chain):
    r = chain.ask("How many days of annual leave do I get per year?")
    assert not r.abstained and "24" in r.answer
    assert r.sources and r.sources[0].chunk.source == "leave_policy.md"


def test_abstains_when_unrelated(chain):
    r = chain.ask("What is the stock option vesting schedule?")
    assert r.abstained and r.answer == ABSTAIN and r.sources == []


def test_sources_are_subset_of_retrieved(chain):
    r = chain.ask("What is the hotel cost limit per night?")
    retrieved_ids = {s.chunk.id for s in r.retrieved}
    assert all(s.chunk.id in retrieved_ids for s in r.sources)


def test_retrieval_respects_k(chain):
    assert len(chain.retrieve("expense receipts", k=2)) == 2


def test_parse_valid_json():
    ans, used = parse_llm_output('{"answer": "24 days", "sources": [2, 1, 9]}', 3)
    assert ans == "24 days" and used == [1, 2]  # out-of-range index dropped


def test_parse_falls_back_on_plain_text():
    ans, used = parse_llm_output("just text", 3)
    assert ans == "just text" and used == []


def test_prompt_numbers_passages():
    c = ScoredChunk(Chunk("id", "a.md", "Sec", "Body"), 0.9)
    p = build_prompt("Q?", [c])
    assert "[1] (a.md - Sec)" in p and "Question: Q?" in p


def test_is_abstention():
    assert is_abstention(ABSTAIN) and is_abstention("") and not is_abstention("24 days")
