"""Scores retrieval and answer quality against evals/eval_set.jsonl.

    python -m evals.run_eval                 # uses .env / env vars
    python -m evals.run_eval --min-hit-rate 0.9 --min-answer-acc 0.85

Exits non-zero if any metric is below its threshold, so CI fails on regressions.
Answer correctness: keyword match always; plus an LLM judge when PROVIDER=openai.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

from app.chain import RAGChain
from app.config import Settings, get_settings
from app.main import build_chain

EVAL_SET = Path(__file__).parent / "eval_set.jsonl"
RESULTS = Path(__file__).parent / "results.json"
SAMPLE_DOCS = Path(__file__).parent.parent / "data" / "sample_policies"

Judge = Callable[[str, str, str], bool]


def load_items(path: Path = EVAL_SET) -> List[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def keywords_match(answer: str, keywords: List[str]) -> bool:
    low = answer.lower()
    return all(k.lower() in low for k in keywords)


def make_llm_judge(settings: Settings) -> Judge:
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=settings.chat_model, temperature=0, api_key=settings.openai_api_key
    ).bind(response_format={"type": "json_object"})

    def judge(question: str, expected: str, answer: str) -> bool:
        msg = llm.invoke([
            ("system", 'Grade a candidate answer against the reference. Reply JSON: {"correct": true|false}. '
                       "Correct means it states the same facts as the reference."),
            ("human", f"Question: {question}\nReference: {expected}\nCandidate: {answer}"),
        ])
        return bool(json.loads(str(msg.content)).get("correct"))

    return judge


def run_eval(
    chain: RAGChain, items: List[dict], k: int = 4, judge: Optional[Judge] = None
) -> Dict:
    hits = rr_total = 0.0
    ans_ok = abstain_ok = 0
    n_ans = n_unans = 0
    failures = []
    for it in items:
        q = it["question"]
        retrieved = chain.retrieve(q, k)
        result = chain.ask(q, k)
        if it["expected_source"] is None:  # unanswerable: must abstain
            n_unans += 1
            if result.abstained:
                abstain_ok += 1
            else:
                failures.append({"id": it["id"], "q": q, "why": "should abstain", "answer": result.answer})
            continue
        n_ans += 1
        files = [sc.chunk.source for sc in retrieved]
        if it["expected_source"] in files:
            hits += 1
            rr_total += 1.0 / (files.index(it["expected_source"]) + 1)
        correct = (not result.abstained) and keywords_match(result.answer, it["expected_keywords"])
        if correct and judge is not None:
            correct = judge(q, it["expected_answer"], result.answer)
        if correct:
            ans_ok += 1
        else:
            failures.append({"id": it["id"], "q": q, "why": "wrong/abstained", "answer": result.answer})
    return {
        "n_answerable": n_ans,
        "n_unanswerable": n_unans,
        f"hit_rate@{k}": round(hits / n_ans, 3),
        "mrr": round(rr_total / n_ans, 3),
        "answer_accuracy": round(ans_ok / n_ans, 3),
        "abstain_accuracy": round(abstain_ok / n_unans, 3) if n_unans else 1.0,
        "failures": failures,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--min-hit-rate", type=float, default=0.90)
    ap.add_argument("--min-answer-acc", type=float, default=0.85)
    ap.add_argument("--min-abstain-acc", type=float, default=0.80)
    ap.add_argument("--docs", default=str(SAMPLE_DOCS),
                    help="folder of documents the eval questions are written against")
    args = ap.parse_args(argv)

    settings = get_settings().model_copy(update={"docs_dir": args.docs})
    chain = build_chain(settings)
    judge = make_llm_judge(settings) if settings.provider == "openai" else None
    report = run_eval(chain, load_items(), args.k, judge)
    RESULTS.write_text(json.dumps(report, indent=2), encoding="utf-8")

    checks = {
        f"hit_rate@{args.k}": args.min_hit_rate,
        "answer_accuracy": args.min_answer_acc,
        "abstain_accuracy": args.min_abstain_acc,
    }
    print(f"provider={settings.provider} store={settings.store}")
    ok = True
    for name, threshold in checks.items():
        status = "PASS" if report[name] >= threshold else "FAIL"
        ok &= status == "PASS"
        print(f"{name:<18}{report[name]:<8}(min {threshold})  {status}")
    print(f"{'mrr':<18}{report['mrr']}")
    for f in report["failures"]:
        print(f"  miss #{f['id']} [{f['why']}] {f['q']} -> {f['answer'][:80]}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
