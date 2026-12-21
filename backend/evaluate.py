"""RAG evaluation and saved-score calibration; no production writes or re-indexing."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import sqlite3
import subprocess
import sys
from time import perf_counter

import config

ROOT = Path(__file__).resolve().parent
KINDS = ("direct", "synthesis", "conversation", "out_of_scope")
TIMINGS = ("embedding_ms", "retrieval_ms", "first_token_ms", "generation_ms", "total_ms")


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_dataset(data):
    if data.get("schema_version") != 1 or not data.get("version"):
        raise ValueError("Dataset needs schema_version=1 and version.")
    ids = set()
    for item in data["samples"]:
        if not isinstance(item.get("id"), str) or item["id"] in ids:
            raise ValueError("Missing/duplicate sample ID.")
        ids.add(item["id"])
        if item.get("kind") not in KINDS or item.get("split") not in ("calibration", "evaluation"):
            raise ValueError(f"Invalid kind/split: {item['id']}")
        if item.get("status") not in ("verified", "needs_verification"):
            raise ValueError(f"Invalid verification status: {item['id']}")
        if item["status"] != "verified":
            continue
        if item.get("expected") not in ("answer", "refuse") or not item.get("key_points"):
            raise ValueError(f"Missing reference rubric: {item['id']}")
        if not isinstance(item.get("question"), str) or not item["question"].strip():
            raise ValueError(f"Missing question: {item['id']}")
        if item["expected"] == "answer" and not item.get("evidence"):
            raise ValueError(f"Answer without evidence: {item['id']}")
        if item["expected"] == "refuse" and not item.get("absence_reason"):
            raise ValueError(f"Refusal without corpus review: {item['id']}")
        for key in item["evidence"]:
            if key not in data["evidence"]:
                raise ValueError(f"Unknown evidence: {key}")
        history = item.get("history", [])
        if len(history) % 2 or any(
            msg.get("role") != ("user" if pos % 2 == 0 else "assistant")
            or not isinstance(msg.get("content"), str) or not msg["content"].strip()
            for pos, msg in enumerate(history)
        ):
            raise ValueError(f"History must contain complete user/assistant turns: {item['id']}")
        if item["kind"] == "conversation" and not history:
            raise ValueError(f"Missing conversation fixture: {item['id']}")


def mean(values):
    return sum(values) / len(values) if values else None


def percentile(values, fraction):
    """Linear interpolation at (n-1)*fraction; null for an empty population."""
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def retrieval_metrics(sources, relevant):
    relevant = set(relevant)
    ids = [item["id"] for item in sources]
    hits = relevant.intersection(ids)
    first = next((rank for rank, pid in enumerate(ids, 1) if pid in relevant), None)
    return {"recall_at_k": len(hits) / len(relevant),
            "reciprocal_rank": 1 / first if first else 0,
            "relevant_source_rate": len(hits) / len(ids) if ids else 0,
            "hit": bool(hits), "expected_chunk_ids": sorted(relevant)}


def saved_selection(candidates, threshold):
    """Replay only the deterministic dedup/threshold rule on saved FAISS scores."""
    unique, seen = [], set()
    for item in candidates:
        key = (item["source"].get("document_id"), item["source"]["text"])
        if key not in seen:
            seen.add(key)
            unique.append(item)
    kept = [item for item in unique if threshold is None or item["score"] >= threshold]
    return [item["source"] for item in kept], {
        "threshold": threshold, "candidate_count": len(candidates), "before_count": len(unique),
        "after_count": len(kept), "removed_count": len(unique) - len(kept),
        "duplicate_count": len(candidates) - len(unique), "early_refusal": not kept,
        "reason": None if kept else ("below_threshold" if unique else "no_candidates"),
    }


def observed_filtering(row):
    if "filtering" in row:
        return row["filtering"]
    # M6 compatibility: sources were already observed, not guessed from answer keywords.
    _, details = saved_selection(row.get("candidates", []), None)
    after = len(row["retrieved_sources"])
    details.update(after_count=after, removed_count=details["before_count"] - after,
                   early_refusal=after == 0, reason="legacy_no_sources" if after == 0 else None)
    return details


def parse_threshold(value):
    if value.lower() == "off":
        return None
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Threshold must be 'off' or a number in [-1, 1].") from exc
    if not math.isfinite(number) or not -1 <= number <= 1:
        raise argparse.ArgumentTypeError("Threshold must be finite and in [-1, 1].")
    return number


def sweep_saved(arguments, data):
    """Analyze existing calibration JSON only; never import pipeline or call a model."""
    source = read_json(arguments.sweep_from)
    meta = source["metadata"]
    if meta["split"] != "calibration" or meta["dataset_sha256"] != digest(data):
        raise ValueError("Sweep requires calibration results matching this exact dataset.")
    if meta["config"]["MIN_RETRIEVAL_SCORE"] is not None:
        raise ValueError("Sweep requires an unfiltered M6 run with all raw top-K candidates.")
    if meta["config"].get("QUERY_REWRITE_ENABLED", False):
        raise ValueError("Threshold calibration uses rewrite-OFF scores; keep M7 calibration independent.")
    expected = [item for item in data["samples"] if item["split"] == "calibration"]
    rows = source["results"]
    if [r["id"] for r in rows] != [r["id"] for r in expected] or meta["selected_ids"] != [r["id"] for r in rows]:
        raise ValueError("Sweep requires the complete calibration split in dataset order.")
    for row, sample in zip(rows, expected):
        if row["status"] != "ok" or row["split"] != "calibration" or sample["status"] != "verified":
            raise ValueError("Sweep requires all calibration samples verified and completed.")
        for key in ("kind", "expected", "question", "history", "evidence"):
            if row[key] != sample[key]:
                raise ValueError(f"Saved sample differs from dataset: {row['id']} {key}")
        if not row.get("candidates") or len(row["candidates"]) != meta["config"]["TOP_K"]:
            raise ValueError(f"Incomplete saved top-K candidates: {row['id']}")
        scores = [item["score"] for item in row["candidates"]]
        if any(type(score) not in (int, float) or not math.isfinite(score) or not -1 <= score <= 1
               for score in scores) or scores != sorted(scores, reverse=True):
            raise ValueError(f"Invalid saved cosine scores/ranking: {row['id']}")
        if row["expected"] == "answer" and not (row.get("retrieval") or {}).get("expected_chunk_ids"):
            raise ValueError(f"Missing expected chunk IDs: {row['id']}")
        unfiltered, _ = saved_selection(row["candidates"], None)
        if [p["id"] for p in unfiltered] != [p["id"] for p in row["retrieved_sources"]]:
            raise ValueError(f"Source run was filtered or raw scores are incomplete: {row['id']}")
    scores = [item["score"] for row in rows for item in row["candidates"]]
    if arguments.thresholds:
        thresholds = [parse_threshold(value.strip()) for value in arguments.thresholds.split(",")]
    else:
        # A reproducible 0.01 grid covering observed scores, not a hand-picked cutoff.
        low, high = math.floor(min(scores) * 100), math.ceil(max(scores) * 100)
        thresholds = [number / 100 for number in range(low, high + 1)]
    thresholds = [None, *sorted(set(t for t in thresholds if t is not None))]
    distribution = {}
    for label in ("relevant", "other_in_scope", "out_of_scope"):
        values = []
        for row in rows:
            relevant = set((row.get("retrieval") or {}).get("expected_chunk_ids", []))
            for item in row["candidates"]:
                category = ("out_of_scope" if row["expected"] == "refuse" else
                            "relevant" if item["source"]["id"] in relevant else "other_in_scope")
                if category == label:
                    values.append(item["score"])
        distribution[label] = {"n": len(values), "min": min(values) if values else None,
                               "p50": percentile(values, .5), "max": max(values) if values else None,
                               "mean": mean(values)}
    results = []
    for threshold in thresholds:
        replay = []
        for row in rows:
            sources, filtering = saved_selection(row["candidates"], threshold)
            # Never copy historical LLM answers/reviews/latencies to a hypothetical filtering run.
            replay.append({**row, "retrieved_sources": sources, "filtering": filtering,
                           "retrieval": retrieval_metrics(sources, row["retrieval"]["expected_chunk_ids"])
                           if row["expected"] == "answer" else None,
                           "answer": None, "truncated": None, "context_sources": None, "citations": None,
                           "review": {}, "llm_called": None, "ollama_timings_ns": None,
                           "timings": {key: None for key in TIMINGS}})
        results.append({"threshold": threshold, "summary": summarize(replay),
                        "questions": [{"id": row["id"], "kind": row["kind"], "expected": row["expected"],
                                       "top1_score": row["candidates"][0]["score"],
                                       "kept_ids": [p["id"] for p in row["retrieved_sources"]],
                                       "retrieval": row["retrieval"], "filtering": row["filtering"]}
                                      for row in replay]})
    baseline = results[0]["summary"]
    eligible = [result for result in results[1:] if all(
        result["summary"][group][metric] == baseline[group][metric]
        for group in ("all", "direct", "synthesis", "conversation")
        for metric in ("recall_at_k", "hit_rate_at_k"))
        and result["summary"]["all"]["filtering"]["false_early_refusal_rate"] == 0]
    best = max(eligible, key=lambda r: (
        r["summary"]["all"]["relevant_source_rate"],
        r["summary"]["all"]["filtering"]["correct_early_refusal_rate"], -r["threshold"])) if eligible else None
    return {"analysis_type": "threshold_sweep", "schema_version": 1,
            "metadata": {"source_path": str(arguments.sweep_from.resolve()),
                         "source_sha256": hashlib.sha256(arguments.sweep_from.read_bytes()).hexdigest(),
                         "source_metadata": meta, "offline_replay_only": True,
                         "latency_note": "No new retrieval/generation/timing measured; latency fields are null."},
            "score_distribution": distribution, "thresholds": results,
            "recommendation": {"candidate_threshold": best["threshold"] if best else None,
                               "selection_rule": "Preserve Recall/Hit in every answer group, zero false early "
                                                 "refusal; maximize Relevant Rate, then correct early refusal; "
                                                 "choose lower threshold on ties.",
                               "default_enabled": False,
                               "limitation": "Calibration fit only; small sample, overlapping score ranges, "
                                             "and no independent verification. Does not change config."}}


def summarize(rows):
    result = {}
    for group in ("all", *KINDS):
        subset = [row for row in rows if group == "all" or row["kind"] == group]
        ok = [row for row in subset if row["status"] == "ok"]
        retrieval = [row["retrieval"] for row in ok if row["retrieval"] is not None]
        filtering = [(row, observed_filtering(row)) for row in ok]
        negatives = [f for row, f in filtering if row["expected"] == "refuse"]
        positives = [f for row, f in filtering if row["expected"] == "answer"]
        reviewed = []
        for row in ok:
            review = row.get("review", {})
            if not review.get("reviewer"):
                continue
            flags = review.get("key_points_met", [])
            if len(flags) != len(row["key_points"]) or any(
                flag is not None and type(flag) is not bool for flag in flags
            ):
                raise ValueError(f"Invalid review key_points_met: {row['id']}")
            for key in ("refused", "grounded", "conversation_resolved", "citations_supported"):
                if review.get(key) is not None and type(review[key]) is not bool:
                    raise ValueError(f"Invalid review {key}: {row['id']}")
            if row.get("answer") is not None and not row.get("truncated"):
                reviewed.append(row)
        refusals = [r for r in reviewed if r["expected"] == "refuse" and type(r["review"].get("refused")) is bool]
        answers = [r for r in reviewed if r["expected"] == "answer" and type(r["review"].get("refused")) is bool]
        points = [r for r in reviewed if r["expected"] == "answer"
                  and all(type(flag) is bool for flag in r["review"]["key_points_met"])]
        conversations = [r for r in points if r["kind"] == "conversation"
                         and type(r["review"].get("conversation_resolved")) is bool
                         and type(r["review"].get("grounded")) is bool
                         and type(r["review"].get("refused")) is bool]
        cited = [r for r in ok if r.get("citations") is not None]
        citation_count = sum(r["citations"]["count"] for r in cited)
        valid_citation_count = sum(r["citations"]["valid_count"] for r in cited)
        citation_needed = [r for r in cited if r["expected"] == "answer" and not r.get("truncated")]
        citation_reviews = [r for r in reviewed if r.get("citations") is not None
                            and r["citations"]["valid_count"] > 0
                            and type(r["review"].get("citations_supported")) is bool]
        latency = {}
        for phase in ("all", "first_request", "subsequent_request"):
            population = [r for r in ok if phase == "all" or r["phase"] == phase]
            latency[phase] = {}
            for key in TIMINGS:
                values = [r["timings"][key] for r in population if r["timings"].get(key) is not None]
                latency[phase][key] = {"n": len(values), "mean": mean(values),
                                       "p50": percentile(values, .5), "p95": percentile(values, .95)}
        result[group] = {
            "selected": len(subset), "completed": len(ok),
            "errors": sum(r["status"] == "error" for r in subset),
            "skipped": sum(r["status"] == "skipped" for r in subset),
            "retrieval_n": len(retrieval),
            "recall_at_k": mean([r["recall_at_k"] for r in retrieval]),
            "mrr": mean([r["reciprocal_rank"] for r in retrieval]),
            "relevant_source_rate": mean([r["relevant_source_rate"] for r in retrieval]),
            "hit_rate_at_k": mean([r["hit"] for r in retrieval]),
            "mean_top1_similarity": mean([r["candidates"][0]["score"] for r in ok if r.get("candidates")]),
            "citations": {
                "n": len(cited),
                "count": citation_count if cited else None,
                "valid_count": valid_citation_count if cited else None,
                "invalid_count": citation_count - valid_citation_count if cited else None,
                "id_validity_rate": valid_citation_count / citation_count if citation_count else None,
                "answer_with_citation_rate": mean([r["citations"]["valid_count"] > 0 for r in citation_needed]),
                "answer_with_citation_n": len(citation_needed),
                "supported_rate": mean([r["review"]["citations_supported"] for r in citation_reviews]),
                "supported_n": len(citation_reviews),
                "note": "Counts are numeric marker occurrences before invalid-ID removal, not unique IDs. "
                        "Coverage uses non-truncated expected-answer rows (including early refusals). "
                        "Support is manual; legacy/retrieval-only rows without metrics are unavailable.",
            },
            "filtering": {
                "correct_early_refusal_rate": mean([f["early_refusal"] for f in negatives]),
                "correct_early_refusal_n": len(negatives),
                "false_early_refusal_rate": mean([f["early_refusal"] for f in positives]),
                "false_early_refusal_n": len(positives),
                "chunks_before": sum(f["before_count"] for _, f in filtering),
                "chunks_after": sum(f["after_count"] for _, f in filtering),
                "chunks_removed": sum(f["removed_count"] for _, f in filtering),
                "early_refusal_count": sum(f["early_refusal"] for _, f in filtering),
                "reviewed_llm_refusal_count": sum(
                    bool(r["review"]["refused"]) for r in reviewed
                    if r.get("llm_called") is True and type(r["review"].get("refused")) is bool),
                "reviewed_llm_refusal_n": sum(
                    r.get("llm_called") is True and type(r["review"].get("refused")) is bool for r in reviewed),
            },
            "manual": {
                "correct_refusal_rate": mean([r["review"]["refused"] for r in refusals]),
                "correct_refusal_n": len(refusals),
                "false_refusal_rate": mean([r["review"]["refused"] for r in answers]),
                "false_refusal_n": len(answers),
                "key_point_coverage": mean([mean(r["review"]["key_points_met"]) for r in points]),
                "key_point_n": len(points),
                "conversation_success_rate": mean([
                    r["review"]["conversation_resolved"] and r["review"]["grounded"]
                    and not r["review"]["refused"] and all(r["review"]["key_points_met"])
                    for r in conversations]),
                "conversation_n": len(conversations),
            },
            "latency_ms": latency,
        }
    return result


def compare(report, baseline):
    """Only compare matched datasets/corpora/populations. Algorithm/config may differ."""
    for key in ("dataset_sha256", "corpus_sha256", "split", "mode", "selected_ids", "start_state"):
        if report["metadata"][key] != baseline["metadata"][key]:
            raise ValueError(f"Baseline is not comparable: {key} differs.")
    if any(row["status"] != "ok" for row in report["results"] + baseline["results"]):
        raise ValueError("Cannot compare partial/failed runs.")
    changes = {}
    for group, current in report["summary"].items():
        old = baseline["summary"][group]
        delta = {}
        for key in ("recall_at_k", "mrr", "relevant_source_rate", "hit_rate_at_k", "mean_top1_similarity"):
            delta[key] = None if current[key] is None or old[key] is None else current[key] - old[key]
        delta["total_ms"] = {}
        for phase in ("all", "first_request", "subsequent_request"):
            delta["total_ms"][phase] = {}
            for quantile in ("p50", "p95"):
                a = current["latency_ms"][phase]["total_ms"][quantile]
                b = old["latency_ms"][phase]["total_ms"][quantile]
                delta["total_ms"][phase][quantile] = None if a is None or b is None else a - b
        delta["manual"] = {}
        for key in ("correct_refusal_rate", "false_refusal_rate", "key_point_coverage", "conversation_success_rate"):
            a, b = current["manual"][key], old["manual"][key]
            delta["manual"][key] = {"current": a, "baseline": b,
                                     "delta": None, "note": "Compare reviewed populations manually."}
        delta["filtering"] = {}
        for key in ("correct_early_refusal_rate", "false_early_refusal_rate", "chunks_before",
                    "chunks_after", "chunks_removed", "early_refusal_count"):
            a, b = current["filtering"][key], old["filtering"][key]
            delta["filtering"][key] = None if a is None or b is None else a - b
        changes[group] = delta
    return {"baseline_label": baseline["metadata"]["label"], "delta": changes,
            "baseline_config": baseline["metadata"]["config"]}


def print_summary(report):
    if report.get("analysis_type") == "threshold_sweep":
        print("Saved calibration score analysis only; no new latency or generation measurements.")
        print("Threshold Recall@K Hit@K   MRR RelRate EarlyCorrect EarlyFalse Chunks")
        for row in report["thresholds"]:
            score = row["summary"]["all"]
            filtering = score["filtering"]
            print(f"{str(row['threshold']):>9} {score['recall_at_k']:.4f} {score['hit_rate_at_k']:.4f} "
                  f"{score['mrr']:.4f} {score['relevant_source_rate']:.4f} "
                  f"{filtering['correct_early_refusal_rate']:.4f} {filtering['false_early_refusal_rate']:.4f} "
                  f"{filtering['chunks_before']}->{filtering['chunks_after']}")
        print(f"Calibration candidate: {report['recommendation']['candidate_threshold']}; config unchanged.")
        return
    print("Group           N  OK Err Skip Recall@K    MRR RelRate Hit@K  P50ms  P95ms")
    def number(value):
        return "-" if value is None else f"{value:.3f}"
    for group, row in report["summary"].items():
        timing = row["latency_ms"]["subsequent_request"]["total_ms"]
        values = [row[k] for k in ("recall_at_k", "mrr", "relevant_source_rate", "hit_rate_at_k")]
        print(f"{group:15} {row['selected']:2} {row['completed']:3} {row['errors']:3} {row['skipped']:4} "
              + " ".join(f"{number(v):>7}" for v in (*values, timing["p50"], timing["p95"])))
    print("Latency table: subsequent requests only; first request/startup in JSON. '-' = unavailable.")
    print("Generation quality: manual review only; fill review + reviewer, then --summarize.")
    print("Group           Coverage(n) CorrectRefusal(n) FalseRefusal(n) MultiTurn(n)")
    for group, row in report["summary"].items():
        manual = row["manual"]
        pairs = (("key_point_coverage", "key_point_n"), ("correct_refusal_rate", "correct_refusal_n"),
                 ("false_refusal_rate", "false_refusal_n"), ("conversation_success_rate", "conversation_n"))
        print(f"{group:15} " + " ".join(
            f"{number(manual[score])}({manual[count]})" for score, count in pairs))
    print("Group           EarlyCorrect(n) EarlyFalse(n) Chunks before->after")
    for group, row in report["summary"].items():
        f = row["filtering"]
        print(f"{group:15} {number(f['correct_early_refusal_rate'])}({f['correct_early_refusal_n']}) "
              f"{number(f['false_early_refusal_rate'])}({f['false_early_refusal_n']}) "
              f"{f['chunks_before']}->{f['chunks_after']}")
    print("Group           Citations Valid Invalid IDValidity Coverage(n) ManualSupport(n)")
    for group, row in report["summary"].items():
        c = row["citations"]
        counts = " ".join(str(c[key]) if c[key] is not None else "-"
                          for key in ("count", "valid_count", "invalid_count"))
        print(f"{group:15} {counts} {number(c['id_validity_rate'])} "
              f"{number(c['answer_with_citation_rate'])}({c['answer_with_citation_n']}) "
              f"{number(c['supported_rate'])}({c['supported_n']})")


def run(arguments, data):
    # Import runtime pipeline only for an explicitly requested run, never for review aggregation.
    import pipeline

    started = perf_counter()
    model = pipeline.initialize()
    model_load_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    uri = config.DATABASE_PATH.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        connection.execute("BEGIN")  # One coherent read snapshot; never migrate/initialize.
        docs = [dict(row) for row in connection.execute("SELECT * FROM documents ORDER BY id")]
        index, passages, signature = pipeline.sync_index(connection, model, read_only=True)
    index_load_ms = (perf_counter() - started) * 1000
    # Source labels must resolve exactly. A changed corpus invalidates negative labels too.
    corpus_docs = sorted(doc["sha256"] for doc in docs)
    expected_docs = sorted(doc["sha256"] for doc in data["corpus"])
    if corpus_docs != expected_docs:
        raise ValueError("Corpus differs from verified dataset snapshot; re-verify labels before running.")
    doc_hash = {doc["id"]: doc["sha256"] for doc in docs}
    snapshot = sorted(
        [{"document_sha256": doc_hash[p["document_id"]], "ordinal": p["ordinal"],
          "page": p["page"], "text_sha256": hashlib.sha256(p["text"].encode("utf-8")).hexdigest()}
         for p in passages], key=lambda p: (p["document_sha256"], p["ordinal"]))
    if digest(snapshot) != data["corpus_chunks_sha256"]:
        raise ValueError("Chunk snapshot changed; re-verify all labels, including refusals.")
    evidence_ids = {}
    for key, label in data["evidence"].items():
        matches = [p for p in passages if doc_hash[p["document_id"]] == label["document_sha256"]
                   and p["ordinal"] == label["ordinal"] and p["page"] == label["page"]
                   and hashlib.sha256(p["text"].encode("utf-8")).hexdigest() == label["text_sha256"]]
        if len(matches) != 1:
            raise ValueError(f"Evidence no longer matches corpus: {key}")
        evidence_ids[key] = matches[0]["id"]
    selected = [item for item in data["samples"] if item["split"] == arguments.split]
    if not selected or not any(item["status"] == "verified" for item in selected):
        raise ValueError("Selected split has no verified samples.")
    settings = {name: str(value) if isinstance(value, Path) else value
                for name, value in vars(config).items() if name.isupper()}
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                               text=True, check=True).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    metadata = {
        "label": arguments.label, "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_version": data["version"], "dataset_sha256": digest(data),
        "corpus_sha256": digest(passages), "index_signature": signature,
        "index_sha256": hashlib.sha256(config.INDEX_PATH.read_bytes()).hexdigest(),
        "split": arguments.split, "mode": arguments.mode,
        "selected_ids": [item["id"] for item in selected], "config": settings,
        "start_state": arguments.start_state, "git_revision": revision, "git_dirty": dirty,
        "pipeline_sha256": hashlib.sha256((ROOT / "pipeline.py").read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("sentence-transformers", "faiss-cpu", "numpy", "torch", "transformers")},
        "embedding_revision": model.tokenizer.init_kwargs.get("_commit_hash"),
        "model_load_ms": model_load_ms, "index_load_ms": index_load_ms,
        "startup_ms": model_load_ms + index_load_ms,
        "latency_note": "First/subsequent is process order, not proof of Ollama residency. "
                        "start_state is operator declaration for first request; Ollama timings are ns.",
        "ollama_models": pipeline.ollama_json("/api/tags") if arguments.mode == "full" else None,
    }
    report = {"schema_version": 1, "metadata": metadata, "results": []}
    executed = 0
    for sample in selected:
        row = {**sample, "verification_status": sample["status"], "status": "skipped",
               "retrieval": None, "timings": {k: None for k in TIMINGS}}
        report["results"].append(row)
        if sample["status"] != "verified":
            row["skip_reason"] = "needs_verification"
            continue
        row["phase"] = "first_request" if executed == 0 else "subsequent_request"
        executed += 1
        history = sample.get("history", [])[-config.HISTORY_TURNS * 2:]
        while history and sum(len(msg["content"]) for msg in history) > config.HISTORY_MAX_CHARS:
            history = history[2:]
        row["effective_history"] = history
        trace = {}
        response_ms = None
        started = perf_counter()
        try:
            if arguments.mode == "retrieval":
                sources = pipeline.retrieve(sample["question"], model, index, passages, history, trace=trace)
                row.update(answer=None, truncated=None, context_sources=None, citations=None)
            else:
                with closing(pipeline.answer_events(sample["question"], model, index, passages,
                                                    history, trace=trace)) as events:
                    done = None
                    for event in events:
                        if event["type"] == "done":
                            done = event
                    if done is None:
                        raise RuntimeError("Pipeline ended without done event.")
                row.update(answer=done["answer"], truncated=done["truncated"], context_sources=done["sources"])
                row["citations"] = trace.get("citations") or pipeline.citation_metrics(done["answer"], done["sources"])
                sources = trace.get("retrieved_sources", [])
            response_ms = (perf_counter() - started) * 1000
            row["timings"].update({k: trace.get(k) for k in TIMINGS if k != "total_ms"})
            row["candidates"] = trace.get("candidates", [])
            row["retrieved_sources"] = sources
            row["retrieval_question"] = trace.get("retrieval_question")
            row["ollama_timings_ns"] = trace.get("ollama_timings")
            row["filtering"] = trace["filtering"]
            row["llm_called"] = trace.get("llm_called") if arguments.mode == "full" else None
            # A generated answer can be a refusal too; only human review identifies that case.
            row["refusal_origin"] = "retrieval" if trace["filtering"]["early_refusal"] else None
            if sample["expected"] == "answer":
                row["retrieval"] = retrieval_metrics(sources, [evidence_ids[key] for key in sample["evidence"]])
            row["review"] = {"reviewer": None, "refused": None, "grounded": None,
                             "key_points_met": [None] * len(sample["key_points"]),
                             "conversation_resolved": None, "citations_supported": None, "notes": ""}
            row["status"] = "ok"
        except (ValueError, RuntimeError, OSError) as exc:
            row.update(status="error", error=str(exc), trace=trace)
        finally:
            row["timings"]["total_ms"] = response_ms if response_ms is not None else (perf_counter() - started) * 1000
        print(f"{sample['id']}: {row['status']}")
    report["summary"] = summarize(report["results"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "evaluation_dataset.json")
    parser.add_argument("--mode", choices=("retrieval", "full"), default="retrieval")
    parser.add_argument("--split", choices=("calibration", "evaluation"), default="calibration")
    parser.add_argument("--label", default="v0.2.0-final")
    parser.add_argument("--threshold", type=parse_threshold, default=argparse.SUPPRESS,
                        help="Run-only override: off or cosine in [-1,1]; does not edit config.py.")
    parser.add_argument("--sweep-from", type=Path, help="Analyze saved unfiltered calibration scores; no models loaded.")
    parser.add_argument("--thresholds", help="Sweep-only comma-separated cutoffs; default observed score range, step 0.01.")
    parser.add_argument("--start-state", choices=("unknown", "cold", "warm"), default="unknown",
                        help="Operator-declared first-request Ollama state; does not unload/preload model.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--summarize", type=Path, help="Aggregate a manually reviewed result; no models loaded.")
    args = parser.parse_args()
    try:
        if args.sweep_from and (args.summarize or args.baseline or hasattr(args, "threshold")):
            raise ValueError("--sweep-from cannot combine with --summarize, --baseline or --threshold.")
        if args.sweep_from and args.split != "calibration":
            raise ValueError("Threshold selection is restricted to calibration.")
        if args.thresholds and not args.sweep_from:
            raise ValueError("--thresholds requires --sweep-from.")
        if args.summarize and hasattr(args, "threshold"):
            raise ValueError("--threshold cannot change an existing result; run a new evaluation instead.")
        if hasattr(args, "threshold"):
            config.MIN_RETRIEVAL_SCORE = args.threshold
        # Output must be new and outside production storage, including resolved symlinks.
        output = args.output.resolve()
        if output.is_relative_to(config.STORAGE_DIR.resolve()):
            raise ValueError("Output must be outside production storage.")
        if output.exists():
            raise ValueError("Output exists; choose a new path to preserve earlier results.")
        if args.sweep_from:
            data = read_json(args.dataset)
            validate_dataset(data)
            report = sweep_saved(args, data)
        elif args.summarize:
            report = read_json(args.summarize)
            report.pop("comparison", None)
            report["summary"] = summarize(report["results"])
        else:
            data = read_json(args.dataset)
            validate_dataset(data)
            report = run(args, data)
        if args.baseline:
            try:
                baseline = read_json(args.baseline)
                baseline["summary"] = summarize(baseline["results"])
                report["comparison"] = {"comparable": True, **compare(report, baseline)}
            except (ValueError, KeyError, TypeError, OSError) as exc:
                report["comparison"] = {"comparable": False, "reason": str(exc)}
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
        print_summary(report)
        print(f"JSON: {output}")
        if report.get("comparison", {}).get("comparable") is False:
            print(f"Baseline comparison skipped: {report['comparison']['reason']}")
            return 1
        return 1 if any(r["status"] != "ok" for r in report.get("results", [])) else 0
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, sqlite3.Error, ImportError,
            argparse.ArgumentTypeError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
