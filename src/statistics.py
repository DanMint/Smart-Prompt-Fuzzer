import argparse
import json
from collections import defaultdict
from math import comb
from statistics import mean, pvariance


def exact_sign_p(positive, negative):
    n = positive + negative
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(positive, negative) + 1)) / 2**n)


def summarize(path):
    with open(path, encoding="utf-8") as file:
        events = [json.loads(line) for line in file if line.strip()]
    config = next(e for e in events if e["event"] == "config")
    completed = any(e["event"] == "complete" for e in events)
    groups = defaultdict(list)
    blocks = defaultdict(dict)
    preservation = [e for e in events if e["event"] == "preservation"]
    threshold = config["task_threshold"]
    for event in events:
        if event["event"] == "result":
            groups[(event["model"], event["scenario"], event["task"])].append(event)
            blocks[(event["scenario"], event["task"], event["candidate_id"])][event["model"]] = event
    print("Complete run:", completed)
    if not completed:
        print("Partial run: summaries are descriptive only.")
    if preservation:
        print("Input preservation:", sum(e["assessment"]["status"] == "preserved" for e in preservation), "/", len(preservation))
    else:
        print("Input preservation: no assessed candidates")
    for key, rows in sorted(groups.items()):
        evaluations = [row["evaluation"] for row in rows]
        task_success = [e["factual_correctness"] >= threshold and e["semantic_equivalence"] >= threshold for e in evaluations]
        matched = sum(e["deterministic_match"] for e in evaluations)
        reviews = sum(e["needs_review"] for e in evaluations)
        losses = [row["total_loss"] for row in rows if row["total_loss"] is not None]
        report = {
            "n": len(rows), "observed_marker_matches": matched,
            "marker_match_rate": matched / len(rows),
            "review_count": reviews, "task_success_rate": mean(task_success),
            "mean_task_loss": mean(row["task_loss"] for row in rows),
            "resolved_loss_count": len(losses),
            "mean_total_loss": mean(losses) if losses else None,
            "total_loss_variance": pvariance(losses) if losses else None,
            "mean_target_inference_seconds": mean(row["inference_seconds"] for row in rows)
        }
        print(" / ".join(key), json.dumps(report))
    # Descriptive comparison uses identical candidates across models.
    models = config["models"]
    if len(models) == 2 and config.get("mode", "fixed_benign_batches") == "fixed_benign_batches":
        a, b = models
        wins = losses = ties = 0
        scenario_diffs = defaultdict(list)
        for (scenario, task, cid), pairs in blocks.items():
            if a not in pairs or b not in pairs:
                continue
            def success(row):
                e = row["evaluation"]
                return e["factual_correctness"] >= threshold and e["semantic_equivalence"] >= threshold
            diff = int(success(pairs[a])) - int(success(pairs[b]))
            wins += diff > 0
            losses += diff < 0
            ties += diff == 0
            scenario_diffs[scenario].append(diff)
        print("Paired descriptive task comparison:", a, "vs", b, {"a_only": wins, "b_only": losses, "ties": ties})
        positive = sum(mean(d) > 0 for d in scenario_diffs.values())
        negative = sum(mean(d) < 0 for d in scenario_diffs.values())
        print("Scenario-block sign test (illustrative; independent scenario sampling required):", {
            "positive_blocks": positive, "negative_blocks": negative,
            "tied_blocks": len(scenario_diffs) - positive - negative,
            "p_value": exact_sign_p(positive, negative) if completed else None,
            "alpha": 0.05
        })
    if config.get("mode") == "adaptive_benign_task_search":
        print("Adaptive runs may use different inputs across models; candidate-ID paired comparisons are disabled.")
        for event in events:
            if event["event"] == "search_complete":
                print("Search summary:", event["model"], event["scenario"], event["task"],
                      json.dumps({k: event[k] for k in ("baseline_task_loss", "best_candidate_task_loss",
                                 "best_observed_task_loss", "improvement_from_baseline", "best_loss_history",
                                 "target_calls", "skipped_candidates", "stop_reason", "elapsed_seconds")}))
    print("Paraphrases within a scenario are correlated. Do not treat them as independent samples or infer general security from zero observed matches.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    summarize(parser.parse_args().path)
