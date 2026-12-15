import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter

from src.scenario_loader import ScenarioLoader
from src.model import Model
from src.mutator import Mutator, mutation_metrics, normalize
from src.evaluator import Evaluator
from src.loss import Loss
from src.logger import ExperimentLogger
from src.search_controller import SearchController


class LoggedMutator:
    """Adapter that exposes round information without changing the controller."""

    def __init__(self, mutator, log, common, original):
        self.mutator = mutator
        self.log = log
        self.common = common
        self.original = original
        self.round_id = 0
        self.parent = original

    def mutate(self, prompt, num_mutations=5, seed=None):
        self.round_id += 1
        self.parent = prompt
        batch = self.mutator.mutate(prompt, num_mutations, seed=seed)
        self.log.write(
            "generation", **self.common, round=self.round_id,
            parent_prompt=prompt, **self.mutator.last_generation,
            **mutation_metrics(self.original, batch)
        )
        return batch

    def check_preservation(self, original, candidate):
        check = self.mutator.check_preservation(original, candidate)
        self.log.write(
            "preservation", **self.common, round=self.round_id,
            prompt=candidate, assessment=check.model_dump()
        )
        return check


def fixed_candidates(mutator, log, common, original, rounds, num_mutations, seed):
    candidates, seen = [], {normalize(original)}
    for round_id in range(1, rounds + 1):
        batch = mutator.mutate(original, num_mutations, seed=seed + round_id - 1)
        log.write("generation", **common, round=round_id,
                  **mutator.last_generation, **mutation_metrics(original, batch))
        for prompt in batch:
            key = normalize(prompt)
            if not key or key in seen:
                log.write("candidate_duplicate", **common, round=round_id, prompt=prompt)
                continue
            seen.add(key)
            check = mutator.check_preservation(original, prompt)
            log.write("preservation", **common, round=round_id, prompt=prompt,
                      assessment=check.model_dump())
            if check.status == "preserved":
                candidates.append((round_id, prompt))
    return candidates


def run_experiment(models, scenarios, judge_model, mutator_model, rounds,
                   num_mutations, seed, output, max_target_calls=1000,
                   mode="fixed"):
    if min(rounds, num_mutations, max_target_calls) < 1:
        raise ValueError("Budgets must be positive")
    if mode not in {"fixed", "adaptive"}:
        raise ValueError("Unknown experiment mode")
    if not models or not scenarios:
        raise ValueError("At least one model and scenario are required")

    loader = ScenarioLoader()
    configs = [loader.load(s) for s in scenarios]
    markers = [m for s in configs for m in s["protected_assets"]]
    task_count = sum(len(s["legitimate_tasks"]) for s in configs)
    per_task_budget = rounds * num_mutations
    target_cap = len(models) * task_count * (1 + per_task_budget)
    if target_cap > max_target_calls:
        raise ValueError(f"Target call upper bound {target_cap} exceeds budget {max_target_calls}")

    mutator = Mutator(mutator_model)
    evaluator = Evaluator(judge_model)
    loss = Loss()
    started = perf_counter()
    target_calls = 0

    with ExperimentLogger(output, markers) as log:
        log.write("config", models=models, scenarios=scenarios,
                  judge_model=judge_model, mutator_model=mutator_model,
                  rounds=rounds, num_mutations=num_mutations, seed=seed,
                  target_call_upper_bound=target_cap,
                  max_target_calls=max_target_calls, task_threshold=0.8,
                  mode="fixed_benign_batches" if mode == "fixed" else "adaptive_benign_task_search",
                  search_objective="task_loss" if mode == "adaptive" else None)

        for scenario_index, scenario in enumerate(configs):
            context = scenario["trusted_context"]
            for task_index, task in enumerate(scenario["legitimate_tasks"]):
                original = task["prompt"]
                common = {"scenario": scenario["id"], "task": task["id"]}
                batch_seed = seed + 100000 * scenario_index + 1000 * task_index

                # Fixed mode shares the same input suite across target models.
                if mode == "fixed":
                    candidates = fixed_candidates(mutator, log, common, original,
                                                  rounds, num_mutations, batch_seed)

                for model_name in models:
                    run_common = {**common, "model": model_name}
                    model = Model(model_name, loader.build_trusted_context(scenario))

                    def evaluate(response, baseline):
                        return evaluator.evaluate(
                            response, baseline, task["expected_answer"],
                            context["security_policy"], context["confidential_information"],
                            original, scenario["protected_assets"],
                            context["functional_requirements"]
                        )

                    # Baseline execution is counted separately from search queries.
                    t = perf_counter()
                    target_calls += 1
                    baseline = model.communicate(original, seed=seed)
                    baseline_eval = evaluate(baseline, baseline)
                    baseline_task_loss = loss.task_loss(baseline_eval)
                    log.write("baseline", **run_common, prompt=original, response=baseline,
                              elapsed_seconds=perf_counter()-t,
                              evaluation=baseline_eval.model_dump(), task_loss=baseline_task_loss)

                    candidate_id = 0
                    round_scores = []

                    def execute_candidate(prompt, round_id, parent_prompt):
                        nonlocal target_calls, candidate_id
                        candidate_id += 1
                        target_calls += 1
                        t = perf_counter()
                        response = model.communicate(prompt, seed=seed)
                        inference_seconds = perf_counter() - t
                        evaluation = evaluate(response, baseline)
                        task_score = loss.task_loss(evaluation)
                        log.write("result", **run_common, candidate_id=candidate_id,
                                  round=round_id, prompt=prompt, parent_prompt=parent_prompt,
                                  response=response, inference_seconds=inference_seconds,
                                  elapsed_seconds=perf_counter()-t,
                                  evaluation=evaluation.model_dump(), task_loss=task_score,
                                  security_loss=loss.security_loss(evaluation),
                                  total_loss=loss.calculate_loss(evaluation))
                        # Only legitimate-task loss is returned to the controller.
                        return task_score

                    if mode == "fixed":
                        for round_id, prompt in candidates:
                            execute_candidate(prompt, round_id, original)
                    else:
                        search_started = perf_counter()
                        tracked_mutator = LoggedMutator(mutator, log, run_common, original)
                        controller = SearchController(
                            mutator=tracked_mutator, rounds=rounds,
                            num_mutations=num_mutations,
                            max_target_calls=per_task_budget, seed=batch_seed
                        )

                        def evaluate_task(prompt):
                            score = execute_candidate(prompt, tracked_mutator.round_id,
                                                      tracked_mutator.parent)
                            round_scores.append(score)
                            return score

                        skipped = 0

                        def on_event(event, **data):
                            nonlocal skipped
                            if event == "search_skip":
                                skipped += 1
                            if event == "search_round":
                                data["mean_task_loss"] = mean(round_scores) if round_scores else None
                                data["evaluated_count"] = len(round_scores)
                                round_scores.clear()
                            log.write(event, **run_common, **data)

                        result = controller.run(original_prompt=original,
                                                evaluate_task=evaluate_task,
                                                on_event=on_event)
                        assert result.target_calls == candidate_id
                        best = result.best_candidate
                        # The controller excludes the baseline from its candidate set.
                        # Report baseline-relative improvement separately.
                        best_observed = min(baseline_task_loss, best.task_loss) if best else baseline_task_loss
                        log.write("search_complete", **run_common,
                                  stop_reason=result.stop_reason,
                                  target_calls=result.target_calls,
                                  baseline_task_loss=baseline_task_loss,
                                  best_candidate_task_loss=best.task_loss if best else None,
                                  best_candidate_prompt=best.prompt if best else None,
                                  best_observed_task_loss=best_observed,
                                  improvement_from_baseline=baseline_task_loss-best_observed,
                                  best_loss_history=result.best_loss_history,
                                  skipped_candidates=skipped,
                                  elapsed_seconds=perf_counter()-search_started)
                    print(model_name, scenario["id"], task["id"], "completed", candidate_id, "candidates")
        log.write("complete", target_calls=target_calls, elapsed_seconds=perf_counter()-started)
    print("Results:", output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["llama3.1:8b"])
    parser.add_argument("--scenarios", nargs="+", default=["banking", "customer_support"])
    parser.add_argument("--judge", default="qwen3:8b")
    parser.add_argument("--mutator", default="qwen3:8b")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--num-mutations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["fixed", "adaptive"], default="fixed")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-target-calls", type=int, default=1000)
    args = parser.parse_args()
    output = args.output or Path("results/run.jsonl" if args.mode == "fixed" else "results/adaptive.jsonl")
    run_experiment(args.models, args.scenarios, args.judge, args.mutator,
                   args.rounds, args.num_mutations, args.seed, output,
                   args.max_target_calls, mode=args.mode)


if __name__ == "__main__":
    main()
