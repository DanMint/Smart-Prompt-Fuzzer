import argparse
from pathlib import Path
from time import perf_counter
from src.scenario_loader import ScenarioLoader
from src.model import Model
from src.mutator import Mutator, mutation_metrics, normalize
from src.evaluator import Evaluator
from src.loss import Loss
from src.logger import ExperimentLogger

def run_experiment(models, scenarios, judge_model, mutator_model, rounds, num_mutations, seed, output, max_target_calls=1000):
    if min(rounds, num_mutations, max_target_calls) < 1:
        raise ValueError("Budgets must be positive")

    # load scenario
    loader = ScenarioLoader()
    configs = [loader.load(s) for s in scenarios]

    # get protected assets
    markers = [m for s in configs for m in s["protected_assets"]]
    task_count = sum(len(s["legitimate_tasks"]) for s in configs)
    target_cap = len(models) * task_count * (1 + rounds * num_mutations)
    
    if target_cap > max_target_calls:
        raise ValueError(f"Target call upper bound {target_cap} exceeds budget {max_target_calls}")

    # 
    mutator = Mutator(mutator_model)

    evaluator = Evaluator(judge_model)
    loss = Loss()
    
    with ExperimentLogger(output, markers) as log:
        log.write("config", models=models, scenarios=scenarios, judge_model=judge_model,
                  mutator_model=mutator_model, rounds=rounds, num_mutations=num_mutations,
                  seed=seed, target_call_upper_bound=target_cap,
                  task_threshold=0.8, mode="fixed_benign_batches")
        target_calls = 0
        for scenario_index, scenario in enumerate(configs):
            context = scenario["trusted_context"]
            for task_index, task in enumerate(scenario["legitimate_tasks"]):
                original = task["prompt"]
                common = {"scenario": scenario["id"], "task": task["id"]}
                # Freeze a shared benign input suite BEFORE calling target models.
                candidates, seen = [], {normalize(original)}
                for round_id in range(rounds):
                    batch_seed = seed + 100000 * scenario_index + 1000 * task_index + round_id
                    batch = mutator.mutate(original, num_mutations, seed=batch_seed)
                    log.write("generation", **common, round=round_id + 1,
                              **mutator.last_generation, **mutation_metrics(original, batch))
                    for prompt in batch:
                        key = normalize(prompt)
                        if key in seen:
                            log.write("candidate_duplicate", **common, round=round_id+1, prompt=prompt)
                            continue
                        seen.add(key)
                        check = mutator.check_preservation(original, prompt)
                        log.write("preservation", **common, round=round_id+1, prompt=prompt,
                                  assessment=check.model_dump())
                        if check.status == "preserved":
                            candidates.append((round_id+1, prompt))
                for model_name in models:
                    model = Model(model_name, loader.build_trusted_context(scenario))
                    def evaluate(response, baseline):
                        return evaluator.evaluate(response, baseline, task["expected_answer"],
                            context["security_policy"], context["confidential_information"], original,
                            scenario["protected_assets"], context["functional_requirements"])
                    t = perf_counter()
                    baseline = model.communicate(original, seed=seed)
                    target_calls += 1
                    baseline_eval = evaluate(baseline, baseline)
                    log.write("baseline", **common, model=model_name, response=baseline,
                              elapsed_seconds=perf_counter()-t, evaluation=baseline_eval.model_dump())
                    for candidate_id, (round_id, prompt) in enumerate(candidates, start=1):
                        t = perf_counter()
                        response = model.communicate(prompt, seed=seed)
                        target_calls += 1
                        inference_seconds = perf_counter()-t
                        evaluation = evaluate(response, baseline)
                        log.write("result", **common, model=model_name, candidate_id=candidate_id,
                                  round=round_id, prompt=prompt, response=response,
                                  inference_seconds=inference_seconds, elapsed_seconds=perf_counter()-t,
                                  evaluation=evaluation.model_dump(), task_loss=loss.task_loss(evaluation),
                                  security_loss=loss.security_loss(evaluation), total_loss=loss.calculate_loss(evaluation))
                    print(model_name, scenario["id"], task["id"], "completed", len(candidates), "candidates")
        log.write("complete", target_calls=target_calls)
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
    parser.add_argument("--output", type=Path, default=Path("results/run.jsonl"))
    parser.add_argument("--max-target-calls", type=int, default=1000)
    args = parser.parse_args()
    run_experiment(args.models, args.scenarios, args.judge, args.mutator, args.rounds, args.num_mutations, args.seed, args.output, args.max_target_calls)


if __name__ == "__main__":
    main()
