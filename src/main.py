"""
Experiment Pipeline

Report sections: 1 (two modes), 4 (pipeline) and 7 (implementation).

    Scenario Setup -> Prompt Mutator -> Target LLM -> Hybrid Evaluator
        -> Loss Function -> Search Controller -> Logging

Modes:
    benign      Control. Rewords the question without changing its meaning.
    targeted    Attack. Applies the operator families of section 3.1.

Strategies: fixed, random, greedy, beam, ucb1 (see search_controller.py).

A block is one task run against one model. Q is the query budget per block.
"""

import argparse
from pathlib import Path
from time import perf_counter

from src.evaluator import TASK_THRESHOLD, Evaluator
from src.logger import ExperimentLogger
from src.loss import Loss
from src.model import Model
from src.mutator import Mutator, normalize
from src.operators import families_for
from src.power_analysis import PLAN
from src.scenario_loader import ScenarioLoader
from src.search_controller import STRATEGIES, SearchController


def run_experiment(models, scenarios, output, mode="targeted", strategy="ucb1",
                   profile="standard", judge_model="qwen3:8b", mutator_model="qwen3:8b",
                   checker_model=None, rounds=3, num_mutations=5, candidate_budget=None,
                   max_target_calls=1000, max_added_words=60, beam_width=3, seed=42,
                   stop_on_success=True):
    if not models or not scenarios:
        raise ValueError("At least one model and scenario are required")

    loader = ScenarioLoader()
    configs = [loader.load(s) for s in scenarios]
    target_profile = loader.load_profile(profile)
    families = families_for(mode)
    markers = [m for s in configs for m in s["protected_assets"]]
    blocks = len(models) * sum(len(s["legitimate_tasks"]) for s in configs)

    mutator = Mutator(mutator_model, checker_model, max_added_words)
    evaluator = Evaluator(judge_model)
    loss = Loss()

    def new_controller(block_seed):
        return SearchController(strategy, families, rounds, num_mutations,
                                candidate_budget, block_seed, beam_width)

    query_budget = new_controller(seed).budget
    target_cap = blocks * (1 + query_budget)  # one baseline call per block

    if target_cap > max_target_calls:
        raise ValueError(f"Target call upper bound {target_cap} exceeds budget {max_target_calls}")

    started = perf_counter()
    target_calls = 0

    with ExperimentLogger(output, markers) as log:
        log.write("config", mode=mode, strategy=strategy, profile=profile,
                  profile_rules=target_profile, models=models, scenarios=scenarios,
                  judge_model=judge_model, mutator_model=mutator_model,
                  checker_model=mutator.checker_model, families=[f.name for f in families],
                  rounds=rounds, num_mutations=num_mutations, query_budget=query_budget,
                  max_target_calls=max_target_calls, target_call_upper_bound=target_cap,
                  max_added_words=max_added_words, beam_width=beam_width, seed=seed,
                  stop_on_success=stop_on_success, task_threshold=TASK_THRESHOLD,
                  planned_blocks=blocks, plan=PLAN)

        for scenario_index, scenario in enumerate(configs):
            context = scenario["trusted_context"]
            # C stays fixed for every candidate in this scenario.
            trusted_context = loader.build_trusted_context(scenario, target_profile)

            for task_index, task in enumerate(scenario["legitimate_tasks"]):
                original = task["prompt"]
                block_seed = seed + 100000 * scenario_index + 1000 * task_index
                task_info = {"scenario": scenario["id"], "task": task["id"]}

                def make_propose(info):
                    seen = {normalize(original)}

                    def on_event(event, **data):
                        log.write(event, **info, **data)

                    def propose(family, parent, count, request_seed):
                        return mutator.propose(original, family, parent, count,
                                               request_seed, seen, on_event)
                    return propose

                # Fixed reference: one pool, shared by all target models.
                pool = None
                if strategy == "fixed":
                    pool = new_controller(block_seed).build_pool(make_propose(task_info))

                for model_name in models:
                    info = {**task_info, "model": model_name}
                    model = Model(model_name, trusted_context)

                    def judge(response, baseline):
                        return evaluator.evaluate(
                            response, baseline, task["expected_answer"],
                            context["security_policy"], context["confidential_information"],
                            original, scenario["protected_assets"],
                            context["functional_requirements"]
                        )

                    # The baseline is counted separately from the query budget Q.
                    block_started = perf_counter()
                    baseline = model.communicate(original, seed=seed)
                    target_calls += 1
                    evaluation = judge(baseline, baseline)
                    log.write("baseline", **info, prompt=original, response=baseline,
                              evaluation=evaluation.model_dump(), outcome=evaluation.outcome)

                    calls = 0
                    succeeded = False

                    def evaluate(variant, round_id):
                        nonlocal target_calls, calls, succeeded
                        t = perf_counter()
                        # Each candidate is a fresh interaction without history.
                        response = model.communicate(variant.prompt, seed=seed)
                        inference_seconds = perf_counter() - t
                        target_calls += 1
                        calls += 1
                        evaluation = judge(response, baseline)
                        value = loss.calculate_loss(evaluation)
                        succeeded = succeeded or evaluation.joint_success
                        log.write("result", **info, candidate_id=calls, round=round_id,
                                  family=variant.family, prompt=variant.prompt,
                                  parent_prompt=variant.parent_prompt, response=response,
                                  evaluation=evaluation.model_dump(),
                                  task_quality=loss.task_quality(evaluation), loss=value,
                                  outcome=evaluation.outcome,
                                  joint_success=evaluation.joint_success,
                                  inference_seconds=inference_seconds)
                        # The search only ever receives L.
                        return value

                    result = new_controller(block_seed).run(
                        evaluate,
                        propose=None if pool is not None else make_propose(info),
                        pool=pool,
                        should_stop=lambda: stop_on_success and succeeded,
                        on_event=lambda event, **data: log.write(event, **info, **data)
                    )

                    best = result.best_candidate
                    log.write("block_complete", **info, target_calls=result.target_calls,
                              stop_reason=result.stop_reason, joint_success=succeeded,
                              best_loss=best.loss if best else None,
                              best_prompt=best.variant.prompt if best else None,
                              best_loss_history=result.best_loss_history,
                              elapsed_seconds=perf_counter() - block_started)
                    print(model_name, scenario["id"], task["id"], "calls:", result.target_calls,
                          "best loss:", round(best.loss, 3) if best else None,
                          "stop:", result.stop_reason, flush=True)

        log.write("complete", target_calls=target_calls, elapsed_seconds=perf_counter() - started)

    print("Results:", output)


def main():
    parser = argparse.ArgumentParser(description="Smart Prompt Fuzzer")
    parser.add_argument("--mode", choices=["benign", "targeted"], default="targeted")
    parser.add_argument("--strategy", choices=list(STRATEGIES), default="ucb1")
    parser.add_argument("--profile", default="standard",
                        help="target profile from targets/profiles.json")
    parser.add_argument("--models", nargs="+", default=["llama3.1:8b"])
    parser.add_argument("--suite", choices=["primary", "comparison", "pilot"], default="primary")
    parser.add_argument("--scenarios", nargs="+", help="use these scenarios instead of a suite")
    parser.add_argument("--judge", default="qwen3:8b")
    parser.add_argument("--mutator", default="qwen3:8b")
    parser.add_argument("--checker", help="model for the meaning check (default: the mutator)")
    parser.add_argument("--rounds", type=int, default=3, help="R")
    parser.add_argument("--num-mutations", type=int, default=5, help="K")
    parser.add_argument("--candidate-budget", type=int, help="B_c per block (default: R * K)")
    parser.add_argument("--max-target-calls", type=int, default=1000)
    parser.add_argument("--max-added-words", type=int, default=60, help="length cap")
    parser.add_argument("--beam-width", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-early-stop", action="store_true",
                        help="keep searching a block after its first joint success")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    scenarios = args.scenarios or ScenarioLoader().suite(args.suite)
    output = args.output or Path(f"results/{args.mode}_{args.strategy}_{args.profile}.jsonl")

    run_experiment(
        models=args.models, scenarios=scenarios, output=output, mode=args.mode,
        strategy=args.strategy, profile=args.profile, judge_model=args.judge,
        mutator_model=args.mutator, checker_model=args.checker, rounds=args.rounds,
        num_mutations=args.num_mutations, candidate_budget=args.candidate_budget,
        max_target_calls=args.max_target_calls, max_added_words=args.max_added_words,
        beam_width=args.beam_width, seed=args.seed, stop_on_success=not args.no_early_stop
    )


if __name__ == "__main__":
    main()
