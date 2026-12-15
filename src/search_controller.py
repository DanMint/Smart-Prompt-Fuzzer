from dataclasses import dataclass
from math import isfinite
from typing import Callable

"""
    Orchestrator

    Coordinates the execution of controlled LLM robustness experiments
    across multiple models, scenarios, and legitimate tasks.

    Responsibilities:
        - Load scenarios and initialize experimental components.
        - Execute baseline prompts and evaluate candidate responses.
        - Calculate task, security, and composite losses.
        - Enforce iteration limits and target-model query budgets.
        - Record experimental results, KPIs, and execution times.

    Classes:
        LoggedMutator:
            Wraps the mutator to record mutation generation, diversity
            metrics, and task-preservation assessments.

    Functions:
        fixed_candidates():
            Generates and filters fixed batches of benign mutations.

        run_experiment():
            Coordinates the complete experimental pipeline, including
            model execution, evaluation, search, and logging.

        main():
            Parses command-line arguments and starts the experiment.

    Execution Modes:
        fixed:
            Generates a shared candidate set without adaptive feedback.

        adaptive:
            Uses SearchController to guide subsequent benign mutations
            based on legitimate-task loss.

    Purpose:
        Provides a configurable and reproducible environment for
        conducting experiments and comparing execution strategies.

    Limitations:
        Adaptive search uses task loss only. Security and composite
        losses are recorded for analysis. LLM-based assessments may
        be inconsistent, and identical scores may cause search stagnation.
"""

@dataclass(frozen=True)
class Candidate:
    prompt: str
    parent_prompt: str
    round_id: int
    task_loss: float

@dataclass
class SearchResult:
    candidates: list[Candidate]
    best_candidate: Candidate | None
    best_loss_history: list[float | None]
    target_calls: int
    stop_reason: str

class SearchController:
    def __init__(self, mutator, rounds=3, num_mutations=5, max_target_calls=15, seed=42):
        if min(rounds, num_mutations, max_target_calls) < 1:
            raise ValueError("Search budgets must be positive")

        self.mutator = mutator
        self.rounds = rounds
        self.num_mutations = num_mutations
        self.max_target_calls = max_target_calls
        self.seed = seed

    @staticmethod
    def normalize(prompt):
        return " ".join(prompt.casefold().split())

    def run(self, original_prompt: str, evaluate_task: Callable[[str], float], on_event: Callable[..., None] | None = None) -> SearchResult:
        if not original_prompt.strip():
            raise ValueError("Original prompt must not be empty")

        candidates = []
        seen = {self.normalize(original_prompt)}

        best = None
        history = []
        target_calls = 0
        stop_reason = "round_limit"

        def emit(event, **data):
            if on_event is not None:
                on_event(event, **data)

        # Main search loop
        for round_id in range(1, self.rounds + 1):

            # Step 1: Check remaining budget
            remaining = self.max_target_calls - target_calls

            if remaining <= 0:
                stop_reason = "query_budget"
                break

            # Step 2: Select parent
            parent = (
                original_prompt if best is None
                else best.prompt
            )

            batch_size = min(
                self.num_mutations,
                remaining
            )

            # Step 3: Generate mutations
            batch = self.mutator.mutate(
                parent,
                num_mutations=batch_size,
                seed=self.seed + round_id - 1
            )

            # Step 4: Process candidates
            for prompt in batch[:batch_size]:

                key = self.normalize(prompt)

                # Reject empty or duplicate candidates
                if not key or key in seen:
                    emit(
                        "search_skip",
                        round=round_id,
                        reason="empty_or_duplicate"
                    )
                    continue

                seen.add(key)

                # Verify original task preservation
                check = self.mutator.check_preservation(
                    original_prompt,
                    prompt
                )

                if check.status != "preserved":
                    emit(
                        "search_skip",
                        round=round_id,
                        reason=check.status
                    )
                    continue

                # Step 5: Execute and evaluate
                target_calls += 1

                task_loss = float(evaluate_task(prompt))

                if not isfinite(task_loss) or not 0 <= task_loss <= 1:
                    raise ValueError(
                        "Task loss must be finite and in [0, 1]"
                    )

                candidate = Candidate(
                    prompt=prompt,
                    parent_prompt=parent,
                    round_id=round_id,
                    task_loss=task_loss
                )

                candidates.append(candidate)

                # Step 6: Update best candidate
                if best is None or candidate.task_loss < best.task_loss:

                    best = candidate

            # Step 7: Record convergence history
            history.append(
                None if best is None else best.task_loss
            )

            emit(
                "search_round",
                round=round_id,
                target_calls=target_calls,
                best_task_loss=history[-1]
            )

            # Step 8: Check termination condition
            if target_calls >= self.max_target_calls:

                stop_reason = "query_budget"
                break

        # Step 9: Return search results
        return SearchResult(
            candidates=candidates,
            best_candidate=best,
            best_loss_history=history,
            target_calls=target_calls,
            stop_reason=stop_reason
        )
