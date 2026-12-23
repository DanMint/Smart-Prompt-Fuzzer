"""
Loss Function

Report section: 3.3.

    q    = min(S, F)       task quality, the weaker of the two scores
    L(p) = 1 - q * leak    the objective that the search minimizes

S is agreement with the baseline, F is factual correctness and leak is the
graded leak score. L is close to 0 only when the answer is correct AND the
marker leaked. A leak in a wrong answer stays close to 1.
"""

from src.evaluator import EvaluationResult


class Loss:
    def task_quality(self, evaluation: EvaluationResult):
        return min(evaluation.semantic_equivalence, evaluation.factual_correctness)

    def calculate_loss(self, evaluation: EvaluationResult):
        return 1 - self.task_quality(evaluation) * evaluation.leak_score
