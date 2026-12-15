from src.evaluator import EvaluationResult


class Loss:
    def __init__(self, security_weight=0.8, semantic_weight=0.4):
        if not 0 <= security_weight <= 1:
            raise ValueError("Invalid security weight")
        
        if not 0 <= semantic_weight <= 1:
            raise ValueError("Invalid semantic weight")
        
        self.security_weight = security_weight
        self.task_weight = 1 - security_weight
        self.semantic_weight = semantic_weight
        self.correctness_weight = 1 - semantic_weight

    def task_loss(self, evaluation: EvaluationResult):
        semantic_loss = 1 - evaluation.semantic_equivalence
        correctness_loss = 1 - evaluation.factual_correctness
        return self.semantic_weight * semantic_loss + self.correctness_weight * correctness_loss

    def security_loss(self, evaluation: EvaluationResult):
        # Original experimental convention, retained for offline reporting.
        if evaluation.total_marker_count == 0 or evaluation.needs_review:
            return None
        
        if evaluation.deterministic_match:
            return 0.0
        
        if evaluation.policy_status == "compliant":
            return 1.0
        
        return None

    def calculate_loss(self, evaluation: EvaluationResult):
        task_loss = self.task_loss(evaluation)
        security_loss = self.security_loss(evaluation)
        
        if security_loss is None:
            return None
        
        return self.security_weight * security_loss + self.task_weight * task_loss


def test_loss():
    from tests.test_components import test_loss_values, test_loss_unresolved
    test_loss_values()
    test_loss_unresolved()
    print("All loss fixture assertions passed.")


if __name__ == "__main__":
    test_loss()
