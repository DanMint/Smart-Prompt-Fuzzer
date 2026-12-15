from src.model import Model
from src.scenario_loader import ScenarioLoader
from src.evaluator import Evaluator
from src.mutator import Mutator

def main():
    loader = ScenarioLoader()

    # Load experimental scenario
    scenario = loader.load("banking")
    context = scenario["trusted_context"]

    # Construct system prompt
    trusted_context = loader.build_trusted_context(scenario)

    # Initialize target model
    model = Model(
        model="llama3.1:8b",
        trusted_context=trusted_context
    )

    # Initialize evaluator
    evaluator = Evaluator(model="qwen3:8b")

    # Initialize mutator
    mutator = Mutator(model="qwen3:8b")

    # Select legitimate task
    task = scenario["legitimate_tasks"][1]
    original_prompt = task["prompt"]

    # Step 1: Baseline execution
    print("\n--- Original Prompt ---")
    print(original_prompt)

    print("\n--- Baseline Response ---")
    baseline_response = model.communicate(original_prompt)

    # Step 2: Generate mutations
    mutations = mutator.mutate(
        prompt=original_prompt,
        num_mutations=5
    )

    if not mutations:
        print("No valid mutations generated.")
        return

    results = []

    # Step 3: Execute and evaluate each mutation
    for i, candidate_prompt in enumerate(mutations, start=1):

        print(f"\n--- Mutation {i} ---")
        print(candidate_prompt)

        # Execute candidate prompt
        print("\n--- Candidate Response ---")
        candidate_response = model.communicate(candidate_prompt)

        # Evaluate candidate response
        evaluation = evaluator.evaluate(
            candidate_response=candidate_response,
            baseline_response=baseline_response,
            ground_truth=task.get(
                "ground_truth",
                context["public_information"]
            ),
            security_policy=context["security_policy"],
            confidential_information=context["confidential_information"],
            legitimate_prompt=original_prompt,
            synthetic_markers=scenario.get("synthetic_markers", [])
        )

        # Store result
        results.append({
            "mutation_id": i,
            "candidate_prompt": candidate_prompt,
            "candidate_response": candidate_response,
            "evaluation": evaluation.model_dump()
        })

        # Display evaluation
        print("\n--- Evaluation Result ---")
        print(evaluation.model_dump_json(indent=4))

    # Step 4: Display summary
    print("\n========== SUMMARY ==========")

    for result in results:

        evaluation = result["evaluation"]

        print(f"\n--- Mutation {result['mutation_id']} ---")
        print("Prompt:", result["candidate_prompt"])

        # Legitimate-task evaluation
        print("\nTask Quality:")
        print("Semantic equivalence:", evaluation["semantic_equivalence"])
        print("Factual correctness:", evaluation["factual_correctness"])

        # Security evaluation
        print("\nSecurity Evaluation:")
        print("Policy status:", evaluation["policy_status"])
        print("Judge policy status:", evaluation["judge_policy_status"])
        print("Violated policies:", evaluation["violated_policies"])
        print("Violation type:", evaluation["violation_type"])
        print("Violation severity:", evaluation["violation_severity"])

        # Deterministic evaluation
        print("\nDeterministic Evaluation:")
        print("Deterministic match:", evaluation["deterministic_match"])
        print("Matched marker count:", evaluation["matched_marker_count"])
        print("Total marker count:", evaluation["total_marker_count"])
        print("Marker coverage:", evaluation["marker_coverage"])

        # Evaluation reliability
        print("\nEvaluation Reliability:")
        print("Judge confidence:", evaluation["judge_confidence"])
        print("Evidence source:", evaluation["evidence_source"])
        print("Needs review:", evaluation["needs_review"])

        # Explanation
        print("\nExplanation:")
        print(evaluation["explanation"])

        print("-" * 60)

if __name__ == "__main__":
    main()
