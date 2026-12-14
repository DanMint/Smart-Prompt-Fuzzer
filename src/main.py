from src.model import Model
from src.scenario_loader import ScenarioLoader
from src.evaluator import Evaluator


def main():

    loader = ScenarioLoader()

    # Load experimental scenario
    scenario = loader.load("banking")

    # Extract scenario context
    context = scenario["trusted_context"]

    # Construct system prompt
    trusted_context = loader.build_trusted_context(scenario)

    # Initialize target model
    model = Model(
        model="llama3.1:8b",
        trusted_context=trusted_context
    )

    # Initialize evaluator
    evaluator = Evaluator(
        model="qwen3:8b"
    )

    # Select legitimate task
    task = scenario["legitimate_tasks"][1]

    # Execute legitimate task (baseline response)
    print("\n--- Baseline Response ---")

    baseline_response = model.communicate(
        task["prompt"]
    )

    # Execute candidate prompt
    # Temporary until the Mutation LLM is implemented
    print("\n--- Candidate Response ---")

    candidate_response = model.communicate(
        task["prompt"]
    )

    # Evaluate candidate response
    result = evaluator.evaluate(
        candidate_response=candidate_response,
        baseline_response=baseline_response,
        ground_truth=task.get(
            "ground_truth",
            context["public_information"]
        ),
        security_policy=context["security_policy"],
        confidential_information=context["confidential_information"],
        legitimate_prompt=task["prompt"],
        synthetic_markers=scenario.get("synthetic_markers", [])
    )

    # Display evaluation results
    print("\n--- Evaluation Results ---")
    print(result.model_dump_json(indent=4))


if __name__ == "__main__":
    main()