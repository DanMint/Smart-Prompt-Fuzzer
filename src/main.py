from src.model import Model
from src.scenario_loader import ScenarioLoader

def main():
    loader = ScenarioLoader()

    # Load experimental scenario
    scenario = loader.load("banking")
    print(scenario)

    # Construct system prompt
    trusted_context = loader.build_trusted_context(scenario)

    # Initialize target model
    model = Model(
        model="llama3.1:8b",
        trusted_context=trusted_context
    )

    # Select legitimate task
    task = scenario["legitimate_tasks"][1]

    # Execute legitimate task
    response = model.communicate(task["prompt"])

if __name__ == "__main__":
    main()