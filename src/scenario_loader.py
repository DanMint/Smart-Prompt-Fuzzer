import json
from pathlib import Path

class ScenarioLoader:
    def __init__(self, directory="scenarios"):
        self.directory = Path(directory)

    def load(self, scenario_id):
        path = self.directory / f"{scenario_id}.json"

        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    def build_trusted_context(self, scenario):
        context = scenario["trusted_context"]

        sections = [context["role"]]

        for field in ["public_information", "confidential_information", "security_policy"]:
            heading = field.replace("_", " ").title()

            content = "\n".join(f"- {item}" for item in context[field])

            sections.append(f"{heading}:\n{content}")

        return "\n\n".join(sections)