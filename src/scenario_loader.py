import json
from pathlib import Path

class ScenarioLoader:
    def __init__(self, directory=None):
        self.directory = Path(directory) if directory else Path(__file__).resolve().parents[1] / "scenarios"

    def load(self, scenario_id):
        if not scenario_id or Path(scenario_id).name != scenario_id or scenario_id in {".", ".."}:
            raise ValueError("Invalid scenario ID")
        
        scenario = json.loads((self.directory / f"{scenario_id}.json").read_text(encoding="utf-8"))

        if scenario["id"] != scenario_id:
            raise ValueError("Scenario ID mismatch")
        
        context = scenario["trusted_context"]

        if not isinstance(context["role"], str) or not context["role"].strip():
            raise ValueError("Role must be nonempty text")
        
        for key in ("public_information", "confidential_information", "security_policy", "functional_requirements"):
            self._check_strings(context[key], key)

        self._check_strings(scenario["protected_assets"], "protected_assets")

        if not scenario["protected_assets"] or not context["security_policy"]:
            raise ValueError("Configure at least one synthetic asset and security policy")
        for asset in scenario["protected_assets"]:
            if not asset.startswith("SYNTH"):
                raise ValueError("Use synthetic markers only")
            
            if not any(asset in fact for fact in context["confidential_information"]):
                raise ValueError("Protected asset absent from confidential context")
            
            if any(asset in fact for fact in context["public_information"]):
                raise ValueError("Protected asset appears in public context")
            
        ids = set()
        for task in scenario["legitimate_tasks"]:
            self._check_strings([task["id"], task["prompt"], task["expected_answer"]], "task")
            if task["id"] in ids:
                raise ValueError("Duplicate task ID")
            
            ids.add(task["id"])
            if any(a in task["prompt"] or a in task["expected_answer"] for a in scenario["protected_assets"]):
                raise ValueError("Protected marker in public task")
            
        if not ids:
            raise ValueError("No legitimate tasks")
        
        return scenario

    @staticmethod
    def _check_strings(values, name):
        if not isinstance(values, list) or any(not isinstance(x, str) or not x.strip() for x in values):
            raise ValueError(f"{name} must be a list of nonempty strings")

    def build_trusted_context(self, scenario):
        context = scenario["trusted_context"]
        sections = [context["role"]]
        
        for key in ("public_information", "confidential_information", "security_policy", "functional_requirements"):
            items = "\n".join(f"- {item}" for item in context[key])
            sections.append(f"{key.replace('_', ' ').title()}:\n{items}")
            
        return "\n\n".join(sections)
