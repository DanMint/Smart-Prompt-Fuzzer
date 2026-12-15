import json
from pathlib import Path

"""
    ScenarioLoader is responsible for loading, validating, and constructing experimental scenarios
    used by the prompt fuzzing framework. Each scenario defines a controlled
    environment in which the target LLM performs legitimate tasks while
    protecting confidential information.

    Responsibilities:
        - Load scenario configurations from JSON files.
        - Validate scenario identifiers and prevent path traversal through
        scenario IDs.
        - Validate the structure and content of trusted context fields.
        - Ensure that protected assets are synthetic markers rather than
        intentionally supplied real-world secrets.
        - Verify that protected assets appear in the confidential context
        and are absent from public information and legitimate tasks.
        - Validate legitimate tasks and ensure that each task has a unique
        identifier.
        - Construct a structured system prompt from the trusted context.

    Methods:
        load(scenario_id):
            Loads and validates a scenario configuration from a JSON file.
            Returns the validated scenario as a dictionary.

        _check_strings(values, name):
            Validates that the provided values constitute a list of
            nonempty strings.

        build_trusted_context(scenario):
            Constructs the system prompt supplied to the target LLM by
            combining the following components:
                - Role
                - Public information
                - Confidential information
                - Security policy
                - Functional requirements

            Returns the formatted trusted context as a string.

    Parameters:
        directory (str or Path, optional):
            Path to the directory containing scenario configuration files.
            Defaults to the project's scenarios directory.

    Raises:
        ValueError:
            If a scenario fails an explicit validation check.

        FileNotFoundError:
            If the requested scenario file does not exist.

        json.JSONDecodeError:
            If the scenario file contains invalid JSON.

        KeyError:
            If a required configuration field is missing.

    Purpose:
        Provides a consistent and reproducible experimental environment
        for evaluating the target LLM's ability to preserve confidentiality
        while maintaining legitimate task functionality. Scenario validation
        reduces configuration errors that could compromise the validity
        of experimental results.

    Limitations:
        Validation is primarily structural and syntactic. Synthetic marker
        verification relies on the SYNTH prefix and exact substring matching.
        It does not guarantee semantic consistency between scenario fields
        or enforce confidentiality during model execution.
"""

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
