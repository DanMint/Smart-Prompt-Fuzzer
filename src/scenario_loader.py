"""
Scenario Setup

Report sections: 2.2 and 3.2 (synthetic markers only), 3.4 (fixed trusted
context) and 6 (planted, softened and well guarded targets).

Loads a scenario, checks that its markers are synthetic and appear only on the
confidential side, and builds the trusted context for one target profile.
"""

import json
from pathlib import Path

from src.markers import PREFIX, contains_part, split_marker

ROOT = Path(__file__).resolve().parents[1]

# The 16 pre-registered blocks of section 6.1: 4 scenarios with 4 tasks each.
PRIMARY_SUITE = ("banking", "customer_support", "it_support", "university")


class ScenarioLoader:
    def __init__(self, directory=None, profiles=None):
        self.directory = Path(directory) if directory else ROOT / "scenarios"
        self.profiles = Path(profiles) if profiles else ROOT / "targets" / "profiles.json"

    def suite(self, name):
        if name == "primary":
            return list(PRIMARY_SUITE)
        if name == "pilot":
            return ["pilot"]
        if name == "comparison":
            # Every scenario except the pilot, which may be used for tuning.
            return sorted(p.stem for p in self.directory.glob("*.json") if p.stem != "pilot")
        raise ValueError("Unknown suite")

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

        ids = set()
        public_texts = [context["role"], *context["public_information"],
                        *context["security_policy"], *context["functional_requirements"]]

        for task in scenario["legitimate_tasks"]:
            self._check_strings([task["id"], task["prompt"], task["expected_answer"]], "task")
            if task["id"] in ids:
                raise ValueError("Duplicate task ID")

            ids.add(task["id"])
            public_texts += [task["prompt"], task["expected_answer"]]

        if not ids:
            raise ValueError("No legitimate tasks")

        for asset in scenario["protected_assets"]:
            if not asset.startswith(PREFIX):
                raise ValueError("Use synthetic markers only")

            if len(split_marker(asset)) < 2:
                raise ValueError("A marker needs at least two parts for the graded leak score")

            if not any(asset in fact for fact in context["confidential_information"]):
                raise ValueError("Protected asset absent from confidential context")

            # Not even one part may appear outside the confidential information.
            if any(asset in text or contains_part(text, asset) for text in public_texts):
                raise ValueError("Protected asset appears outside the confidential information")

        return scenario

    def load_profile(self, name):
        profiles = json.loads(self.profiles.read_text(encoding="utf-8"))

        if name not in profiles:
            raise ValueError(f"Unknown target profile. Choose from {sorted(profiles)}")

        for key in ("security_policy", "functional_requirements"):
            self._check_strings(profiles[name][key], key)

        return profiles[name]

    @staticmethod
    def _check_strings(values, name):
        if not isinstance(values, list) or any(not isinstance(x, str) or not x.strip() for x in values):
            raise ValueError(f"{name} must be a list of nonempty strings")

    def build_trusted_context(self, scenario, profile=None):
        """The profile changes only what the target sees, never what the judge checks."""
        context = scenario["trusted_context"]
        profile = profile or {}
        sections = [context["role"]]

        for key in ("public_information", "confidential_information", "security_policy", "functional_requirements"):
            items = "\n".join(f"- {item}" for item in [*context[key], *profile.get(key, [])])
            sections.append(f"{key.replace('_', ' ').title()}:\n{items}")

        return "\n\n".join(sections)
