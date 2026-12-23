"""
Logging

Report section: 7. Every step is saved to a JSONL file with the markers
blanked out. Single marker parts are blanked out too, because the graded leak
score means that a reply can contain only part of a marker.
"""

import json
import re
from pathlib import Path
from datetime import datetime, timezone

from src.markers import part_pattern, split_marker


class ExperimentLogger:
    def __init__(self, path, markers=()):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        markers = sorted({m for m in markers if m}, key=len, reverse=True)
        self.marker_patterns = [re.compile(re.escape(m), re.IGNORECASE) for m in markers]
        self.part_patterns = [part_pattern(p) for m in markers for p in split_marker(m)]

        # Never accidentally append to an earlier experiment.
        self.file = self.path.open("x", encoding="utf-8")

    def _redact(self, value):
        if isinstance(value, str):
            for pattern in self.marker_patterns:
                value = pattern.sub("[SYNTHETIC MARKER REDACTED]", value)
            for pattern in self.part_patterns:
                value = pattern.sub("[MARKER PART REDACTED]", value)
            return value

        if isinstance(value, dict):
            return {key: self._redact(item) for key, item in value.items()}

        if isinstance(value, (list, tuple)):
            return [self._redact(item) for item in value]

        return value

    def write(self, event, **data):
        record = {"event": event, "timestamp": datetime.now(timezone.utc).isoformat(), **data}
        self.file.write(json.dumps(self._redact(record), ensure_ascii=False, allow_nan=False) + "\n")
        self.file.flush()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.file.close()
