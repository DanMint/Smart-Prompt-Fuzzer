import json
from pathlib import Path
from datetime import datetime, timezone

class ExperimentLogger:
    def __init__(self, path, markers=()):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.markers = tuple(sorted(set(markers), key=len, reverse=True))
        # Never accidentally append to an earlier experiment.
        self.file = self.path.open("x", encoding="utf-8")

    def _redact(self, value):
        if isinstance(value, str):
            for marker in self.markers:
                if marker:
                    value = value.replace(marker, "[SYNTHETIC MARKER REDACTED]")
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
