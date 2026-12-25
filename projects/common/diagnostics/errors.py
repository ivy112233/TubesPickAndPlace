"""Structured errors shared by robot motion and task workflows."""

CATEGORIES = frozenset({
    "recognition", "servo", "grasp", "placement", "motion", "hardware",
    "operator", "unknown",
})


class TaskError(RuntimeError):
    """An execution failure with machine-readable provenance."""

    def __init__(self, category, code, message, **details):
        if category not in CATEGORIES:
            raise ValueError(f"Unknown failure category: {category}")
        super().__init__(message)
        self.category, self.code, self.details = category, code, details


