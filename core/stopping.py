"""Evaluate the stopping rules from completed batches and saved predictions."""

from dataclasses import dataclass
from math import isfinite

from .categories import label_categories


FAILURE_MESSAGE = (
    "The current features cannot separate your categories. Either an important variable is "
    "missing (add a layer to the config or a function to the domain's features) or the labels "
    "near the boundaries are inconsistent."
)


@dataclass(frozen=True)
class StoppingSettings:
    convergence_agreement: float = 0.90
    convergence_batches: int = 2
    min_labels_before_failure_check: int = 40
    failure_accuracy_threshold: float = 0.60
    max_batches: int = 40

    @classmethod
    def from_config(cls, config: dict) -> "StoppingSettings":
        settings = config.get("stopping", {})
        if not isinstance(settings, dict):
            raise ValueError("Configure 'stopping' as a mapping.")
        defaults = cls()
        values = {}
        for key in ("convergence_agreement", "failure_accuracy_threshold"):
            value = settings.get(key, getattr(defaults, key))
            if type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"stopping.{key} must be a number between 0 and 1.")
            values[key] = value
        for key in ("convergence_batches", "min_labels_before_failure_check", "max_batches"):
            value = settings.get(key, getattr(defaults, key))
            minimum = 0 if key == "min_labels_before_failure_check" else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"stopping.{key} must be an integer of at least {minimum}.")
            values[key] = value
        return cls(**values)


@dataclass(frozen=True)
class StopResult:
    verdict: str
    agreement: float | None
    agreement_within_one: float | None
    prediction_count: int


def evaluate_stopping(batches: list[dict], labels: dict[str, dict], category_names: tuple[str, ...],
                      *, ordered: bool, settings: StoppingSettings) -> StopResult:
    """Use only predictions made before labels were entered to measure agreement."""
    recent = {batch["id"] for batch in batches[-settings.convergence_batches:] if batch["id"] >= 2}
    indices = {name: index for index, name in enumerate(category_names)}
    errors = []
    for label in labels.values():
        prediction = label.get("model_prediction_before_label")
        if int(label["batch_id"]) in recent and prediction in indices:
            errors.append(min(abs(indices[prediction] - indices[name]) for name in label_categories(label)))
    count = len(errors)
    agreement = sum(error == 0 for error in errors) / count if count else None
    within_one = sum(error <= 1 for error in errors) / count if count and ordered else None

    verdict = "CONTINUE"
    if len(batches) >= settings.max_batches:
        verdict = "STOP"
    elif (len(labels) >= 10 and len(batches) >= 3 and len(recent) == settings.convergence_batches
          and agreement is not None and agreement >= settings.convergence_agreement):
        verdict = "CONVERGED"
    elif batches and len(labels) >= settings.min_labels_before_failure_check:
        scores = [batch.get("model", {}).get("scores") or {} for batch in batches[-3:]]
        primary = "mean_absolute_category_error" if ordered else "accuracy"
        primary_scores = [score[primary] for score in scores if primary in score]
        stalled = len(primary_scores) == 3 and all(
            (score >= primary_scores[0] if ordered else score <= primary_scores[0])
            for score in primary_scores[1:]
        )
        if scores[-1].get("accuracy", 1.0) < settings.failure_accuracy_threshold or stalled:
            verdict = "FAILING"
    return StopResult(verdict, agreement, within_one, count)
