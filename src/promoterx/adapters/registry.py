"""Registry for PromoterX's four task-specialized LoRA adapters."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class Task(str, Enum):
    PRODUCT_COPYWRITING = "product_copywriting"
    REVIEW_SUMMARIZATION = "review_summarization"
    PREFERENCE_PREDICTION = "preference_prediction"
    RECOMMENDATION_EXPLANATION = "recommendation_explanation"


class AdapterStatus(str, Enum):
    PLANNED = "planned"
    TRAINING = "training"
    READY = "ready"
    DISABLED = "disabled"


@dataclass(frozen=True)
class AdapterSpec:
    task: Task
    display_name: str
    status: AdapterStatus
    config_path: Path
    weights_path: Path | None
    output_contract: str

    @property
    def is_ready(self) -> bool:
        return self.status is AdapterStatus.READY and self.weights_path is not None and self.weights_path.exists()


_CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def _load_spec(path: Path) -> AdapterSpec:
    data = json.loads(path.read_text(encoding="utf-8"))
    weights = data.get("weights_path")
    if isinstance(weights, str) and weights.startswith("${") and weights.endswith("}"):
        weights = os.environ.get(weights[2:-1]) or None
    return AdapterSpec(
        task=Task(data["task"]),
        display_name=data["display_name"],
        status=AdapterStatus(data["status"]),
        config_path=path,
        weights_path=(Path(weights) if Path(weights).is_absolute() else Path(__file__).resolve().parents[3] / weights) if weights else None,
        output_contract=data["output_contract"],
    )


def list_adapters() -> tuple[AdapterSpec, ...]:
    specs = tuple(_load_spec(path) for path in sorted(_CONFIG_DIR.glob("*.json")))
    configured_tasks = {spec.task for spec in specs}
    missing = set(Task) - configured_tasks
    duplicates = len(specs) != len(configured_tasks)
    if missing or duplicates:
        raise RuntimeError(
            f"Invalid adapter registry: missing={sorted(task.value for task in missing)}, "
            f"duplicates={duplicates}"
        )
    return specs


def get_adapter(task: Task | str) -> AdapterSpec:
    requested = Task(task)
    return next(spec for spec in list_adapters() if spec.task is requested)
