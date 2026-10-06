"""Tests for the four-adapter registry and readiness guard."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from promoterx.adapters import (  # noqa: E402
    AdapterNotReadyError,
    Task,
    get_adapter,
    list_adapters,
    route_task,
)


class AdapterRegistryTests(unittest.TestCase):
    def test_exactly_four_tasks_are_registered(self) -> None:
        adapters = list_adapters()
        self.assertEqual(len(adapters), 4)
        self.assertEqual({adapter.task for adapter in adapters}, set(Task))

    def test_each_adapter_has_a_config(self) -> None:
        for adapter in list_adapters():
            self.assertTrue(adapter.config_path.is_file())

    def test_still_planned_adapters_have_no_fake_weights(self) -> None:
        still_planned = {Task.PRODUCT_COPYWRITING, Task.PREFERENCE_PREDICTION, Task.RECOMMENDATION_EXPLANATION}
        for task in still_planned:
            adapter = get_adapter(task)
            self.assertIsNone(adapter.weights_path)
            self.assertFalse(adapter.is_ready)

    def test_review_summarization_is_trained_and_ready(self) -> None:
        adapter = get_adapter(Task.REVIEW_SUMMARIZATION)
        self.assertIsNotNone(adapter.weights_path)
        self.assertTrue(adapter.is_ready)
        route_task(Task.REVIEW_SUMMARIZATION)  # must not raise

    def test_untrained_adapter_cannot_be_activated(self) -> None:
        with self.assertRaises(AdapterNotReadyError):
            route_task(Task.PREFERENCE_PREDICTION)

    def test_router_can_inspect_planned_adapter(self) -> None:
        adapter = route_task("product_copywriting", require_ready=False)
        self.assertEqual(adapter, get_adapter(Task.PRODUCT_COPYWRITING))



class ReadinessArtifactTests(unittest.TestCase):
    def test_ready_requires_existing_artifact(self):
        from dataclasses import replace
        from promoterx.adapters import AdapterStatus
        adapter = get_adapter(Task.PRODUCT_COPYWRITING)
        missing = replace(adapter, status=AdapterStatus.READY, weights_path=Path('/nonexistent/promoterx/weights'))
        self.assertFalse(missing.is_ready)

if __name__ == "__main__":
    unittest.main()
