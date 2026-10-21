"""Model-free tests for preference prediction data preparation and scoring."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from promoterx.preference_prediction import (  # noqa: E402
    PreferenceDatasetError,
    prepare_recorded_profiles,
    prepare_recorded_splits,
    model_input,
    prepare_synthetic_splits,
    select_precision_flags,
    summarize_scores,
    synthetic_preference_score,
    validate_score_output,
)


def product(
    product_id: str,
    *,
    category: str = "headphones",
    color: str = "black",
    material: str = "plastic",
    use_case: str = "daily",
    features: list[str] | None = None,
    price: float | None = None,
) -> dict:
    value = {
        "id": product_id,
        "category": category,
        "attributes": {
            "color": color,
            "material": material,
            "use_case": use_case,
            "features": features or [],
        },
    }
    if price is not None:
        value["price"] = price
    return value


class PreferencePredictionTests(unittest.TestCase):
    def test_training_precision_uses_fp16_for_t4_and_bf16_when_available(self) -> None:
        self.assertEqual(select_precision_flags(False), (False, True))
        self.assertEqual(select_precision_flags(True), (True, False))

    def test_synthetic_score_rewards_matching_attributes_and_price(self) -> None:
        history = [
            {
                "action": "purchase",
                "product": product(
                    "anchor", features=["noise cancellation"], price=1500
                ),
            }
        ]
        close_match = product(
            "match", features=["noise cancellation"], price=1500
        )
        poor_match = product(
            "other",
            category="speaker",
            color="white",
            material="wood",
            use_case="outdoor",
            features=["water resistant"],
            price=5000,
        )
        self.assertGreater(
            synthetic_preference_score(history, close_match),
            synthetic_preference_score(history, poor_match),
        )
        self.assertEqual(synthetic_preference_score(history, close_match), 1.0)

    def test_splits_are_nonempty_disjoint_and_test_is_not_training_eligible(self) -> None:
        train = [
            product("tr-a", color="blue"),
            product("tr-b", color="red"),
            product("tr-c", color="green"),
        ]
        validation = [
            product("va-a", category="speaker", color="blue"),
            product("va-b", category="speaker", color="red"),
            product("va-c", category="speaker", color="green"),
        ]
        test = [
            product("te-a", category="watch", color="blue"),
            product("te-b", category="watch", color="red"),
            product("te-c", category="watch", color="green"),
        ]

        datasets, counts = prepare_synthetic_splits(train, validation, test)

        self.assertEqual(set(datasets), {"train", "validation", "test"})
        for split, records in datasets.items():
            self.assertTrue(records)
            self.assertEqual(counts[split], len(records))
            self.assertTrue(all(row["source_type"] == "synthetic" for row in records))
            self.assertEqual(
                all(row["training_allowed"] for row in records),
                split != "test",
            )
            for row in records:
                self.assertGreaterEqual(row["preference_score"], 0)
                self.assertLessEqual(row["preference_score"], 1)

    def test_shared_cross_split_product_signatures_are_excluded(self) -> None:
        datasets, _ = prepare_synthetic_splits(
            [
                product("train-shared", color="purple"),
                product("train-unique-a", color="blue"),
                product("train-unique-b", color="red"),
            ],
            [
                product("validation-shared", color=" purple "),
                product("validation-unique-a", color="gray"),
                product("validation-unique-b", color="white"),
            ],
            [
                product("test-unique-a", category="watch", color="gold"),
                product("test-unique-b", category="watch", color="silver"),
            ],
        )
        used_ids = {
            split: {
                row["profile_id"].removeprefix("synthetic-")
                for row in rows
            }
            for split, rows in datasets.items()
        }
        self.assertNotIn("train-shared", used_ids["train"])
        self.assertNotIn("validation-shared", used_ids["validation"])

    def test_recorded_examples_do_not_leak_candidate_into_history(self) -> None:
        events = [
            {"action": "view", "product": product("seen")},
            {"action": "purchase", "product": product("target", color="blue")},
        ]
        records = prepare_recorded_profiles([{"id": "customer-1", "events": events}])
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["preference_score"], 1.0)
        self.assertEqual(records[0]["interaction_history"][0]["product"]["id"], "seen")
        self.assertEqual(records[0]["candidate_product"]["id"], "target")
        self.assertNotEqual(records[0]["profile_id"], "customer-1")

    def test_recorded_single_event_profiles_do_not_create_fake_targets(self) -> None:
        self.assertEqual(
            prepare_recorded_profiles(
                [{"id": "customer-1", "events": [{"action": "purchase", "product": product("p")}]}]
            ),
            [],
        )

    def test_recorded_splits_are_profile_disjoint_and_test_is_ineligible(self) -> None:
        def profile(profile_id: str) -> dict:
            return {
                "id": profile_id,
                "events": [
                    {"action": "view", "product": product(f"{profile_id}-a")},
                    {"action": "like", "product": product(f"{profile_id}-b", color="blue")},
                ],
            }

        splits = prepare_recorded_splits(
            [profile("train-customer")],
            [profile("validation-customer")],
            [profile("test-customer")],
        )
        self.assertTrue(splits["train"][0]["training_allowed"])
        self.assertTrue(splits["validation"][0]["training_allowed"])
        self.assertFalse(splits["test"][0]["training_allowed"])
        with self.assertRaisesRegex(PreferenceDatasetError, "must not overlap"):
            prepare_recorded_splits(
                [profile("shared-customer")],
                [profile("shared-customer")],
                [profile("test-customer")],
            )

    def test_score_parser_rejects_malformed_or_out_of_range_outputs(self) -> None:
        self.assertEqual(validate_score_output('{"score":0.75}'), 0.75)
        for output in ('{"score":1.2}', '{"score":true}', "score: 0.5", "[]"):
            with self.subTest(output=output), self.assertRaises(PreferenceDatasetError):
                validate_score_output(output)

    def test_model_input_uses_recent_history_and_omits_record_ids(self) -> None:
        history = [
            {
                "action": "view",
                "product": product(f"old-{index}", color=f"shade-{index}"),
            }
            for index in range(21)
        ]
        record = {
            "interaction_history": history,
            "candidate_product": product("candidate"),
        }
        prompt = model_input(record)
        self.assertNotIn("shade-0", prompt)
        self.assertIn("shade-1", prompt)
        self.assertIn("shade-20", prompt)
        self.assertNotIn('"old-0"', prompt)
        self.assertNotIn('"candidate"', prompt)
        self.assertEqual(prompt.count('"action":"view"'), 20)

    def test_evaluation_metrics_measure_score_error(self) -> None:
        metrics = summarize_scores(
            [
                {"target": 0.8, "prediction": 0.7},
                {"target": 0.2, "prediction": 0.6},
            ]
        )
        self.assertEqual(metrics["records"], 2)
        self.assertEqual(metrics["mean_absolute_error"], 0.25)
        self.assertEqual(metrics["within_0_15"], 0.5)


if __name__ == "__main__":
    unittest.main()
