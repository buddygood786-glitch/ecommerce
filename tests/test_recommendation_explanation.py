"""Lightweight, model-free tests for Adapter 4 data preparation and grounding."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from promoterx.recommendation_explanation import (  # noqa: E402
    RecommendationDatasetError,
    SYSTEM_PROMPT,
    prepare_datasets,
    prepare_synthetic_splits,
    select_evaluation_records,
    score_explanation,
    summarize_evaluation_metrics,
    validate_explanation,
    validate_match_evidence,
)


def product(product_id: str, category: str, color: str, material: str) -> dict:
    return {
        "id": product_id,
        "category": category,
        "subcategory": category,
        "attributes": {
            "color": color,
            "material": material,
            "use_case": "daily",
        },
    }


def profile(profile_id: str, category: str = "lamp") -> dict:
    return {
        "id": profile_id,
        "task": "preference_prediction",
        "events": [
            {
                "action": "view",
                "product": {
                    "category": category,
                    "attributes": {
                        "color": "blue",
                        "material": "cotton",
                        "use_case": "daily",
                    },
                },
            },
            {
                "action": "purchase",
                "product": {
                    "category": category,
                    "attributes": {
                        "color": "blue",
                        "material": "cotton",
                        "use_case": "daily",
                    },
                },
            },
        ],
    }


class RecommendationExplanationDataTests(unittest.TestCase):
    def test_system_prompt_does_not_claim_preferences_are_recorded_interactions(self) -> None:
        self.assertIn("supplied verified preference matches", SYSTEM_PROMPT)
        self.assertIn("do not imply that they came from recorded user interactions", SYSTEM_PROMPT)
        self.assertNotIn("recorded interaction preferences", SYSTEM_PROMPT.casefold())

    def test_synthetic_splits_exclude_shared_normalized_signatures(self) -> None:
        train_products = [
            product("train-blue", "shirt", "blue", "cotton"),
            product("train-red", "shirt", "red", "cotton"),
            product("train-green", "shirt", "green", "linen"),
            product("train-shared", "shirt", "purple", "linen"),
        ]
        validation_products = [
            product("validation-shared", " SHIRT ", "  PURPLE ", " linen "),
            product("validation-black", "shirt", "black", "cotton"),
            product("validation-gray", "shirt", "gray", "linen"),
        ]
        test_products = [
            product("test-sneaker", "shoe", "white", "leather"),
            product("test-boot", "shoe", "brown", "leather"),
            product("test-sandal", "shoe", "black", "canvas"),
        ]

        datasets, report = prepare_synthetic_splits(
            train_products,
            validation_products,
            test_products,
            seed=23,
        )

        self.assertEqual(
            report["train"]["excluded_shared_signature_products"],
            1,
        )
        self.assertEqual(
            report["validation"]["excluded_shared_signature_products"],
            1,
        )
        signature_groups = {
            split: {
                tuple(row["synthetic_profile"]["signature"])
                for row in records
            }
            for split, records in datasets.items()
        }
        self.assertFalse(signature_groups["train"] & signature_groups["validation"])
        self.assertFalse(signature_groups["train"] & signature_groups["test"])
        self.assertFalse(signature_groups["validation"] & signature_groups["test"])

    def test_synthetic_profiles_and_examples_are_labelled_and_grounded(self) -> None:
        datasets, report = prepare_synthetic_splits(
            [
                product("train-blue", "shirt", "blue", "cotton"),
                product("train-red", "shirt", "red", "cotton"),
                product("train-green", "shirt", "green", "linen"),
            ],
            [
                product("validation-blue", "pants", "blue", "cotton"),
                product("validation-red", "pants", "red", "cotton"),
                product("validation-green", "pants", "green", "linen"),
            ],
            [
                product("test-blue", "shoe", "blue", "cotton"),
                product("test-red", "shoe", "red", "cotton"),
                product("test-green", "shoe", "green", "linen"),
            ],
        )

        self.assertEqual(set(datasets), {"train", "validation", "test"})
        for split, records in datasets.items():
            self.assertTrue(records)
            self.assertEqual(report[split]["verified_matches"], len(records))
            for record in records:
                self.assertEqual(record["source_type"], "synthetic")
                self.assertEqual(record["source_profile_type"], "synthetic")
                self.assertEqual(record["synthetic_profile"]["source_type"], "synthetic")
                self.assertTrue(record["source_profile_id"].startswith("synthetic-signature-"))
                self.assertEqual(
                    record["synthetic_profile"]["preferences"],
                    record["preferences"],
                )
                self.assertNotIn("recorded", record["reference"])
                verified = validate_match_evidence(record["product"], record["matches"])
                self.assertEqual(verified, record["matches"])
                self.assertEqual(
                    validate_explanation(
                        record["reference"],
                        record["product"],
                        record["matches"],
                    ),
                    [],
                )
                for match in verified:
                    product_value = (
                        record["product"]["category"]
                        if match["field"] == "category"
                        else record["product"]["attributes"][match["field"]]
                    )
                    self.assertEqual(match["value"].casefold(), product_value.casefold())
                    self.assertIn(match["value"], record["reference"])

    def test_synthetic_preparation_rejects_empty_or_insufficient_splits(self) -> None:
        with self.assertRaisesRegex(RecommendationDatasetError, "empty split"):
            prepare_synthetic_splits(
                [product("train-a", "shirt", "blue", "cotton")],
                [product("validation-a", "pants", "blue", "cotton")],
                [],
            )

        with self.assertRaisesRegex(
            RecommendationDatasetError,
            "insufficient split",
        ):
            prepare_synthetic_splits(
                [
                    product("train-shared-a", "shirt", "blue", "cotton"),
                    product("train-shared-b", "shirt", "red", "cotton"),
                ],
                [
                    product("validation-shared-a", "shirt", "blue", "cotton"),
                    product("validation-shared-b", "shirt", "red", "cotton"),
                ],
                [
                    product("test-blue", "shoe", "blue", "leather"),
                    product("test-red", "shoe", "red", "leather"),
                ],
            )

    def test_recorded_interactions_are_recomputed_and_exactly_matched(self) -> None:
        train_products = [
            product("lamp-blue", "lamp", "blue", "cotton"),
            product("lamp-red", "lamp", "red", "cotton"),
        ]
        validation_products = [
            product("furniture-blue", "furniture", "blue", "cotton"),
            product("furniture-red", "furniture", "red", "cotton"),
        ]
        train, validation = prepare_datasets(
            train_products,
            validation_products,
            [profile("profile-a"), profile("profile-b")],
            seed=10,
        )

        self.assertTrue(train)
        self.assertTrue(validation)
        self.assertEqual({row["source_type"] for row in train + validation}, {"recorded_interactions"})
        self.assertEqual({row["category"] for row in train + validation}, {"lamp", "furniture"})
        for row in train + validation:
            self.assertTrue(row["training_allowed"])
            self.assertTrue(row["matches"])
            for match in row["matches"]:
                self.assertEqual(match["value"].casefold(), match["product_value"].casefold())
        color_preference = next(
            entry
            for row in train + validation
            for preference in row["preferences"]
            if preference["field"] == "color"
            for entry in preference["values"]
            if entry["value"] == "blue"
        )
        self.assertEqual(color_preference["score"], 4)

    def test_matching_is_exact_and_does_not_invent_matches(self) -> None:
        with self.assertRaisesRegex(RecommendationDatasetError, "exactly match"):
            validate_match_evidence(
                {"category": "lamp", "attributes": {"color": "navy"}},
                [{"field": "color", "value": "blue", "score": 3}],
            )

    def test_missing_preferences_require_explicit_synthetic_opt_in(self) -> None:
        train_products = [
            product("train-a", "wearable", "blue", "cotton"),
            product("train-b", "wearable", "blue", "cotton"),
        ]
        validation_products = [
            product("validation-a", "decor", "blue", "cotton"),
            product("validation-b", "decor", "blue", "cotton"),
        ]
        with self.assertRaisesRegex(RecommendationDatasetError, "No recorded preference profiles"):
            prepare_datasets(train_products, validation_products)

        train, validation = prepare_datasets(
            train_products,
            validation_products,
            include_synthetic=True,
            seed=3,
        )
        self.assertTrue(train)
        self.assertTrue(validation)
        self.assertEqual({row["source_type"] for row in train + validation}, {"synthetic"})
        self.assertTrue(all(row["source_profile_id"].startswith("synthetic-") for row in train + validation))
        self.assertTrue(
            all(row["synthetic_profile"]["source_type"] == "synthetic"
                for row in train + validation)
        )
        self.assertTrue(
            all("recorded" not in row["reference"].casefold()
                for row in train + validation)
        )
        self.assertTrue(
            all(row["product_id"] != row["source_profile_id"].removeprefix("synthetic-")
                for row in train + validation)
        )

    def test_recorded_profiles_are_group_split_without_overlap(self) -> None:
        products = [
            product(f"product-{index}", "lamp", "blue", "cotton")
            for index in range(8)
        ]
        train, validation = prepare_datasets(
            products[:4],
            products[4:],
            [profile(f"profile-{index}") for index in range(5)],
            seed=99,
        )
        train_profiles = {row["source_profile_id"] for row in train}
        validation_profiles = {row["source_profile_id"] for row in validation}
        self.assertFalse(train_profiles & validation_profiles)

    def test_grounding_validator_rejects_unsupported_claims(self) -> None:
        item = {
            "product": product("x", "lamp", "blue", "cotton"),
            "matches": [{"field": "color", "value": "blue", "score": 3}],
            "reference": "This product matches your recorded preferences for color blue.",
        }
        grounded = "This product matches your recorded preferences for color blue."
        self.assertEqual(validate_explanation(grounded, item["product"], item["matches"]), [])
        score = score_explanation(item, "This product is durable and waterproof.")
        self.assertFalse(score["grounded"])
        self.assertIn("waterproof", score["unsupported_tokens"])

    def test_grounding_does_not_promote_unmatched_product_facts_to_preferences(self) -> None:
        item = {
            "product": {
                "category": "shirt",
                "subcategory": "casual shirt",
                "attributes": {"color": "blue", "fit": "slim"},
            },
            "matches": [{"field": "color", "value": "blue", "score": 3}],
        }
        valid = "This product matches your recorded preferences for color blue."
        unsupported = (
            "This product matches your recorded preferences for color blue and slim."
        )

        self.assertEqual(
            validate_explanation(valid, item["product"], item["matches"]),
            [],
        )
        self.assertIn(
            "slim",
            validate_explanation(unsupported, item["product"], item["matches"]),
        )

    def test_grounding_requires_every_verified_match_in_the_explanation(self) -> None:
        item = {
            "product": product("shirt-blue", "shirt", "blue", "cotton"),
            "matches": [
                {"field": "color", "value": "blue", "score": 3},
                {"field": "material", "value": "cotton", "score": 2},
            ],
        }
        reference = "This product matches your recorded preferences for color blue and material cotton."
        only_strongest = "This product matches your recorded preferences for color blue."

        self.assertEqual(
            validate_explanation(reference, item["product"], item["matches"]),
            [],
        )
        self.assertIn(
            "<missing_match>",
            validate_explanation(only_strongest, item["product"], item["matches"]),
        )
        scored = score_explanation(
            {**item, "reference": reference},
            only_strongest,
        )
        self.assertEqual(scored["match_coverage"], 0.5)

    def test_real_evaluation_rejects_synthetic_records(self) -> None:
        records = [
            {"id": "real-1", "source_type": "recorded_interactions"},
            {"id": "synthetic-1", "source_type": "synthetic"},
        ]

        with self.assertRaisesRegex(RecommendationDatasetError, "cannot include synthetic"):
            select_evaluation_records(records, "real")
        self.assertEqual(select_evaluation_records(records[1:], "synthetic"), records[1:])
        self.assertEqual(select_evaluation_records(records, "all"), records)

    def test_all_evaluation_metrics_are_reported_separately_by_source(self) -> None:
        results = [
            {
                "id": "real-1",
                "source_type": "recorded_interactions",
                "grounded": True,
                "match_coverage": 1.0,
                "rouge_l": 0.8,
            },
            {
                "id": "real-2",
                "source_type": "recorded_interactions",
                "grounded": False,
                "match_coverage": 0.5,
                "rouge_l": 0.4,
            },
            {
                "id": "synthetic-1",
                "source_type": "synthetic",
                "grounded": True,
                "match_coverage": 1.0,
                "rouge_l": 1.0,
            },
        ]

        summary = summarize_evaluation_metrics(results)

        self.assertEqual(summary["recorded_interactions"]["sample_count"], 2)
        self.assertEqual(summary["recorded_interactions"]["grounded_rate"], 0.5)
        self.assertEqual(summary["recorded_interactions"]["mean_match_coverage"], 0.75)
        self.assertEqual(summary["synthetic"]["sample_count"], 1)
        self.assertEqual(summary["synthetic"]["grounded_rate"], 1.0)
        self.assertEqual(summary["synthetic"]["average_rouge_l"], 1.0)
        self.assertEqual(set(summary), {"recorded_interactions", "synthetic"})

    def test_dataset_generation_is_reproducible(self) -> None:
        train_products = [
            product(f"train-{index}", "lamp", "blue", "cotton")
            for index in range(4)
        ]
        validation_products = [
            product(f"validation-{index}", "decor", "blue", "cotton")
            for index in range(4)
        ]
        profiles = [profile(f"profile-{index}") for index in range(5)]
        first = prepare_datasets(train_products, validation_products, profiles, seed=11)
        second = prepare_datasets(train_products, validation_products, profiles, seed=11)
        self.assertEqual(first, second)

    def test_dataset_writer_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "train.jsonl"
            target.write_text("preserve\n", encoding="utf-8")
            from promoterx.recommendation_explanation import write_jsonl

            with self.assertRaises(FileExistsError):
                write_jsonl(target, [])
            self.assertEqual(target.read_text(encoding="utf-8"), "preserve\n")


if __name__ == "__main__":
    unittest.main()
