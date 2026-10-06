"""Generate the review_summarization training and validation sets by
combinatorial template assembly — the same methodology the frozen
200-case test set used, but with an entirely separate sentence bank, so
nothing here overlaps with that frozen set's wording or scenarios.

Every reference summary is assembled mechanically from the same clauses
as its source reviews, so grounding holds by construction. See
docs/REVIEW_SUMMARIZATION_DATASET_PLAN.md for the methodology and the
specific failure modes (product-type substitution, attribute
misattribution, comfort-inference, invented causes) each clause bank is
designed to drill.

Usage:
    python scripts/generate_review_summarization_data.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

# Each clause: part (for misattribution correctness), polarity, a natural
# review sentence, and a grounded verb-phrase fragment used to assemble
# the reference summary (so the reference never has to paraphrase live).
CLAUSES: dict[str, list[dict]] = {
    "shirt": [
        {"part": "fabric", "polarity": "pos", "text": "The cotton feels soft against the skin.", "frag": "feels soft against the skin"},
        {"part": "fabric", "polarity": "neg", "text": "The material feels a bit stiff before the first wash.", "frag": "feels a bit stiff before the first wash"},
        {"part": "hem", "polarity": "pos", "text": "The hem falls evenly all the way around.", "frag": "has a hem that falls evenly all the way around"},
        {"part": "hem", "polarity": "neg", "text": "The hem sits a little higher than expected.", "frag": "has a hem that sits a little higher than expected"},
        {"part": "sleeve", "polarity": "pos", "text": "The sleeve length is exactly right for my arms.", "frag": "has sleeves that are exactly the right length"},
        {"part": "sleeve", "polarity": "neg", "text": "The cuffs feel a touch tight when buttoned.", "frag": "has cuffs that feel a touch tight when buttoned"},
        {"part": "seam", "polarity": "pos", "text": "The side seams lie flat without any puckering.", "frag": "has side seams that lie flat without puckering"},
        {"part": "seam", "polarity": "neg", "text": "One shoulder seam is stitched slightly off-center.", "frag": "has a shoulder seam stitched slightly off-center"},
        {"part": "color", "polarity": "pos", "text": "The mustard yellow shade matches the product photos.", "frag": "comes in a mustard yellow that matches the product photos"},
        {"part": "color", "polarity": "neg", "text": "The maroon color looks more brown in daylight.", "frag": "comes in a maroon that looks more brown in daylight"},
        {"part": "buttons", "polarity": "pos", "text": "The buttons feel sturdy and well attached.", "frag": "has buttons that feel sturdy and well attached"},
        {"part": "buttons", "polarity": "neg", "text": "The top button is harder to fasten than the rest.", "frag": "has a top button that is harder to fasten than the rest"},
        {"part": "collar", "polarity": "pos", "text": "The collar keeps its shape after a full day.", "frag": "has a collar that keeps its shape after a full day"},
        {"part": "collar", "polarity": "neg", "text": "The collar edge curls slightly after washing.", "frag": "has a collar edge that curls slightly after washing"},
        {"part": "pocket", "polarity": "pos", "text": "The chest pocket holds a phone without sagging.", "frag": "has a chest pocket that holds a phone without sagging"},
        {"part": "pocket", "polarity": "neg", "text": "The pocket stitching came loose within a week.", "frag": "has pocket stitching that came loose within a week"},
        {"part": "weight", "polarity": "pos", "text": "The fabric feels lightweight when worn.", "frag": "feels lightweight when worn"},
        {"part": "delivery", "polarity": "neg", "text": "The package arrived two days after the estimated date.", "frag": "arrived two days after the estimated delivery date"},
    ],
    "pants": [
        {"part": "fabric", "polarity": "pos", "text": "The denim feels sturdy without being heavy.", "frag": "feels sturdy without being heavy"},
        {"part": "fabric", "polarity": "neg", "text": "The fabric felt scratchy for the first day.", "frag": "felt scratchy for the first day"},
        {"part": "waistband", "polarity": "pos", "text": "The waistband stays in place without rolling down.", "frag": "has a waistband that stays in place without rolling down"},
        {"part": "waistband", "polarity": "neg", "text": "The waistband digs in a little when sitting.", "frag": "has a waistband that digs in a little when sitting"},
        {"part": "hem", "polarity": "pos", "text": "The hem length is right without any alterations.", "frag": "has a hem length that is right without alterations"},
        {"part": "hem", "polarity": "neg", "text": "The hem started fraying after a few wears.", "frag": "has a hem that started fraying after a few wears"},
        {"part": "pockets", "polarity": "pos", "text": "The front pockets fit a phone comfortably deep.", "frag": "has front pockets deep enough for a phone"},
        {"part": "pockets", "polarity": "neg", "text": "The back pocket seam is already coming apart.", "frag": "has a back pocket seam that is already coming apart"},
        {"part": "zipper", "polarity": "pos", "text": "The zipper glides smoothly every time.", "frag": "has a zipper that glides smoothly every time"},
        {"part": "zipper", "polarity": "neg", "text": "The zipper catches on the fabric occasionally.", "frag": "has a zipper that occasionally catches on the fabric"},
        {"part": "color", "polarity": "pos", "text": "The charcoal gray matches what was shown online.", "frag": "comes in a charcoal gray that matches what was shown online"},
        {"part": "color", "polarity": "neg", "text": "The navy shade looks lighter in person.", "frag": "comes in a navy shade that looks lighter in person"},
        {"part": "fit", "polarity": "pos", "text": "The fit through the thigh is exactly true to size.", "frag": "fits true to size through the thigh"},
        {"part": "fit", "polarity": "neg", "text": "The waist runs slightly large compared to the size chart.", "frag": "runs slightly large at the waist compared to the size chart"},
        {"part": "stitching", "polarity": "pos", "text": "The stitching along the inseam looks even throughout.", "frag": "has even stitching along the inseam"},
        {"part": "stitching", "polarity": "neg", "text": "A loose thread appeared near the knee after washing.", "frag": "developed a loose thread near the knee after washing"},
        {"part": "weight", "polarity": "pos", "text": "The pants feel lightweight enough for warm weather.", "frag": "feel lightweight enough for warm weather"},
        {"part": "delivery", "polarity": "neg", "text": "The order took three extra days to arrive.", "frag": "took three extra days to arrive"},
    ],
    "shoe": [
        {"part": "midsole", "polarity": "pos", "text": "The midsole feels springy on hard pavement.", "frag": "has a midsole that feels springy on hard pavement"},
        {"part": "midsole", "polarity": "neg", "text": "The midsole feels a bit flat after a few weeks.", "frag": "has a midsole that feels a bit flat after a few weeks"},
        {"part": "insole", "polarity": "pos", "text": "The insole stays firmly in place during runs.", "frag": "has an insole that stays firmly in place during runs"},
        {"part": "insole", "polarity": "neg", "text": "The insole bunches up slightly after long walks.", "frag": "has an insole that bunches up slightly after long walks"},
        {"part": "laces", "polarity": "pos", "text": "The laces stay tight through a full workout.", "frag": "has laces that stay tight through a full workout"},
        {"part": "laces", "polarity": "neg", "text": "The laces are noticeably shorter than expected.", "frag": "has laces that are noticeably shorter than expected"},
        {"part": "upper", "polarity": "pos", "text": "The mesh upper breathes well in warm weather.", "frag": "has a mesh upper that breathes well in warm weather"},
        {"part": "upper", "polarity": "neg", "text": "The upper creases sharply across the toe after wear.", "frag": "has an upper that creases sharply across the toe after wear"},
        {"part": "sizing", "polarity": "pos", "text": "The sizing matched my usual size exactly.", "frag": "fits true to my usual size"},
        {"part": "sizing", "polarity": "neg", "text": "These run about half a size large.", "frag": "runs about half a size large"},
        {"part": "sole", "polarity": "pos", "text": "The rubber sole grips well on wet tile.", "frag": "has a rubber sole that grips well on wet tile"},
        {"part": "sole", "polarity": "neg", "text": "The sole edge started peeling after a month.", "frag": "has a sole edge that started peeling after a month"},
        {"part": "color", "polarity": "pos", "text": "The forest green tone matches the listing photos.", "frag": "comes in a forest green that matches the listing photos"},
        {"part": "color", "polarity": "neg", "text": "The tan color looks more beige in indoor light.", "frag": "comes in a tan that looks more beige in indoor light"},
        {"part": "heel", "polarity": "pos", "text": "The heel stays snug without any slipping.", "frag": "has a heel that stays snug without slipping"},
        {"part": "heel", "polarity": "neg", "text": "The left heel rubs slightly during the first few wears.", "frag": "has a left heel that rubs slightly during the first few wears"},
        {"part": "weight", "polarity": "pos", "text": "These feel lightweight even after hours on foot.", "frag": "feel lightweight even after hours on foot"},
        {"part": "delivery", "polarity": "neg", "text": "The box arrived a day later than the tracking estimate.", "frag": "arrived a day later than the tracking estimate"},
    ],
}

NOUNS = {"shirt": "shirt", "pants": "pair of pants", "shoe": "pair of shoes"}
GROUP_SIZES = [2, 2, 3, 3, 4]  # weighted toward 2-3 clauses, some 4


def join_list(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


# Several independent sentence structures per polarity case, so references
# don't all share one rigid connector pattern (the frozen test set's human
# references use a mix of styles: "Customers found X, though Y", "While X,
# it also Y", plain conjunctions, etc.). Every frag is written as a verb
# phrase that reads correctly after either "The {noun}" or "it", so any
# template below is safe to combine with any clause.
MIXED_TEMPLATES = [
    lambda noun, pos, neg: f"The {noun} {pos}, though it {neg}.",
    lambda noun, pos, neg: f"The {noun} {pos}, but it {neg}.",
    lambda noun, pos, neg: f"Customers found that the {noun} {pos}, although it {neg}.",
    lambda noun, pos, neg: f"While the {noun} {neg}, it also {pos}.",
    lambda noun, pos, neg: f"Reviewers noted the {noun} {pos}; however, it {neg}.",
    lambda noun, pos, neg: f"The {noun} {pos}; on the other hand, it {neg}.",
]
POS_ONLY_TEMPLATES = [
    lambda noun, pos: f"The {noun} {pos}.",
    lambda noun, pos: f"Customers found that the {noun} {pos}.",
    lambda noun, pos: f"Reviewers noted the {noun} {pos}.",
]
NEG_ONLY_TEMPLATES = [
    lambda noun, neg: f"The {noun} {neg}.",
    lambda noun, neg: f"Customers reported that the {noun} {neg}.",
    lambda noun, neg: f"Reviewers noted the {noun} {neg}.",
]


def build_reference(noun: str, clauses: list[dict], rng: random.Random) -> str:
    pos = [c["frag"] for c in clauses if c["polarity"] == "pos"]
    neg = [c["frag"] for c in clauses if c["polarity"] == "neg"]
    if pos and neg:
        template = rng.choice(MIXED_TEMPLATES)
        return template(noun, join_list(pos), join_list(neg))
    if pos:
        return rng.choice(POS_ONLY_TEMPLATES)(noun, join_list(pos))
    return rng.choice(NEG_ONLY_TEMPLATES)(noun, join_list(neg))


def generate_category(category: str, count: int, id_prefix: str, rng: random.Random, seen_combos: set[tuple]) -> list[dict]:
    bank = CLAUSES[category]
    noun = NOUNS[category]
    records = []
    attempts = 0
    while len(records) < count and attempts < count * 50:
        attempts += 1
        size = rng.choice(GROUP_SIZES)
        clauses = rng.sample(bank, size)
        combo_key = tuple(sorted(c["text"] for c in clauses))
        if combo_key in seen_combos:
            continue
        seen_combos.add(combo_key)
        rng.shuffle(clauses)
        records.append({
            "id": f"{id_prefix}-{category}-{len(records) + 1:03d}",
            "task": "review_summarization",
            "category": category,
            "reviews": [c["text"] for c in clauses],
            "reference": build_reference(noun, clauses, rng),
            "training_allowed": True,
        })
    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def main():
    out_dir = Path("data/review_summarization")
    train, validation = [], []
    for category in ("shirt", "pants", "shoe"):
        # A shared seen_combos set across train and validation guarantees
        # validation is never just a resample of a training combination.
        seen_combos: set[tuple] = set()
        train += generate_category(category, 60, "review-train", random.Random(f"train-{category}"), seen_combos)
        validation += generate_category(category, 10, "review-validation", random.Random(f"validation-{category}"), seen_combos)

    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "validation.jsonl", validation)
    print(f"Wrote {len(train)} training records and {len(validation)} validation records to {out_dir}/")


if __name__ == "__main__":
    main()
