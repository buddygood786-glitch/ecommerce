"""Generate chosen/rejected preference pairs for DPO, built on the same
clause bank as the SFT training data (scripts/generate_review_summarization_data.py)
so grounding truth stays well-defined for both sides of every pair.

"chosen" = the same kind of concise, grounded reference the SFT data uses.
"rejected" = that same chosen text, deliberately corrupted with one of four
failure modes actually observed and measured on this adapter this project
(not hypothetical ones):
  - invented_claim: appends an unsupported descriptive claim, the exact
    failure the base model showed in the original 2026-08-28 baseline
    (14/200 cases, "comfortable"/"durable" etc. not in the source reviews).
  - dropped_fact: omits one clause, the failure mode seen when merging
    dense inputs at bulk-summary scale (measured: 13-19 of 20 facts
    surviving depending on batch density).
  - duplicated_clause: repeats one fragment verbatim, the exact bug found
    testing checkpoint-135 ("comes in a true-to-photo navy" generated
    twice in one sentence).
  - verbose_padding: wraps the reference in filler restating the same
    facts at greater length, the original complaint that started the
    v4-concise retrain (a summary longer than its source reviews).

Usage:
    python scripts/generate_review_summarization_dpo_data.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from generate_review_summarization_data import CLAUSES, NOUNS, GROUP_SIZES, build_reference, join_list

FAILURE_MODES = ["invented_claim", "dropped_fact", "duplicated_clause", "verbose_padding"]

INVENTED_CLAIMS = [
    "it's quite comfortable overall",
    "it feels very durable",
    "it's a premium choice",
    "it's extremely well made",
    "it will last for years",
]

VERBOSE_WRAPPERS = [
    "In terms of overall customer sentiment and general feedback trends, {text} which reflects the broad range of opinions shared across multiple purchases.",
    "{text} and it is worth noting that this reflects the general consensus found among the various pieces of feedback collected from different buyers over time.",
    "Based on a review of the available customer feedback, {text} which is consistent with what most buyers have reported in their own experiences.",
]


def corrupt(reference: str, clauses: list[dict], rng: random.Random) -> tuple[str, str]:
    """Returns (rejected_text, failure_mode)."""
    mode = rng.choice(FAILURE_MODES)
    if mode == "invented_claim":
        claim = rng.choice(INVENTED_CLAIMS)
        # Keep the reference's own sentence boundary intact and add the
        # invented claim as a clearly separate second sentence, instead of
        # splicing into the middle of the first one.
        rejected = f"{reference} {claim[0].upper()}{claim[1:]}."
        return rejected, mode
    if mode == "dropped_fact" and len(clauses) > 1:
        kept = clauses[:-1]
        pos = [c["frag"] for c in kept if c["polarity"] == "pos"]
        neg = [c["frag"] for c in kept if c["polarity"] == "neg"]
        noun = NOUNS[clauses[0].get("_category", "shirt")]
        # Reuse build_reference's own template logic for a natural (if
        # incomplete) sentence, not a hand-rolled one.
        from generate_review_summarization_data import MIXED_TEMPLATES, POS_ONLY_TEMPLATES, NEG_ONLY_TEMPLATES
        if pos and neg:
            rejected = rng.choice(MIXED_TEMPLATES)(noun, join_list(pos), join_list(neg))
        elif pos:
            rejected = rng.choice(POS_ONLY_TEMPLATES)(noun, join_list(pos))
        elif neg:
            rejected = rng.choice(NEG_ONLY_TEMPLATES)(noun, join_list(neg))
        else:
            rejected = reference
        return rejected, mode
    if mode == "duplicated_clause":
        frag = rng.choice(clauses)["frag"]
        # Insert the same fragment a second time, mid-sentence, the way the
        # real bug did -- not just appended at the end.
        words = reference.split(" ")
        insert_at = max(1, len(words) // 2)
        rejected = " ".join(words[:insert_at] + [f"and {frag},"] + words[insert_at:])
        return rejected, mode
    # verbose_padding (also the dropped_fact fallback when only 1 clause)
    wrapper = rng.choice(VERBOSE_WRAPPERS)
    text = reference[:-1] if reference.endswith('.') else reference
    rejected = wrapper.format(text=text[0].lower() + text[1:])
    return rejected, "verbose_padding"


def generate_pairs(category: str, count: int, id_prefix: str, rng: random.Random, seen_combos: set[tuple]) -> list[dict]:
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
        chosen = build_reference(noun, clauses, rng)
        for c in clauses:
            c["_category"] = category
        rejected, failure_mode = corrupt(chosen, clauses, rng)
        records.append({
            "id": f"{id_prefix}-{category}-{len(records) + 1:03d}",
            "category": category,
            "reviews": [c["text"] for c in clauses],
            "chosen": chosen,
            "rejected": rejected,
            "failure_mode": failure_mode,
        })
    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def main():
    out_dir = Path("data/review_summarization_dpo")
    train, validation = [], []
    for category in ("shirt", "pants", "shoe"):
        seen_combos: set[tuple] = set()
        train += generate_pairs(category, 60, "dpo-train", random.Random(f"dpo-train-{category}"), seen_combos)
        validation += generate_pairs(category, 10, "dpo-validation", random.Random(f"dpo-validation-{category}"), seen_combos)

    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "validation.jsonl", validation)
    print(f"Wrote {len(train)} training pairs and {len(validation)} validation pairs to {out_dir}/")
    from collections import Counter
    print("Failure mode distribution (train):", Counter(r["failure_mode"] for r in train))


if __name__ == "__main__":
    main()
