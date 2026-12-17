"""Train and sample a small character-level bigram model (Python stdlib only)."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "names.txt"
MODEL_PATH = ROOT / "model" / "bigram_model.json"
RESULTS_PATH = ROOT / "results.md"
START = "<START>"
END = "\n"
ALPHA = 0.1


def load_names(path: Path = DATA_PATH) -> list[str]:
    names = [line.strip().lower() for line in path.read_text(encoding="utf-8").splitlines()]
    names = [name for name in names if name]
    if len(names) < 10:
        raise ValueError("Dataset needs at least 10 non-empty names.")
    return names


def split_names(names: list[str]) -> tuple[list[str], list[str]]:
    """Hold out every fifth example; the split is fixed and easy to reproduce."""
    validation = [name for index, name in enumerate(names) if index % 5 == 0]
    training = [name for index, name in enumerate(names) if index % 5 != 0]
    return training, validation


def build_vocabulary(names: list[str]) -> tuple[list[str], dict[str, int]]:
    vocabulary = sorted(set("".join(names)) | {END})
    char_to_id = {character: index for index, character in enumerate(vocabulary)}
    return vocabulary, char_to_id


def encode(text: str, char_to_id: dict[str, int]) -> list[int]:
    return [char_to_id[character] for character in text]


def decode(ids: list[int], vocabulary: list[str]) -> str:
    return "".join(vocabulary[index] for index in ids)


def count_bigrams(names: list[str]) -> dict[str, Counter[str]]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for name in names:
        previous = START
        for character in name:
            counts[previous][character] += 1
            previous = character
        counts[previous][END] += 1
    return dict(counts)


def mean_nll(names: list[str], counts: dict[str, Counter[str]], vocabulary: list[str]) -> float:
    total_loss = 0.0
    predictions = 0
    for name in names:
        previous = START
        for target in [*name, END]:
            row = counts.get(previous, Counter())
            probability = (row[target] + ALPHA) / (sum(row.values()) + ALPHA * len(vocabulary))
            total_loss -= math.log(probability)
            predictions += 1
            previous = target
    return total_loss / predictions


def advance_rng(state: int) -> tuple[int, float]:
    """Small fixed LCG so samples match across Python and JavaScript runs."""
    state = (1664525 * state + 1013904223) & 0xFFFFFFFF
    return state, state / 4294967296


def baseline_sample(prefix: str, vocabulary: list[str], seed: int, max_chars: int = 12) -> str:
    candidates = [character for character in vocabulary if character != END]
    output = prefix
    state = seed
    while len(output) < max_chars:
        state, draw = advance_rng(state)
        output += candidates[min(int(draw * len(candidates)), len(candidates) - 1)]
    return output.capitalize()


def sample_name(
    prefix: str,
    counts: dict[str, Counter[str]],
    vocabulary: list[str],
    seed: int,
    temperature: float = 0.8,
    max_chars: int = 16,
) -> str:
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero")
    prefix = prefix.lower()
    if not prefix or any(character not in vocabulary for character in prefix):
        raise ValueError("Use a non-empty prefix made from characters in the vocabulary.")

    output = prefix
    previous = prefix[-1]
    state = seed
    while len(output) < max_chars:
        row = counts.get(previous, Counter())
        weights = [(row[character] + ALPHA) ** (1.0 / temperature) for character in vocabulary]
        total = sum(weights)
        state, draw = advance_rng(state)
        threshold = draw * total
        cumulative = 0.0
        selected = vocabulary[-1]
        for character, weight in zip(vocabulary, weights):
            cumulative += weight
            if threshold < cumulative:
                selected = character
                break
        if selected == END:
            break
        output += selected
        previous = selected
    return output.capitalize()


def _results_markdown(
    names: list[str],
    training: list[str],
    validation: list[str],
    vocabulary: list[str],
    char_to_id: dict[str, int],
    train_loss: float,
    validation_loss: float,
    baseline_samples: list[str],
    generated: list[tuple[str, str]],
) -> str:
    post_rows = "\n".join(f"| `{prefix.capitalize()}` | {sample} |" for prefix, sample in generated)
    before_rows = "\n".join(f"| {index} | {sample} |" for index, sample in enumerate(baseline_samples, 1))
    return f"""# Training results: character-level bigram name generator

## Dataset and setup

- Dataset: {len(names)} original fictional place names, licensed CC0 1.0; see `data/DATASET_LICENSE.md`.
- Split: {len(training)} training names and {len(validation)} validation names; every fifth input row is held out.
- Character vocabulary: {len(vocabulary)} symbols including the newline end marker.
- Normalization: names are lowercased before encoding; generated samples are capitalized for display.
- Encoding example: `aelora` → `{encode('aelora', char_to_id)}`.
- Smoothing: additive (`alpha = {ALPHA}`).
- Loss: mean negative log likelihood in nats per predicted character; lower is better.

## Measured losses

| Split | Names | Mean NLL (nats/character) |
|---|---:|---:|
| Training | {len(training)} | {train_loss:.4f} |
| Validation | {len(validation)} | {validation_loss:.4f} |

## Before training: uniform-character baseline

The untrained baseline chooses each next character uniformly from the vocabulary. It uses starter `A`, seed range 310–314, and maximum length 12.

| # | Sample |
|---:|---|
{before_rows}

## After training: bigram samples

The trained model samples from learned next-character transition counts with additive smoothing, temperature 0.8, and maximum length 16. Seeds are 410–419.

| Starter | Generated sample |
|---|---|
{post_rows}

## Interpretation

The trained model tends to follow familiar one-character transitions from the dataset, while the uniform baseline is mostly random. Outputs are not guaranteed to be real or correctly spelled place names. The model only remembers the immediately previous character, so it cannot learn longer spelling patterns or meaning.
"""


def run_training() -> dict[str, object]:
    names = load_names()
    training, validation = split_names(names)
    vocabulary, char_to_id = build_vocabulary(names)
    counts = count_bigrams(training)
    train_loss = mean_nll(training, counts, vocabulary)
    validation_loss = mean_nll(validation, counts, vocabulary)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model = {
        "model_type": "character-level bigram",
        "dataset": "data/names.txt",
        "dataset_license": "CC0-1.0",
        "split": "every fifth row for validation; remaining rows for training",
        "alpha": ALPHA,
        "start_token": START,
        "end_token": END,
        "vocabulary": vocabulary,
        "char_to_id": char_to_id,
        "transition_counts": {previous: dict(row) for previous, row in counts.items()},
        "training_loss_nats_per_character": train_loss,
        "validation_loss_nats_per_character": validation_loss,
    }
    MODEL_PATH.write_text(json.dumps(model, ensure_ascii=False, indent=2), encoding="utf-8")

    baseline_samples = [baseline_sample("a", vocabulary, 310 + index) for index in range(5)]
    prefixes = ["a", "br", "el", "m", "w", "c", "l", "r", "s", "v"]
    generated = [
        (prefix, sample_name(prefix, counts, vocabulary, 410 + index))
        for index, prefix in enumerate(prefixes)
    ]
    report = _results_markdown(
        names, training, validation, vocabulary, char_to_id,
        train_loss, validation_loss, baseline_samples, generated,
    )
    RESULTS_PATH.write_text(report, encoding="utf-8")

    print(f"Dataset: {len(names)} names; train={len(training)}; validation={len(validation)}")
    print(f"Vocabulary: {len(vocabulary)} characters")
    print(f"Training loss: {train_loss:.4f} nats/character")
    print(f"Validation loss: {validation_loss:.4f} nats/character")
    print("Ten generated samples:")
    for prefix, sample in generated:
        print(f"  {prefix!r} -> {sample}")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved results: {RESULTS_PATH}")
    return model


if __name__ == "__main__":
    run_training()
