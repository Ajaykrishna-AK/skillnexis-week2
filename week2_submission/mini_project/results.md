# Training results: character-level bigram name generator

## Dataset and setup

- Dataset: 115 original fictional place names, licensed CC0 1.0; see `data/DATASET_LICENSE.md`.
- Split: 92 training names and 23 validation names; every fifth input row is held out.
- Character vocabulary: 27 symbols including the newline end marker.
- Normalization: names are lowercased before encoding; generated samples are capitalized for display.
- Encoding example: `aelora` → `[1, 5, 12, 15, 18, 1]`.
- Smoothing: additive (`alpha = 0.1`).
- Loss: mean negative log likelihood in nats per predicted character; lower values indicate that the model assigned higher probability to the observed next characters.
- Computation note: these recorded values were generated with a JavaScript parity runner that implements the same formulas as `train_bigram.py`, because a Python runtime was unavailable in the authoring environment. Running the included Python script reproduces the metrics and refreshes this report.

## Measured losses

| Split | Names | Mean NLL (nats/character) |
|---|---:|---:|
| Training | 92 | 2.0669 |
| Validation | 23 | 2.6364 |

## Before training: uniform-character baseline

The untrained baseline chooses each next character uniformly from the vocabulary. It uses starter `A`, seed range 310–314, and maximum length 12.

| # | Sample |
|---:|---|
| 1 | Ajkcdzkzqfkl |
| 2 | Ajmterekoslx |
| 3 | Ajplfixvmfnj |
| 4 | Ajrdgzrgktov |
| 5 | Ajtvhrkrigqg |

## After training: bigram samples

The trained model samples from learned next-character transition counts with additive smoothing, temperature 0.8, and maximum length 16. Seeds are 410–419.

| Starter | Generated sample |
|---|---|
| `A` | Alenora |
| `Br` | Bren |
| `El` | Elerrrwivablowe |
| `M` | Meriven |
| `W` | Wiory |
| `C` | Ckhy |
| `L` | Le |
| `R` | Re |
| `S` | Spe |
| `V` | Velldevyhinosune |

## Interpretation

The trained model tends to follow familiar one-character transitions from the dataset, while the uniform baseline is mostly random. Outputs are not guaranteed to be real or correctly spelled place names. The model only remembers the immediately previous character, so it cannot learn longer spelling patterns or meaning.
