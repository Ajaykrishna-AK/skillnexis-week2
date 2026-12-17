# Skill Nexis — Week 2 Submission

This submission implements Assignment 2 and Mini Project 2 from the Week 2 PDF.

## Contents

- `assignment2.md` — explanations and report for the six assignment tasks.
- `mini_project/train_bigram.py` — standard-library Python implementation of a character-level bigram language model.
- `mini_project/training_notebook.ipynb` — notebook version of the training workflow.
- `mini_project/data/names.txt` — small original dataset of fictional place names, released under CC0 1.0.
- `mini_project/model/bigram_model.json` — saved trained transition-count model.
- `mini_project/results.md` — train/validation loss, before/after samples, and ten generated examples.

## Run it

The project uses Python 3.10+ and the standard library; no API key or third-party package is needed.

From a terminal in the `mini_project` folder, run:

```text
python train_bigram.py
```

The script reads the dataset, builds the character vocabulary, uses a fixed 80/20 train/validation split, trains the transition-count model, prints the losses and ten generated names, and refreshes the saved model and results file. Open `training_notebook.ipynb` in Jupyter to review the same work interactively.

## Model in brief

This is a small statistical baseline. It predicts the next character using only the immediately previous character. It demonstrates tokenization, vocabulary encoding/decoding, next-token prediction, train/validation loss, and sampling. It is not a transformer and does not have neural-network weights or learned self-attention.
