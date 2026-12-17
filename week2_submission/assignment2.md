# Assignment 2: Language Model Training

## Project overview

The mini-project trains a character-level **bigram language model** on a small set of fictional place names. A bigram model predicts the next character from the one character immediately before it. The model is intentionally small so each stage can be inspected.

## 1. Prepare a small text dataset

The dataset is `mini_project/data/names.txt`. It contains original fictional place names created for this exercise and released under the CC0 1.0 Universal dedication; see `mini_project/data/DATASET_LICENSE.md`. Each line is one example. This avoids mixing sources with uncertain licenses.

## 2. Build a character vocabulary

The model lowercases each name before reading it as a sequence of characters. Its vocabulary is the sorted set of lowercase characters found in the dataset, plus a newline character used as the end-of-name marker. A special `<START>` marker indicates the beginning of a name. The vocabulary maps each character to an integer ID; decoding maps IDs back to characters. Generated names are capitalized for display.

For example, `Aelora` is normalized to `aelora`, then encoded as a sequence of IDs corresponding to `a`, `e`, `l`, `o`, `r`, and `a`. The model also learns a transition from `<START>` to the first character and from the last character to the end marker.

## 3. Encode and decode text

The `encode()` function converts characters into vocabulary IDs. The `decode()` function turns IDs back into readable characters. Keeping these functions separate makes it clear how raw text becomes model input and how predicted tokens become generated text.

## 4. Create separate training and validation data

The program uses a reproducible 80/20 split: every fifth name is reserved for validation and the remaining four are used for training. Only training names contribute transition counts. Validation names are held out and used to measure how well the learned character transitions fit unseen examples.

## 5. Train a bigram language model and record its losses

Training counts how often each character follows each previous character in the training set. At prediction time, add-0.1 smoothing gives every possible next character a small nonzero probability. The training and validation losses are average negative log probabilities, measured in **nats per predicted character**; lower values indicate that the model assigned higher probability to the observed next characters. The exact results are recorded in `mini_project/results.md` and can be reproduced with `python train_bigram.py`.

This is count-based training, not gradient descent. The model stores transition counts and vocabulary rather than neural-network weights.

## 6. Compare generated samples before and after training

Before training, the baseline picks characters uniformly from the vocabulary. After training, the bigram model samples a next character from the learned transition probabilities, using a starter prefix such as `A` or `Br`. The before/after examples and ten trained samples are in `mini_project/results.md`. The trained outputs resemble names more often, but they can still be misspelled or nonsensical because the model sees only one previous character.

## Concept note: self-attention

Self-attention lets a transformer weigh relationships between positions across a sequence. For example, when processing a later character or word, the model can use information from several earlier positions, not only the immediately previous one. The bigram model in this project has no self-attention: it has a one-character context. That makes it useful as a baseline for seeing what longer context mechanisms improve.

## Results summary

See `mini_project/results.md` for the measured training and validation loss, generation settings, before/after examples, and ten generated samples. The source dataset and saved model are included in the mini-project folder.
