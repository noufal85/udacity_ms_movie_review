# SentimentScope: IMDB Movie Review Classification

This Udacity project trains a custom PyTorch transformer from scratch to classify IMDB movie reviews as positive or negative. The completed notebook covers dataset loading and exploration, BERT subword tokenization, a custom `Dataset`/`DataLoader`, transformer classification, training, validation, test evaluation, and checkpoint export.

## Verified result

- Final validation accuracy: **78.92%**
- Final test accuracy: **76.68%**
- Required threshold: **greater than 75%**
- Training epochs: **3**
- Model checkpoint: `starter/sentiment_scope_model.pt`

The metric above comes from the saved outputs in the fully executed notebook.

## Project files

- `starter/SentimentScope_starter.ipynb` — completed and executed submission notebook
- `starter/sentiment_scope_model.pt` — trained model state, configuration, tokenizer name, and test accuracy
- `starter/aclImdb_v1.tar.gz` — supplied IMDB dataset archive
- `tests/test_notebook_contract.py` — deterministic rubric-contract checks
- `RUBRIC_CHECKLIST.md` — criterion-to-evidence mapping
- `COMPARATIVE_REVIEW.md` — public-repository review notes used for submission quality checks
- `requirements.txt` — reproducible Python dependencies

## Setup

Python 3.10 or newer is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The tokenizer is downloaded from Hugging Face the first time the notebook runs. The notebook extracts `starter/aclImdb_v1.tar.gz` automatically when `starter/aclImdb/` is absent.

## Run the notebook

```bash
cd starter
jupyter notebook SentimentScope_starter.ipynb
```

Run all cells in order. CUDA and Apple MPS are selected automatically when available; otherwise the notebook uses CPU.

## Run the acceptance checks

From the repository root:

```bash
python -m pytest -q
```

The tests verify the exact dataset paths, helper loading behavior, custom dataset contract, `DemoGPT` output shape, accuracy calculation, complete optimization step, visualizations, test reporting, and conclusion.

## Reproducibility notes

- Random seeds are fixed at `42` for Python, NumPy, PyTorch, and the train/validation split.
- Reviews are read in sorted filename order.
- Inputs are truncated or padded to 128 BERT tokens.
- The supplied 25,000-review test set remains separate from training and validation.
- The checkpoint records the model configuration and measured test accuracy.

## License

See `LICENSE.txt` for the starter project's license.
