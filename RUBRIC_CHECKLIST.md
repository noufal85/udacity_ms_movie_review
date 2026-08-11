# Rubric checklist

| Criterion | Implementation and evidence | Status |
|---|---|---|
| Load train and test datasets with a helper | `load_dataset()` reads sorted UTF-8 `.txt` files; notebook assertions verify 25,000 rows and two columns in each DataFrame. | Verified |
| Explore with descriptive statistics and visualizations | DataFrame summaries, class counts, per-label review-length statistics, a labeled class bar chart, and a labeled length histogram are saved in the notebook output. | Verified |
| Implement a custom PyTorch dataset | `IMDBDataset.__init__`, `__len__`, and `__getitem__` tokenize to 128 IDs and return integer labels; supplied assertions and local acceptance tests pass. | Verified |
| Customize `DemoGPT` for binary classification | Mean pooling and a two-class linear head produce `(batch_size, 2)` logits; supplied shape assertions pass. | Verified |
| Implement `calculate_accuracy()` | Evaluation mode, no-gradient inference, argmax predictions, full-sample accumulation, and percentage output are implemented and tested. | Verified |
| Complete the training loop | Forward pass, cross-entropy loss, gradient reset, backward pass, optimizer step, loss logging, and per-epoch validation are executed for three epochs. | Verified |
| Achieve greater than 75% test accuracy | Saved notebook output reports **76.68%** on all 25,000 test reviews. | Verified |
| Summarize results and list at least two takeaways | The notebook conclusion summarizes the workflow and lists three takeaways. | Verified |
| Provide a model checkpoint | `starter/sentiment_scope_model.pt` contains the trained state, configuration, tokenizer name, and test accuracy. | Verified |

## Validation commands

```bash
python -m pytest -q
cd starter
jupyter nbconvert --to notebook --execute --inplace SentimentScope_starter.ipynb --ExecutePreprocessor.timeout=-1
```
