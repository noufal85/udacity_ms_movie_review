import ast
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


NOTEBOOK_PATH = Path(__file__).parents[1] / "starter" / "SentimentScope_starter.ipynb"


@pytest.fixture(scope="module")
def notebook():
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def code(notebook):
    return "\n\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )


def definition_source(code, name):
    tree = ast.parse(code)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            return ast.get_source_segment(code, node)
    raise AssertionError(f"{name} is not defined in the notebook")


def test_notebook_has_no_unfinished_code_todos(code):
    assert "TODO" not in code


def test_dataset_paths_point_to_all_four_imdb_splits(code):
    expected_paths = {
        "train_pos_path": "aclImdb/train/pos",
        "train_neg_path": "aclImdb/train/neg",
        "test_pos_path": "aclImdb/test/pos",
        "test_neg_path": "aclImdb/test/neg",
    }
    tree = ast.parse(code)
    assignments = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and isinstance(node.value, ast.Constant):
                assignments[target.id] = node.value.value
    for name, suffix in expected_paths.items():
        assert str(assignments.get(name, "")).replace("\\", "/").endswith(suffix)


def test_load_dataset_reads_only_text_files_in_stable_order(code, tmp_path):
    namespace = {"os": os}
    exec(definition_source(code, "load_dataset"), namespace)
    (tmp_path / "b.txt").write_text("second", encoding="utf-8")
    (tmp_path / "a.txt").write_text("first", encoding="utf-8")
    (tmp_path / "ignore.csv").write_text("ignored", encoding="utf-8")

    assert namespace["load_dataset"](tmp_path) == ["first", "second"]


class TinyTokenizer:
    def __call__(self, text, **kwargs):
        max_length = kwargs["max_length"]
        token = min(len(text), 99)
        return {"input_ids": torch.tensor([[token] * max_length])}


def test_imdb_dataset_returns_fixed_length_tensor_and_integer_label(code):
    namespace = {
        "Dataset": Dataset,
        "MAX_LENGTH": 8,
        "torch": torch,
        "pd": pd,
    }
    exec(definition_source(code, "IMDBDataset"), namespace)
    frame = pd.DataFrame({"review": ["great", "bad"], "label": [1, 0]})
    dataset = namespace["IMDBDataset"](frame, TinyTokenizer(), max_length=8)

    input_ids, label = dataset[0]
    assert len(dataset) == 2
    assert input_ids.shape == (8,)
    assert input_ids.dtype == torch.long
    assert isinstance(label, (int, np.integer))
    assert label == 1


class IdentityBlock(nn.Module):
    def __init__(self, config):
        super().__init__()

    def forward(self, inputs):
        return inputs


def test_demogpt_produces_two_logits_per_review(code):
    namespace = {"nn": nn, "torch": torch, "Block": IdentityBlock}
    exec(definition_source(code, "DemoGPT"), namespace)
    config = {
        "vocabulary_size": 32,
        "d_embed": 12,
        "context_size": 6,
        "layers_num": 2,
        "num_classes": 2,
    }
    model = namespace["DemoGPT"](config)
    logits = model(torch.randint(0, 32, (4, 6)))

    assert logits.shape == (4, 2)


class SignClassifier(nn.Module):
    def forward(self, input_ids):
        score = input_ids[:, 0].float()
        return torch.stack((-score, score), dim=1)


def test_calculate_accuracy_evaluates_all_samples_as_percentage(code):
    namespace = {"torch": torch}
    exec(definition_source(code, "calculate_accuracy"), namespace)
    inputs = torch.tensor([[1], [-1], [2], [-2]])
    labels = torch.tensor([1, 0, 0, 0])
    loader = DataLoader(list(zip(inputs, labels)), batch_size=3)

    accuracy = namespace["calculate_accuracy"](
        SignClassifier(), loader, torch.device("cpu")
    )

    assert accuracy == pytest.approx(75.0)


def test_training_loop_contains_complete_optimization_step(code):
    required_fragments = (
        "model(input_ids)",
        "criterion(logits, labels)",
        "optimizer.zero_grad()",
        "loss.backward()",
        "optimizer.step()",
    )
    for fragment in required_fragments:
        assert fragment in code


def test_notebook_contains_two_labelled_visualizations_and_results_summary(notebook):
    code = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    markdown = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )
    assert code.count("plt.") + code.count("sns.") >= 2
    assert code.count("set_title") + code.count("title(") >= 2
    assert "Test Accuracy" in code
    assert "Key takeaways" in markdown
    assert "TODO" not in markdown
