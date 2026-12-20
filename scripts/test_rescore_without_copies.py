"""
Tests for 13_rescore_without_copies.py. Small synthetic data; no AWID3 and
no training of neural networks.

    python -m pytest scripts/test_rescore_without_copies.py
"""

import ast
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "rescore", SCRIPTS / "13_rescore_without_copies.py")
rs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rs)


def call_kwargs(script, cls):
    tree = ast.parse((SCRIPTS / script).read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "id", getattr(n.func, "attr", "")) == cls]
    found = {tuple(sorted((k.arg, ast.dump(k.value)) for k in c.keywords
                          if k.arg != "random_state")) for c in calls}
    assert len(found) == 1, (script, cls, found)
    return {k.arg: ast.literal_eval(k.value) for k in calls[0].keywords
            if k.arg != "random_state"}


@pytest.mark.parametrize("script", ["03_train_baselines.py",
                                    "05_train_flattened_ablation.py",
                                    "09_mean_pooling.py", "08_shuffle_test.py",
                                    "10_split_variance.py"])
def test_tree_settings_match_the_stage_scripts(script):
    for cls, make in (("DecisionTreeClassifier", rs.make_decision_tree),
                      ("RandomForestClassifier", rs.make_random_forest)):
        source = (SCRIPTS / script).read_text(encoding="utf-8")
        if f"{cls}(" not in source:
            continue
        theirs = call_kwargs(script, cls)
        ours = make(5).get_params()
        assert {k: ours[k] for k in theirs} == theirs
        assert ours["random_state"] == 5


def test_published_numbers_match_the_readme():
    readme = (SCRIPTS.parent / "README.md").read_text(encoding="utf-8")
    names = {"DecisionTree": "Decision Tree", "RandomForest": "Random Forest",
             "XGBoost": "XGBoost", "LSTM": "LSTM", "CNN": "CNN"}
    for model, label in names.items():
        row = next(l for l in readme.splitlines() if l.startswith(f"| {label} |"))
        cells = [c.strip(" *%") for c in row.split("|")[2:4]]
        assert float(cells[0]) == rs.PUBLISHED_NOISY[(model, "single_packet")]
        assert float(cells[1]) == rs.PUBLISHED_NOISY[(model, "ten_packet")]


def test_copy_masks():
    rng = np.random.RandomState(0)
    train = rng.normal(size=(5, 10, 3)).astype(np.float32)
    test = np.stack([train[1],                      # exact copy
                     train[2][rng.permutation(10)],  # same packets, new order
                     rng.normal(size=(10, 3)).astype(np.float32)])  # new
    m = rs.copy_masks(train, test)
    assert m["all"].tolist() == [True, True, True]
    assert m["no_exact_copy"].tolist() == [False, True, True]
    assert m["no_copy_any_order"].tolist() == [False, False, True]


def test_single_packet_scores_use_every_packet_of_kept_windows():
    masks = {"all": np.array([True, True]), "no_exact_copy": np.array([False, True])}
    y = np.array([0, 0, 1, 1])                       # 2 windows x 2 packets
    pred = np.array([0, 1, 1, 1])
    s = rs.scores(y, pred, masks, per_window=2)
    assert s["accuracy_all"] == 0.75 and s["n_all"] == 4
    assert s["accuracy_no_exact_copy"] == 1.0 and s["n_no_exact_copy"] == 2


def test_recorder_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(rs, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(rs, "PRED_DIR", tmp_path / "p")
    masks = rs.copy_masks(np.zeros((1, 2, 1)), np.ones((3, 2, 1)))
    rec = rs.Recorder("x")
    rec.add({"model": "M", "split_seed": 7}, np.array([0, 1, 1]),
            np.array([0, 1, 0]), np.array([1, 1, 1]), masks)
    again = rs.Recorder("x")
    assert again.done(model="M", split_seed=7)
    assert not again.done(model="M", split_seed=42)
    assert len(again.rows) == 2


def test_shared_windows(tmp_path, monkeypatch):
    X = np.zeros((5, 2, 1), np.float32)
    X[3:] = 1.0
    X[4, 0, 0] = np.nan                 # a blank makes this window different
    np.savez(tmp_path / "raw_windows.npz", X=X,
             y=np.array(["A", "A", "B", "B", "B"]))
    monkeypatch.setattr(rs, "DATA_DIR", tmp_path)
    assert rs.shared_windows() == [{"A": 2, "B": 1}]


def fake_results(tmp_path, monkeypatch, flat_shuffle_cost=0.5, gap=0.2):
    """Hand-made primary_raw.csv / splits_raw.csv with known answers."""
    monkeypatch.setattr(rs, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(rs, "shared_windows", lambda: [])
    acc = {s: 0.0 for s in rs.SUBSETS}

    def row(**k):
        value = k.pop("value")
        return {**k, **{f"accuracy_{s}": value for s in acc},
                **{f"macro_f1_{s}": value for s in acc},
                **{f"n_{s}": 100 for s in acc}}

    primary = [row(model=m, context=c, condition=cond, value=v)
               for m in ("DecisionTree", "RandomForest", "XGBoost", "CNN", "LSTM")
               for c, v in (("single_packet", 0.6), ("ten_packet", 0.8))
               for cond in ("clean", "noisy")]
    splits = []
    for split, bump in ((42, 0.0), (7, 0.01), (2718, 0.02)):
        for seed in (42, 123):
            for i, m in enumerate(rs.TREES + rs.NETS):
                splits.append(row(model=m, order="ordered",
                                  representation="flattened", split_seed=split,
                                  model_seed=seed, condition="noisy",
                                  value=0.85 + bump + gap * i / 100))
            for rep, v in (("single_packet", 0.6), ("mean_pooled", 0.7)):
                splits.append(row(model="RandomForest", order="ordered",
                                  representation=rep, split_seed=split,
                                  model_seed=seed, condition="noisy", value=v))
            for m in ("RandomForest", "Transformer"):
                splits.append(row(model=m, order="shuffled",
                                  representation="flattened", split_seed=split,
                                  model_seed=seed, condition="noisy",
                                  value=0.85 + bump - flat_shuffle_cost / 100))
            splits.append(row(model="RandomForest", order="ordered",
                              representation="flattened", split_seed=split,
                              model_seed=seed, condition="clean", value=0.95))
    pd.DataFrame(primary).to_csv(tmp_path / "primary_raw.csv", index=False)
    pd.DataFrame(splits).to_csv(tmp_path / "splits_raw.csv", index=False)


def test_claims_hold_on_results_built_to_pass(tmp_path, monkeypatch):
    fake_results(tmp_path, monkeypatch, flat_shuffle_cost=-10)
    rs.summarise()
    import json
    c = json.load(open(tmp_path / "summary.json"))["claims"][rs.HEADLINE]
    assert c["context_helps_every_model"]["holds"]
    assert c["averaging_then_packets"]["holds"]
    assert c["no_model_reliably_better"]["holds"]
    assert c["no_model_reliably_better"]["n_pairs"] == 21


def test_claims_fail_on_results_built_to_fail(tmp_path, monkeypatch):
    fake_results(tmp_path, monkeypatch, flat_shuffle_cost=30, gap=1500)
    rs.summarise()
    import json
    c = json.load(open(tmp_path / "summary.json"))["claims"][rs.HEADLINE]
    assert not c["order_does_not_matter"]["holds"]
    assert not c["no_model_reliably_better"]["holds"]
