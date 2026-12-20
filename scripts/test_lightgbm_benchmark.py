"""
Tests for 12_lightgbm_benchmark.py. Small synthetic data; no AWID3 needed.

    python -m pytest scripts/test_lightgbm_benchmark.py
"""

import ast
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "bench", SCRIPTS / "12_lightgbm_benchmark.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def tree(script):
    return ast.parse((SCRIPTS / script).read_text(encoding="utf-8"))


def function(script, name):
    """A function's code as text, without its docstring."""
    node = next(n for n in tree(script).body
                if isinstance(n, ast.FunctionDef) and n.name == name)
    if ast.get_docstring(node):
        node.body = node.body[1:]
    return ast.dump(node)


def constants(script):
    out = {}
    for n in tree(script).body:
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
            try:
                out[n.targets[0].id] = ast.literal_eval(n.value)
            except ValueError:
                pass
    return out


def raw_windows(n=300, w=10, f=4, seed=0):
    rng = np.random.RandomState(seed)
    y = np.arange(n) % 3
    X = rng.normal(size=(n, w, f)).astype(np.float32) + y[:, None, None]
    X[rng.random(X.shape) < 0.3] = np.nan
    return X, y


@pytest.mark.parametrize("original, name", [
    ("03_train_baselines.py", "augment_with_noise"),
    ("05_train_flattened_ablation.py", "augment_with_noise"),
    ("10_split_variance.py", "apply_test_noise"),
    ("10_split_variance.py", "make_split"),
])
def test_copied_functions_match_the_originals(original, name):
    assert function("12_lightgbm_benchmark.py", name) == function(original, name)


def test_noise_and_seed_settings_match_the_originals():
    ours = constants("12_lightgbm_benchmark.py")
    for script, names in {
        "05_train_flattened_ablation.py": [
            "RANDOM_SEED", "TRAIN_NOISE_LEVEL", "TRAIN_MISSING_RATE",
            "TRAIN_NOISE_SEED"],
        "10_split_variance.py": [
            "SPLIT_SEEDS", "MODEL_SEEDS", "TEST_NOISE_LEVEL",
            "TEST_MISSING_RATE", "TEST_SIGN_FLIP_RATE", "TEST_NOISE_SEED"],
    }.items():
        theirs = constants(script)
        for name in names:
            assert ours[name] == theirs[name], (script, name)


@pytest.mark.parametrize("original", [
    "03_train_baselines.py", "05_train_flattened_ablation.py"])
def test_xgboost_settings_match_the_originals(original):
    call = next(n for n in ast.walk(tree(original)) if isinstance(n, ast.Call)
                and getattr(n.func, "attr", "") == "XGBClassifier")
    theirs = {k.arg: ast.literal_eval(k.value) for k in call.keywords
              if k.arg != "random_state"}
    ours = bench.make_xgboost(42).get_params()
    assert {k: ours[k] for k in theirs} == theirs


def test_lightgbm_gets_the_same_budget_as_xgboost():
    x, g = bench.make_xgboost(1).get_params(), bench.make_lightgbm(1).get_params()
    for name in ("n_estimators", "max_depth", "learning_rate", "random_state"):
        assert x[name] == g[name]


def test_fill_and_scale_matches_stage_02(tmp_path, monkeypatch):
    X, y = raw_windows()
    monkeypatch.chdir(tmp_path)
    s2 = bench.load_stage02()
    s2.split_and_save(X.copy(), y.astype(str), list("abcd"))
    saved = np.load(tmp_path / "data/prepared/flattened_ablation.npz")
    tr, _, te = bench.make_split(X, y, 42)
    ours = bench.fill_and_scale(X, tr)
    assert np.array_equal(saved["X_train"], ours[tr].reshape(len(tr), -1))
    assert np.array_equal(saved["X_test"], ours[te].reshape(len(te), -1))


def test_leak_check_passes_on_clean_and_stops_on_leaky_data():
    X, y = raw_windows()
    tr, va, te = bench.make_split(X, y, 7)
    bench.check_split(X, tr, va, te, bench.fill_and_scale(X, tr))
    everything = bench.fill_and_scale(X, np.arange(len(X)))   # uses test rows
    with pytest.raises(SystemExit, match="LEAK"):
        bench.check_split(X, tr, va, te, everything)
    with pytest.raises(SystemExit, match="LEAK"):
        bench.check_split(X, tr, va, np.append(te, tr[0]),
                          bench.fill_and_scale(X, tr))


def test_copies_are_found():
    train = np.arange(12, dtype=np.float32).reshape(4, 3)
    test = np.array([train[2], train[2] + 0.5], dtype=np.float32)
    assert bench.has_copy_in_train(train, test).tolist() == [True, False]


def stats(a, b, c):
    per = dict(zip((42, 7, 2718), (a, b, c)))
    return {"mean": np.mean([a, b, c]), "split_std": np.std([a, b, c], ddof=1),
            "per_split": per}


@pytest.mark.parametrize("a, b, verdict", [
    ((90, 90.1, 90.2), (80, 80.1, 80.2), "first model better"),
    ((80, 80.1, 80.2), (90, 90.1, 90.2), "second model better"),
    ((80.3, 81.3, 82.3), (80, 81, 82), "no reliable difference"),  # small gap
    ((90, 90, 79), (80, 80, 80), "no reliable difference"),        # 2 of 3
])
def test_decision_rule(a, b, verdict):
    assert bench.decide(stats(*a), stats(*b))["verdict"] == verdict


def test_gain_from_copies():
    runs = bench.pd.DataFrame(
        [("LightGBM", "all", 10, 0.9), ("XGBoost", "all", 10, 0.5),
         ("LightGBM", "no_copy", 5, 0.8), ("XGBoost", "no_copy", 5, 0.6)],
        columns=["model", "test_rows", "n_test", "accuracy"])
    assert bench.gain_from_copies(runs) == {
        "extra_correct": 4, "on_copied_windows": 3, "share_on_copied_pct": 75.0}


def test_every_model_trains_and_is_scored_on_both_subsets():
    X, y = raw_windows()
    tr, _, te = bench.make_split(X, y, 42)
    Xs = bench.fill_and_scale(X, tr).reshape(len(X), -1)
    Xs[te[0]] = Xs[tr[0]]                                    # plant one copy
    copied = bench.has_copy_in_train(Xs[tr], Xs[te])
    data = (Xs[tr], y[tr], Xs[te], y[te], Xs[te], copied)
    for name in bench.MODELS:
        rows = bench.run_model(name, 42, 7, data, {"context": "t"})
        assert [(r["condition"], r["test_rows"], r["n_test"]) for r in rows] == [
            ("clean", "all", len(te)), ("clean", "no_copy", len(te) - 1),
            ("noisy", "all", len(te)), ("noisy", "no_copy", len(te) - 1)]
        again = bench.run_model(name, 42, 7, data, {"context": "t"})
        assert [r["accuracy"] for r in rows] == [r["accuracy"] for r in again]
