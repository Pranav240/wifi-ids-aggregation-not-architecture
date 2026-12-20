"""
Stage 12 — LightGBM next to XGBoost, on identical terms.

Question: does LightGBM beat the XGBoost baseline of stages 03 and 05?

SAME FOR BOTH MODELS: data, features, split, train-time noise (and its
seed), noisy test set, metrics. Neither model is tuned:

  XGBoost            settings copied from stages 03 / 05 (set by hand there)
  LightGBM           the same trees, depth and learning rate. num_leaves=255
                     so that depth 8 is the limit, as it is in XGBoost.
                     THIS IS THE HEADLINE COMPARISON, fixed before any run.
  LightGBM_Default   library defaults (100 trees, 31 leaves), always shown

PARTS
  --part windows   Rebuild the raw windows with stage 02's own code, keeping
                   blanks as NaN (needs the raw captures, ~10 min)
  --part primary   Seed-42 split, single-packet and 10-packet. XGBoost must
                   first reproduce its published noisy accuracy, or it stops
  --part splits    10-packet, 3 split seeds x 2 model seeds. The fill and the
                   scaler are refitted on each split's own training windows
                   (stage 10 does not do this)
  --part summary   Tables and verdict from the saved runs

LEAK CHECKS
  - Train, validation and test windows never overlap by index.
  - Overwriting every non-training window with junk must not change the
    training data (so the fill and scaling use training windows only).
  - The rebuilt seed-42 split must equal the arrays stages 03 / 05 use.
  - No early stopping: the validation set is never used.
  - COPIES: many test windows are exact copies of a training window. Every
    result is therefore also reported on test rows with NO copy in training.
  NOT FIXED: stage 01 chose the 18 features before the split, from labelled
  rows that can be in the test set, ranked by XGBoost importance.

Run AFTER 02_prepare_data.py and 02b_add_test_noise.py. The raw path comes
from the WIFI_IDS_RAW_DIR environment variable, as in config.py.
"""

import argparse
import importlib.util
import json
import os
import pickle
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_recall_fscore_support
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ============================== CONFIG ==============================
DATA_DIR = Path("data/prepared")
OUTPUT_DIR = Path("data/results/lightgbm_benchmark")
RAW_WINDOWS = DATA_DIR / "raw_windows.npz"

RANDOM_SEED = 42
SPLIT_SEEDS = [42, 7, 2718]      # as stage 10
MODEL_SEEDS = [42, 123]           # as stage 10
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15

# must match 03 / 05
TRAIN_NOISE_LEVEL = 0.10
TRAIN_MISSING_RATE = 0.08
TRAIN_NOISE_SEED = 7

# must match 02b_add_test_noise.py
TEST_NOISE_LEVEL = 0.25
TEST_MISSING_RATE = 0.15
TEST_SIGN_FLIP_RATE = 0.03
TEST_NOISE_SEED = 123

# XGBoost noisy accuracy (%) in README.md; --part primary must reproduce it
PUBLISHED_XGBOOST_NOISY = {"single_packet": 61.38, "ten_packet": 80.88}
# ======================================================================


# ---- the three models -------------------------------------------------

def make_xgboost(seed):
    return xgb.XGBClassifier(
        n_estimators=300, max_depth=8, learning_rate=0.1,
        random_state=seed, eval_metric="mlogloss", tree_method="hist"
    )


# deterministic / force_col_wise only make reruns repeatable
LGB_REPEATABLE = {"deterministic": True, "force_col_wise": True,
                  "verbosity": -1}


def make_lightgbm(seed):
    return lgb.LGBMClassifier(
        n_estimators=300, max_depth=8, learning_rate=0.1, num_leaves=255,
        random_state=seed, **LGB_REPEATABLE
    )


def make_lightgbm_default(seed):
    return lgb.LGBMClassifier(random_state=seed, **LGB_REPEATABLE)


MODELS = {"XGBoost": make_xgboost, "LightGBM": make_lightgbm,
          "LightGBM_Default": make_lightgbm_default}


# ---- copied unchanged from stages 05 and 10 (checked by the tests) -----

def augment_with_noise(X, feature_std, rng):
    """Train-time noise augmentation — Gaussian + missing values only,
    deliberately simpler/milder than the test-time noise process (which
    also includes a sign-flip corruption). Returns a NEW array; caller
    decides whether to concatenate with clean data or replace it."""
    X_noisy = X.copy()
    gaussian = rng.normal(0, TRAIN_NOISE_LEVEL, size=X.shape) * feature_std
    X_noisy = X_noisy + gaussian
    missing_mask = rng.random(X.shape) < TRAIN_MISSING_RATE
    X_noisy = np.where(missing_mask, 0.0, X_noisy)
    return X_noisy.astype(np.float32)


def apply_test_noise(X, feature_std, rng):
    X_noisy = X.copy()
    gaussian = rng.normal(0, TEST_NOISE_LEVEL, size=X.shape) * feature_std
    X_noisy = X_noisy + gaussian
    missing_mask = rng.random(X.shape) < TEST_MISSING_RATE
    X_noisy = np.where(missing_mask, 0.0, X_noisy)
    flip_mask = rng.random(X.shape) < TEST_SIGN_FLIP_RATE
    X_noisy = np.where(flip_mask, -X_noisy, X_noisy)
    return X_noisy.astype(np.float32)


def make_split(X, y, split_seed):
    idx = np.arange(len(y))
    idx_train, idx_temp = train_test_split(
        idx, test_size=(1 - TRAIN_FRAC), random_state=split_seed, stratify=y)
    rel_val = VAL_FRAC / (VAL_FRAC + TEST_FRAC)
    idx_val, idx_test = train_test_split(
        idx_temp, test_size=(1 - rel_val), random_state=split_seed,
        stratify=y[idx_temp])
    return idx_train, idx_val, idx_test


# ---- data --------------------------------------------------------------

def load_stage02():
    spec = importlib.util.spec_from_file_location(
        "stage02", Path(__file__).resolve().parent / "02_prepare_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_raw_windows():
    """Stage 02 up to (not including) the split: blanks are still NaN."""
    s2 = load_stage02()
    s2.RAW_DIR = Path(os.environ.get("WIFI_IDS_RAW_DIR", s2.RAW_DIR))
    features = s2.load_selected_features()
    X, y = s2.process_all_folders(features)
    X, y = s2.stratified_cap_sample(X, y, s2.CAP_MULTIPLIER,
                                    s2.MIN_SAMPLES_PER_CLASS, RANDOM_SEED)
    np.savez_compressed(RAW_WINDOWS, X=X, y=y.astype(str))
    print(f"\nSaved {RAW_WINDOWS}: {X.shape}, {np.isnan(X).mean():.1%} blank")


def fill_and_scale(X, idx_train):
    """Stage 02's fill and scaling, using training windows only."""
    n_feat = X.shape[-1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        fill = np.nanmedian(X[idx_train].reshape(-1, n_feat), axis=0)
    fill = np.nan_to_num(fill, nan=0.0).astype(np.float32)
    filled = np.where(np.isnan(X), fill, X).astype(np.float32)
    scaler = StandardScaler().fit(filled[idx_train].reshape(-1, n_feat))
    return scaler.transform(
        filled.reshape(-1, n_feat)).reshape(X.shape).astype(np.float32)


def check_split(X, idx_train, idx_val, idx_test, prepared):
    """Stop if anything outside the training windows affects training data."""
    if (set(idx_train) & set(idx_test) or set(idx_train) & set(idx_val)
            or set(idx_val) & set(idx_test)):
        raise SystemExit("LEAK: train / validation / test windows overlap")
    junk = X.copy()
    junk[np.concatenate([idx_val, idx_test])] = 1e6
    if not np.array_equal(fill_and_scale(junk, idx_train)[idx_train],
                          prepared[idx_train]):
        raise SystemExit("LEAK: non-training windows change the training data")


def has_copy_in_train(X_train, X_test):
    """True for each test row that is byte-for-byte equal to a train row."""
    seen = {row.tobytes() for row in X_train}
    return np.array([row.tobytes() in seen for row in X_test])


# ---- training and scoring ------------------------------------------------

def add_noisy_copy(X_train, y_train, noise_seed):
    """Clean training data plus one noisy copy, as stages 03 / 05 / 10."""
    rng = np.random.RandomState(noise_seed)
    feature_std = X_train.std(axis=0)
    feature_std = np.where(feature_std == 0, 1.0, feature_std)
    noisy = augment_with_noise(X_train, feature_std, rng)
    return (np.concatenate([X_train, noisy], axis=0),
            np.concatenate([y_train, y_train], axis=0))


def score(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0)
    return {
        "n_test": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision),
        "recall_weighted": float(recall),
        "f1_weighted": float(f1),
        # only classes present in y_true (some have no uncopied test rows)
        "f1_macro": float(f1_score(y_true, y_pred, average="macro",
                                   labels=np.unique(y_true), zero_division=0)),
    }


def save_report(name, y_true, y_pred, classes):
    labels = np.arange(len(classes))
    with open(OUTPUT_DIR / f"{name}_report.txt", "w") as f:
        f.write(f"{name}\n\n" + classification_report(
            y_true, y_pred, labels=labels, target_names=classes,
            zero_division=0))
    np.savetxt(OUTPUT_DIR / f"{name}_confusion_matrix.csv",
               confusion_matrix(y_true, y_pred, labels=labels),
               delimiter=",", fmt="%d")


def run_model(name, seed, noise_seed, data, tags, classes=None):
    X_train, y_train, X_test, y_test, X_test_noisy, copied = data
    X_aug, y_aug = add_noisy_copy(X_train, y_train, noise_seed)
    start = time.time()
    model = MODELS[name](seed)
    model.fit(X_aug, y_aug)
    elapsed = time.time() - start

    rows = []
    for condition, X_eval in (("clean", X_test), ("noisy", X_test_noisy)):
        with warnings.catch_warnings():
            # LightGBM's "X does not have valid feature names" notice
            warnings.simplefilter("ignore", category=UserWarning)
            pred = np.asarray(model.predict(X_eval))
        for subset, keep in (("all", np.ones(len(y_test), bool)),
                             ("no_copy", ~copied)):
            rows.append({**tags, "model": name, "model_seed": seed,
                         "condition": condition, "test_rows": subset,
                         **score(y_test[keep], pred[keep]),
                         "train_time_s": elapsed})
        if classes is not None:
            save_report(f"{name}_{tags['context']}_{condition}",
                        y_test, pred, classes)
    noisy = rows[2]["accuracy"], rows[3]["accuracy"]
    print(f"  {name:17s} seed {seed:4d}  noisy {noisy[0]*100:.2f}%  "
          f"noisy, no copies {noisy[1]*100:.2f}%  ({elapsed:.0f}s)", flush=True)
    return rows


# ---- parts ---------------------------------------------------------------

def run_primary():
    with open(DATA_DIR / "label_encoder.pkl", "rb") as f:
        classes = [str(c) for c in pickle.load(f).classes_]
    files = {"single_packet": "single_packet_baseline.npz",
             "ten_packet": "flattened_ablation.npz"}
    loaded = {}
    for context, fname in files.items():
        d = np.load(DATA_DIR / fname)
        loaded[context] = (d["X_train"], d["y_train"], d["X_test"], d["y_test"],
                           d["X_test_noisy"],
                           has_copy_in_train(d["X_train"], d["X_test"]))
    rows = []
    for name in MODELS:                       # XGBoost first: it is the gate
        for context, data in loaded.items():
            print(f"{context}: {data[5].sum()} of {len(data[5])} test rows "
                  f"have a copy in training")
            rows += run_model(name, RANDOM_SEED, TRAIN_NOISE_SEED, data,
                              {"context": context}, classes)
            got = round(rows[-2]["accuracy"] * 100, 2)
            want = PUBLISHED_XGBOOST_NOISY[context]
            if name == "XGBoost" and got != want:
                raise SystemExit(f"STOP: XGBoost {context} noisy accuracy is "
                                 f"{got}%, README says {want}%")
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "primary_raw.csv", index=False)


def run_splits():
    d = np.load(RAW_WINDOWS)
    X, names = d["X"], d["y"]
    _, y = np.unique(names, return_inverse=True)
    rows = []
    for split_seed in SPLIT_SEEDS:
        idx_tr, idx_v, idx_te = make_split(X, y, split_seed)
        Xs = fill_and_scale(X, idx_tr)
        check_split(X, idx_tr, idx_v, idx_te, Xs)

        n_feat = X.shape[2]
        fstd = Xs[idx_tr].reshape(-1, n_feat).std(axis=0)
        fstd = np.where(fstd == 0, 1.0, fstd)
        noisy = apply_test_noise(Xs[idx_te], fstd,
                                 np.random.RandomState(TEST_NOISE_SEED))

        def flat(a):
            return a.reshape(len(a), -1)

        X_train, X_test = flat(Xs[idx_tr]), flat(Xs[idx_te])
        if split_seed == RANDOM_SEED:
            ref = np.load(DATA_DIR / "flattened_ablation.npz")
            for key, ours in (("X_train", X_train), ("y_train", y[idx_tr]),
                              ("X_test", X_test), ("y_test", y[idx_te])):
                if not np.array_equal(ref[key], ours):
                    raise SystemExit(f"STOP: rebuilt {key} differs from stage 02")
            print("Rebuilt seed-42 split is identical to stage 02's output")
        copied = has_copy_in_train(X_train, X_test)
        print(f"\nSPLIT SEED {split_seed}: {copied.sum()} of {len(copied)} test "
              f"windows have a copy in training; leak checks passed")
        data = (X_train, y[idx_tr], X_test, y[idx_te], flat(noisy), copied)
        for seed in MODEL_SEEDS:
            for name in MODELS:
                rows += run_model(name, seed, seed + 1000, data,
                                  {"context": "ten_packet",
                                   "split_seed": split_seed})
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "splits_raw.csv", index=False)


def spread(runs, metric="accuracy"):
    """Mean, model-seed std and split std in points, as stage 10 defines them."""
    by_split = runs.groupby("split_seed")[metric]
    means = by_split.mean() * 100
    return {"mean": float(means.mean()),
            "seed_std": float(by_split.std().mean() * 100),
            "split_std": float(means.std()),
            "per_split": {int(k): float(v) for k, v in means.items()}}


def decide(a, b):
    """Rule fixed before any run: a difference counts only if one model leads
    on every split AND the gap exceeds 2x the combined split std."""
    gap = a["mean"] - b["mean"]
    combined = float(np.hypot(a["split_std"], b["split_std"]))
    ahead = sum(a["per_split"][s] > b["per_split"][s] for s in a["per_split"])
    n = len(a["per_split"])
    real = ahead in (0, n) and abs(gap) > 2 * combined
    verdict = "no reliable difference" if not real else (
        "first model better" if gap > 0 else "second model better")
    return {"gap_pts": gap, "combined_split_std": combined,
            "splits_ahead": f"{ahead} of {n}", "verdict": verdict}


def gain_from_copies(noisy_runs):
    """How many of LightGBM's extra correct answers over XGBoost, summed over
    all split runs, are on test windows that have a copy in training."""
    hits = (noisy_runs["accuracy"] * noisy_runs["n_test"]).round()
    total = hits.groupby([noisy_runs["test_rows"], noisy_runs["model"]]).sum()
    extra = {s: int(total[s, "LightGBM"] - total[s, "XGBoost"])
             for s in ("all", "no_copy")}
    on_copies = extra["all"] - extra["no_copy"]
    return {"extra_correct": extra["all"], "on_copied_windows": on_copies,
            "share_on_copied_pct": 100 * on_copies / extra["all"]
            if extra["all"] else None}


def summarise():
    primary = pd.read_csv(OUTPUT_DIR / "primary_raw.csv")
    splits = pd.read_csv(OUTPUT_DIR / "splits_raw.csv")
    print("\nPRIMARY SPLIT (seed 42, single run), %")
    table = primary.pivot_table(index="model", sort=False,
                                columns=["context", "condition", "test_rows"],
                                values="accuracy") * 100
    print(table.round(2).T.to_string())

    out = {"spread": {}, "comparison": {}}
    for condition in ("clean", "noisy"):
        for subset in ("all", "no_copy"):
            key = f"{condition}_{subset}"
            part = splits[(splits["condition"] == condition)
                          & (splits["test_rows"] == subset)]
            stats = {m: spread(g) for m, g in part.groupby("model")}
            for m, g in part.groupby("model"):
                stats[m]["f1_macro"] = spread(g, "f1_macro")["mean"] / 100
            out["spread"][key] = stats
            out["comparison"][key] = {
                f"{m} vs XGBoost": decide(stats[m], stats["XGBoost"])
                for m in ("LightGBM", "LightGBM_Default")}
            print(f"\n{condition.upper()}, test rows: {subset} "
                  f"(3 splits x 2 seeds)")
            for m in MODELS:
                s = stats[m]
                print(f"  {m:17s} {s['mean']:.2f}%  seed std {s['seed_std']:.2f}"
                      f"  split std {s['split_std']:.2f}"
                      f"  macro-F1 {s['f1_macro']:.3f}")
            for pair, r in out["comparison"][key].items():
                print(f"  {pair}: {r['gap_pts']:+.2f} pts, ahead on "
                      f"{r['splits_ahead']} splits, combined split std "
                      f"{r['combined_split_std']:.2f} -> {r['verdict']}")
    out["gain_from_copies"] = gain_from_copies(
        splits[splits["condition"] == "noisy"])
    print(f"\nLightGBM vs XGBoost, noisy, all split runs: "
          f"{out['gain_from_copies']}")
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {OUTPUT_DIR}/")


def main():
    parts = {"windows": build_raw_windows, "primary": run_primary,
             "splits": run_splits, "summary": summarise}
    parser = argparse.ArgumentParser(description="LightGBM vs XGBoost")
    parser.add_argument("--part", choices=[*parts, "all"], default="all")
    part = parser.parse_args().part
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, run in parts.items():
        if part == "all" and name == "windows" and RAW_WINDOWS.exists():
            continue
        if part in (name, "all"):
            run()


if __name__ == "__main__":
    main()
