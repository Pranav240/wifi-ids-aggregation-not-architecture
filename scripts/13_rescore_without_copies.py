"""
Stage 13 — Re-score every model on test windows that are not copies of
training windows.

WHY
About 36% of test windows are exact copies of a training window (stage 12).
This stage re-checks the README's four claims on test windows without a
copy. Training is unchanged: same models, settings, noise and seeds. Only
the test rows that are scored change.

WHAT IS A COPY
  exact       the scaled 10x18 window equals a training window
  any order   the same 10 packets as a training window, in any order
Kr00k and Rogue_AP have no test window without a copy, so results without
copies cover 12 of the 14 classes.

PARTS
  --part gate      Seed-42 split. Decision Tree, Random Forest and XGBoost,
                   single packet and 10 packets, must reproduce the README's
                   noisy accuracy exactly, or the run stops
  --part primary   The same split, CNN and LSTM (stages 03 / 05). Keras runs
                   do not repeat exactly, so they only need to be close
  --part splits    3 split seeds x 2 model seeds, fill and scaling refitted per
                   split (stage 12). Seven models on 10 packets, plus the
                   stage 09 representations and stage 08 shuffle test
  --part summary   The four claims, judged by rules fixed before the run

Every prediction is saved, so no claim needs retraining to re-check.
Run AFTER 12_lightgbm_benchmark.py --part windows (needs raw_windows.npz)
and 04_train_transformer.py (needs optuna_best_params.json).
"""

import argparse
import importlib.util
import json
import time
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

# ============================== CONFIG ==============================
DATA_DIR = Path("data/prepared")
TRANSFORMER_PARAMS = Path("data/results/transformer/optuna_best_params.json")
OUTPUT_DIR = Path("data/results/rescore_without_copies")
PRED_DIR = OUTPUT_DIR / "predictions"

# README noisy accuracy (%), single run, seed-42 split
PUBLISHED_NOISY = {
    ("DecisionTree", "single_packet"): 56.10, ("DecisionTree", "ten_packet"): 57.40,
    ("XGBoost", "single_packet"): 61.38, ("XGBoost", "ten_packet"): 80.88,
    ("RandomForest", "single_packet"): 67.75, ("RandomForest", "ten_packet"): 85.51,
    ("LSTM", "single_packet"): 62.64, ("LSTM", "ten_packet"): 87.35,
    ("CNN", "single_packet"): 60.57, ("CNN", "ten_packet"): 87.78,
}
KERAS_TOLERANCE_PTS = 3.0          # about 2x the published LSTM seed std

TREES = ["DecisionTree", "RandomForest", "XGBoost", "LightGBM"]
NETS = ["CNN", "LSTM", "Transformer"]
SUBSETS = ["all", "no_exact_copy", "no_copy_any_order"]
HEADLINE = "no_exact_copy"
ORDER_LIMIT_PTS = 1.0              # claim 3: shuffling costs at most this
# ======================================================================

SCRIPTS = Path(__file__).resolve().parent


def stage(filename):
    """Import one of the repo's stage scripts unchanged."""
    spec = importlib.util.spec_from_file_location(
        filename.replace(".py", "").replace("-", "_"), SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s12 = stage("12_lightgbm_benchmark.py")


# ---- models: settings copied from stages 03 / 05 / 10 (tests check) -----

def make_decision_tree(seed):
    return DecisionTreeClassifier(random_state=seed, max_depth=20)


def make_random_forest(seed):
    return RandomForestClassifier(n_estimators=200, max_depth=20,
                                  random_state=seed, n_jobs=-1)


TREE_MODELS = {"DecisionTree": make_decision_tree,
               "RandomForest": make_random_forest,
               "XGBoost": s12.make_xgboost, "LightGBM": s12.make_lightgbm}


# ---- copies and scoring ----------------------------------------------------

def copy_masks(train_windows, test_windows):
    """Which test windows have a copy in training: exact, or same packets
    in any order. Both inputs are (n, window, features)."""
    def order_free(w):
        return w[np.lexsort(w.T[::-1])].tobytes()
    exact = {w.tobytes() for w in train_windows}
    loose = {order_free(w) for w in train_windows}
    return {
        "all": np.ones(len(test_windows), bool),
        "no_exact_copy": np.array([w.tobytes() not in exact
                                   for w in test_windows]),
        "no_copy_any_order": np.array([order_free(w) not in loose
                                       for w in test_windows]),
    }


def scores(y_true, y_pred, masks, per_window=1):
    """Accuracy and macro-F1 on each subset. per_window > 1 for single-packet
    predictions, so every packet of a kept window is scored."""
    out = {}
    for subset, keep in masks.items():
        keep = np.repeat(keep, per_window)
        yt, yp = y_true[keep], y_pred[keep]
        out[f"accuracy_{subset}"] = float((yt == yp).mean())
        out[f"macro_f1_{subset}"] = float(f1_score(
            yt, yp, average="macro", labels=np.unique(yt), zero_division=0))
        out[f"n_{subset}"] = int(keep.sum())
    return out


class Recorder:
    """Saves predictions and appends one scored row per run, so a stopped
    run resumes where it was."""
    def __init__(self, name):
        self.path = OUTPUT_DIR / f"{name}_raw.csv"
        self.rows = (pd.read_csv(self.path).to_dict("records")
                     if self.path.exists() else [])

    def done(self, **key):
        return any(all(r.get(k) == v for k, v in key.items()) for r in self.rows)

    def add(self, key, y_true, pred_clean, pred_noisy, masks, per_window=1,
            elapsed=None):
        PRED_DIR.mkdir(parents=True, exist_ok=True)
        tag = "_".join(str(v) for v in key.values())
        np.savez_compressed(PRED_DIR / f"{tag}.npz", y_true=y_true,
                            clean=pred_clean, noisy=pred_noisy,
                            **{f"mask_{k}": v for k, v in masks.items()})
        for condition, pred in (("clean", pred_clean), ("noisy", pred_noisy)):
            self.rows.append({**key, "condition": condition,
                              **scores(y_true, pred, masks, per_window),
                              "train_time_s": elapsed})
        pd.DataFrame(self.rows).to_csv(self.path, index=False)
        n = self.rows[-1]
        print(f"  {tag:45s} noisy {n['accuracy_all']*100:6.2f}%  without "
              f"copies {n[f'accuracy_{HEADLINE}']*100:6.2f}%"
              + (f"  ({elapsed:.0f}s)" if elapsed else ""), flush=True)


# ---- seed-42 split: the published runs, re-run with predictions kept ------

def published_runs(names, gate):
    """Run stage 03 and 05's own training functions; their evaluate() is
    swapped for one that keeps the predictions instead of writing reports."""
    rec = Recorder("primary")
    w = np.load(DATA_DIR / "windowed_transformer.npz")
    masks = copy_masks(w["X_train"], w["X_test"])
    print("Seed-42 split: test windows without a copy: "
          + ", ".join(f"{k} {v.sum()}" for k, v in masks.items()))
    for context, script, fname, per_window in (
            ("single_packet", "03_train_baselines.py",
             "single_packet_baseline.npz", 10),
            ("ten_packet", "05_train_flattened_ablation.py",
             "flattened_ablation.npz", 1)):
        module = stage(script)
        caught = {}

        def keep(model_name, condition, y_true, y_pred, le, elapsed, log):
            caught[condition] = (np.asarray(y_pred), elapsed)
            return log
        module.evaluate = keep
        d = np.load(DATA_DIR / fname)
        if not np.array_equal(d["y_test"],
                              np.repeat(w["y_test"], per_window)):
            raise SystemExit(f"STOP: {fname} rows do not line up with windows")
        le = pickle_load(DATA_DIR / "label_encoder.pkl")
        args = (d["X_train"], d["y_train"], d["X_test"], d["y_test"],
                d["X_test_noisy"], le, {})
        for name in names:
            if rec.done(model=name, context=context):
                continue
            caught.clear()
            if name in NETS:
                extra = (() if per_window > 1 else
                         (w["X_train"].shape[1], w["X_train"].shape[2]))
                module.train_keras_model(
                    getattr(module, f"build_{name.lower()}"), name,
                    d["X_train"], d["y_train"], d["X_val"], d["y_val"],
                    d["X_test"], d["y_test"], d["X_test_noisy"], le, {}, *extra)
            else:
                fn = {"DecisionTree": "train_decision_tree",
                      "RandomForest": "train_random_forest",
                      "XGBoost": "train_xgboost"}[name]
                getattr(module, fn)(*args)
            rec.add({"model": name, "context": context}, d["y_test"],
                    caught["clean"][0], caught["noisy"][0], masks, per_window,
                    caught["clean"][1])
            got = rec.rows[-1]["accuracy_all"] * 100
            want = PUBLISHED_NOISY[(name, context)]
            ok = (round(got, 2) == want if gate
                  else abs(got - want) <= KERAS_TOLERANCE_PTS)
            print(f"    published {want:.2f}%, now {got:.2f}% -> "
                  f"{'ok' if ok else 'MISMATCH'}")
            if not ok:
                raise SystemExit(f"STOP: {name} {context} does not reproduce")


def pickle_load(path):
    import pickle
    with open(path, "rb") as f:
        return pickle.load(f)


# ---- 3 splits x 2 seeds ------------------------------------------------------

def run_splits():
    import tensorflow as tf
    from tensorflow.keras import callbacks
    s05 = stage("05_train_flattened_ablation.py")
    s08 = stage("08_shuffle_test.py")
    s10 = stage("10_split_variance.py")
    with open(TRANSFORMER_PARAMS) as f:
        params = json.load(f)
    builders = {
        "CNN": lambda W, F, n: s05.build_cnn(W, F, n),
        "LSTM": lambda W, F, n: s05.build_lstm(W, F, n),
        "Transformer": lambda W, F, n: s10.build_transformer(W, F, n, params),
    }

    rec = Recorder("splits")
    d = np.load(DATA_DIR / "raw_windows.npz")
    X, names = d["X"], d["y"]
    _, y = np.unique(names, return_inverse=True)
    n_classes, F = int(y.max()) + 1, X.shape[2]

    for split_seed in s10.SPLIT_SEEDS:
        tr, va, te = s12.make_split(X, y, split_seed)
        Xs = s12.fill_and_scale(X, tr)
        s12.check_split(X, tr, va, te, Xs)
        fstd = Xs[tr].reshape(-1, F).std(axis=0)
        fstd = np.where(fstd == 0, 1.0, fstd)
        noisy = s12.apply_test_noise(Xs[te], fstd,
                                     np.random.RandomState(s12.TEST_NOISE_SEED))
        masks = copy_masks(Xs[tr], Xs[te])
        print(f"\nSPLIT {split_seed}: leak checks passed; without a copy: "
              + ", ".join(f"{k} {v.sum()}" for k, v in masks.items()))

        # stage 08: one fixed shuffle of every set, in stage 08's order
        rng = np.random.RandomState(s08.SHUFFLE_SEED)
        shuffled = {k: s08.shuffle_within_windows(a, rng) for k, a in
                    (("train", Xs[tr]), ("val", Xs[va]), ("test", Xs[te]),
                     ("noisy", noisy))}

        views = {   # name -> (train, val, test, noisy), windows (n, W, F)
            "ordered": (Xs[tr], Xs[va], Xs[te], noisy),
            "shuffled": (shuffled["train"], shuffled["val"],
                         shuffled["test"], shuffled["noisy"]),
        }
        reps = {    # stage 09: RF on other representations, ordered windows
            "single_packet": lambda a: a[:, 0, :],
            "mean_pooled": lambda a: a.mean(axis=1),
        }
        for seed in s10.MODEL_SEEDS:
            jobs = [(m, "ordered", "flattened") for m in TREES + NETS]
            jobs += [("RandomForest", "ordered", r) for r in reps]
            jobs += [("RandomForest", "shuffled", "flattened"),
                     ("Transformer", "shuffled", "flattened")]
            for model, order, rep in jobs:
                key = {"model": model, "order": order, "representation": rep,
                       "split_seed": split_seed, "model_seed": seed}
                if rec.done(**key):
                    continue
                Xtr, Xv, Xte, Xn = views[order]
                start = time.time()
                if model in TREE_MODELS:
                    flat = reps.get(rep, lambda a: a.reshape(len(a), -1))
                    X_aug, y_aug = s12.add_noisy_copy(flat(Xtr), y[tr],
                                                      seed + 1000)
                    est = TREE_MODELS[model](seed)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", category=UserWarning)
                        est.fit(X_aug, y_aug)
                        pc, pn = est.predict(flat(Xte)), est.predict(flat(Xn))
                else:                            # stage 10's protocol
                    tf.random.set_seed(seed)
                    seq = s10.NoiseAugmentedSequence(Xtr, y[tr], fstd,
                                                     s10.BATCH_SIZE, seed + 2000)
                    net = builders[model](Xtr.shape[1], F, n_classes)
                    net.fit(seq, validation_data=(Xv, y[va]), epochs=s10.EPOCHS,
                            callbacks=[callbacks.EarlyStopping(
                                patience=s10.PATIENCE,
                                restore_best_weights=True)], verbose=0)
                    pc = np.argmax(net.predict(Xte, verbose=0), axis=1)
                    pn = np.argmax(net.predict(Xn, verbose=0), axis=1)
                rec.add(key, y[te], np.asarray(pc), np.asarray(pn), masks,
                        elapsed=time.time() - start)


# ---- the four claims ---------------------------------------------------------

def split_stats(rows, subset):
    col = f"accuracy_{subset}"
    return s12.spread(rows.rename(columns={col: "acc"}), "acc")


def shared_windows():
    """Identical windows (blanks included) that carry more than one label:
    no model can separate these classes on these features."""
    d = np.load(DATA_DIR / "raw_windows.npz")
    keys = [w.tobytes() for w in np.nan_to_num(d["X"], nan=-999.5)]
    labels = pd.Series(d["y"]).groupby(keys).value_counts()
    multi = labels.groupby(level=0).filter(lambda s: len(s) > 1)
    return [{str(k): int(v) for k, v in g.droplevel(0).items()}
            for _, g in multi.groupby(level=0)]


def summarise():
    primary = pd.read_csv(OUTPUT_DIR / "primary_raw.csv")
    splits = pd.read_csv(OUTPUT_DIR / "splits_raw.csv")
    noisy_p = primary[primary.condition == "noisy"]
    noisy = splits[splits.condition == "noisy"]
    out = {"subsets": SUBSETS, "headline": HEADLINE, "claims": {}}

    def pct(v):
        return round(float(v) * 100, 2)

    for subset in SUBSETS:
        col = f"accuracy_{subset}"
        claims = {}

        # 1. ten-packet context helps every model (seed-42 split)
        p = noisy_p.pivot_table(index="model", columns="context", values=col)
        gains = (p["ten_packet"] - p["single_packet"]) * 100
        claims["context_helps_every_model"] = {
            "holds": bool((gains > 0).all()),
            "single_packet": {m: pct(v) for m, v in p["single_packet"].items()},
            "ten_packet": {m: pct(v) for m, v in p["ten_packet"].items()},
            "gain_pts": gains.round(2).to_dict()}

        # 2. RF: single -> mean-pooled -> flattened rises on every split
        rf = noisy[(noisy.model == "RandomForest") & (noisy.order == "ordered")]
        steps = {r: split_stats(rf[rf.representation == r], subset)
                 for r in ("single_packet", "mean_pooled", "flattened")}
        rises = all(steps["single_packet"]["per_split"][s]
                    < steps["mean_pooled"]["per_split"][s]
                    < steps["flattened"]["per_split"][s]
                    for s in steps["flattened"]["per_split"])
        claims["averaging_then_packets"] = {
            "holds": bool(rises),
            **{r: round(v["mean"], 2) for r, v in steps.items()},
            "per_split": {r: {k: round(x, 2) for k, x in v["per_split"].items()}
                          for r, v in steps.items()}}

        # 3. shuffling packet order costs at most ORDER_LIMIT_PTS
        order = {}
        for m in ("RandomForest", "Transformer"):
            rows = noisy[(noisy.model == m) & (noisy.representation == "flattened")]
            o = rows[rows.order == "ordered"][col].mean() * 100
            s = rows[rows.order == "shuffled"][col].mean() * 100
            order[m] = {"ordered": round(o, 2), "shuffled": round(s, 2),
                        "cost_pts": round(o - s, 2)}
        claims["order_does_not_matter"] = {
            "holds": all(v["cost_pts"] <= ORDER_LIMIT_PTS for v in order.values()),
            **order}

        # 4. no model reliably better than another
        main = noisy[(noisy.order == "ordered")
                     & (noisy.representation == "flattened")]
        stats = {m: split_stats(g, subset) for m, g in main.groupby("model")}
        pairs = {f"{a} vs {b}": s12.decide(stats[a], stats[b])
                 for a, b in combinations(sorted(stats), 2)}
        better = {k: v for k, v in pairs.items()
                  if v["verdict"] != "no reliable difference"}
        macro = main.groupby("model")[f"macro_f1_{subset}"].mean()
        claims["no_model_reliably_better"] = {
            "holds": not better,
            "models": {m: {"mean": round(v["mean"], 2),
                           "seed_std": round(v["seed_std"], 2),
                           "split_std": round(v["split_std"], 2),
                           "macro_f1": round(float(macro[m]), 3)}
                       for m, v in sorted(stats.items(),
                                          key=lambda kv: -kv[1]["mean"])},
            "pairs_called_better": {k: {**v, "gap_pts": round(v["gap_pts"], 2)}
                                    for k, v in better.items()},
            "n_pairs": len(pairs)}
        out["claims"][subset] = claims

    clean = splits[(splits.condition == "clean") & (splits.order == "ordered")
                   & (splits.representation == "flattened")]
    out["clean_accuracy"] = {s: {m: round(float(g[f"accuracy_{s}"].mean()) * 100, 2)
                                 for m, g in clean.groupby("model")}
                             for s in SUBSETS}
    out["windows_shared_across_classes"] = shared_windows()
    out["test_windows_per_split"] = {
        s: noisy.groupby("split_seed")[f"n_{s}"].first().astype(int).to_dict()
        for s in SUBSETS}

    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(out, f, indent=2)
    for subset in SUBSETS:
        print(f"\n=== noisy, test windows: {subset} ===")
        for name, c in out["claims"][subset].items():
            print(f"  {name:28s} {'HOLDS' if c['holds'] else 'FAILS'}")
        for m, v in out["claims"][subset]["no_model_reliably_better"]["models"].items():
            print(f"    {m:13s} {v['mean']:6.2f}%  seed std {v['seed_std']:.2f}"
                  f"  split std {v['split_std']:.2f}  macro-F1 {v['macro_f1']:.3f}")
    print(f"\nSaved to {OUTPUT_DIR}/summary.json")


def main():
    parts = {"gate": lambda: published_runs(
                 ["DecisionTree", "RandomForest", "XGBoost"], gate=True),
             "primary": lambda: published_runs(["CNN", "LSTM"], gate=False),
             "splits": run_splits, "summary": summarise}
    parser = argparse.ArgumentParser(description="Re-score without copies")
    parser.add_argument("--part", choices=[*parts, "all"], default="all")
    part = parser.parse_args().part
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, run in parts.items():
        if part in (name, "all"):
            run()


if __name__ == "__main__":
    main()
