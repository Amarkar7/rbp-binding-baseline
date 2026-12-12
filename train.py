"""
Train and evaluate RNA-binding residue predictors with protein-level
cross-validation (no protein, or homologue cluster, appears in both train and test).

Models
------
  lr_seq   logistic regression, sequence-window features only
  rf_seq   random forest, sequence-window features only
  rf_all   random forest, sequence + structure window features
  mlp_all  PyTorch MLP, sequence + structure window features

Comparing *_seq with *_all shows how much the structural features add.

Evaluation
----------
Outer loop: StratifiedGroupKFold over proteins (groups). Inside each training
fold, 15% of the groups are held out as a validation set, used to pick the
decision threshold (max MCC) and for MLP early stopping. Test proteins are never
used for any choice. Binding residues are a minority class, so the report uses
MCC, AUROC and AUPRC rather than plain accuracy.

Groups: pass --clusters (MMseqs2/CD-HIT cluster TSV: representative<TAB>member)
to keep homologues together. Without it, chains with identical sequences are
grouped, which removes exact duplicates but not homologues.

Example
-------
python src/train.py --residues data/residues.csv --clusters data/clusters.tsv \
    --out results --window 7
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, matthews_corrcoef,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torch import nn

log = logging.getLogger("train")

AA1 = "ARNDCQEGHILKMFPSTWYV"
SEQ_FEATURES = [f"aa_{a}" for a in AA1 + "X"] + ["hydrophobicity", "charge"]
STRUCT_FEATURES = ["rsa", "contact_number"]
GLOBAL_FEATURES = ["rel_position"]          # not windowed


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def window_features(df: pd.DataFrame, cols: list[str], w: int) -> tuple[np.ndarray, list[str]]:
    """Concatenate features of residues i-w..i+w (sequence order within each chain).
    Positions beyond the chain ends are zero-filled and flagged with pad_<offset>."""
    blocks, names = [], []
    base = df[cols].to_numpy(dtype=np.float32)
    sample = df["sample_id"].to_numpy()
    n = len(df)
    for off in range(-w, w + 1):
        idx = np.arange(n) + off
        valid = (idx >= 0) & (idx < n)
        idx_c = np.clip(idx, 0, n - 1)
        valid &= sample[idx_c] == sample          # stay inside the same chain
        shifted = np.where(valid[:, None], base[idx_c], 0.0)
        blocks.append(shifted)
        names += [f"{c}[{off:+d}]" for c in cols]
        if off != 0:
            blocks.append((~valid).astype(np.float32)[:, None])
            names.append(f"pad[{off:+d}]")
    return np.hstack(blocks), names


def build_groups(df: pd.DataFrame, clusters: Path | None) -> np.ndarray:
    if clusters is not None:
        tab = pd.read_csv(clusters, sep="\t", header=None, names=["rep", "member"],
                          dtype=str, usecols=[0, 1]).dropna()
        mapping = dict(zip(tab["member"], tab["rep"]))
        missing = set(df["sample_id"]) - set(mapping)
        if missing:
            log.warning("%d chains missing from cluster file; each gets its own group", len(missing))
        return df["sample_id"].map(lambda s: mapping.get(s, s)).to_numpy()
    seqs = (df.sort_values(["sample_id", "order"]).groupby("sample_id")["aa"]
              .apply("".join))
    log.warning("no --clusters given: grouping identical sequences only. "
                "Homologous chains may still leak between folds.")
    return df["sample_id"].map(seqs).to_numpy()


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
class MLP(nn.Module):
    def __init__(self, n_in: int, hidden=(256, 64), dropout=0.3):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_mlp(X_tr, y_tr, X_va, y_va, seed, epochs=60, patience=6, batch=512, lr=1e-3):
    torch.manual_seed(seed)
    model = MLP(X_tr.shape[1])
    pos_weight = torch.tensor((1 - y_tr.mean()) / max(y_tr.mean(), 1e-6), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    Xt, yt = torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))
    Xv = torch.from_numpy(X_va)
    gen = torch.Generator().manual_seed(seed)

    best, best_state, wait = -1.0, None, 0
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(Xt), generator=gen).split(batch):
            opt.zero_grad()
            loss_fn(model(Xt[idx]), yt[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            score = average_precision_score(y_va, torch.sigmoid(model(Xv)).numpy())
        if score > best:
            best, wait = score, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()

    def predict(X):
        with torch.no_grad():
            return torch.sigmoid(model(torch.from_numpy(X))).numpy()
    return predict, epoch + 1


def make_model(name: str, seed: int):
    if name.startswith("lr"):
        return LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5)
    if name.startswith("rf"):
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt",
                                      class_weight="balanced_subsample", n_jobs=-1,
                                      random_state=seed)
    raise ValueError(name)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def best_threshold(y, p) -> float:
    grid = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 99)))
    scores = [matthews_corrcoef(y, p >= t) for t in grid]
    return float(grid[int(np.argmax(scores))])


def metrics(y, p, thr) -> dict:
    yhat = p >= thr
    return {
        "MCC": matthews_corrcoef(y, yhat),
        "AUROC": roc_auc_score(y, p),
        "AUPRC": average_precision_score(y, p),
        "F1": f1_score(y, yhat, zero_division=0),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "threshold": thr,
    }


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--residues", required=True, type=Path, help="CSV from features.py")
    p.add_argument("--out", required=True, type=Path, help="output folder")
    p.add_argument("--clusters", type=Path, help="cluster TSV (representative<TAB>member)")
    p.add_argument("--window", type=int, default=7, help="half-window size (default 7 -> 15 residues)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--models", default="lr_seq,rf_seq,rf_all,mlp_all")
    p.add_argument("--where", action="append", default=[], metavar="COL=VALUE",
                   help="keep only rows where COL equals VALUE; repeatable. "
                        "E.g. --where is_ribosomal=0 to exclude ribosomal proteins.")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.residues, keep_default_na=False)
    for clause in args.where:
        col, _, value = clause.partition("=")
        if col not in df.columns:
            log.error("--where %s: no column %r in %s (have: %s)",
                      clause, col, args.residues, ", ".join(df.columns))
            return 1
        before = df["sample_id"].nunique()
        df = df[df[col].astype(str) == value]
        if df.empty:
            log.error("--where %s left no rows", clause)
            return 1
        log.info("--where %s: %d -> %d chains", clause, before, df["sample_id"].nunique())
    df = df.sort_values(["sample_id", "order"]).reset_index(drop=True)
    y = df["label"].to_numpy().astype(int)
    groups = build_groups(df, args.clusters)
    log.info("%d residues, %d chains, %d groups, %.1f%% binding",
             len(df), df["sample_id"].nunique(), len(set(groups)), 100 * y.mean())

    n_groups = len(set(groups))
    if n_groups < args.folds + 2:
        log.error("only %d groups for %d folds; each fold also needs a validation split. "
                  "Use fewer folds, or more chains.", n_groups, args.folds)
        return 1
    if y.sum() < 10 * args.folds:
        log.error("only %d binding residues; too few to evaluate over %d folds.", y.sum(), args.folds)
        return 1

    X_seq, n_seq = window_features(df, SEQ_FEATURES, args.window)
    X_str, n_str = window_features(df, STRUCT_FEATURES, args.window)
    X_glob = df[GLOBAL_FEATURES].to_numpy(dtype=np.float32)
    feature_sets = {
        "seq": (X_seq, n_seq),
        "all": (np.hstack([X_seq, X_str, X_glob]), n_seq + n_str + GLOBAL_FEATURES),
    }
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    outer = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    rows, oof = [], {m: np.full(len(df), np.nan) for m in models}
    importances = []

    for fold, (tr_idx, te_idx) in enumerate(outer.split(np.zeros(len(y)), y, groups)):
        inner = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=args.seed + fold)
        fit_rel, va_rel = next(inner.split(tr_idx, y[tr_idx], groups[tr_idx]))
        fit_idx, va_idx = tr_idx[fit_rel], tr_idx[va_rel]
        assert not set(groups[te_idx]) & set(groups[tr_idx]), "group leakage"

        for name in models:
            t0 = time.time()
            X, feat_names = feature_sets[name.split("_")[1]]
            scaler = StandardScaler().fit(X[fit_idx])
            Xf, Xv, Xt = (scaler.transform(X[i]).astype(np.float32) for i in (fit_idx, va_idx, te_idx))

            extra = ""
            if name.startswith("mlp"):
                predict, n_ep = fit_mlp(Xf, y[fit_idx], Xv, y[va_idx], seed=args.seed + fold)
                extra = f", {n_ep} epochs"
            else:
                model = make_model(name, args.seed + fold).fit(Xf, y[fit_idx])
                predict = lambda Z, m=model: m.predict_proba(Z)[:, 1]
                if name == "rf_all":
                    importances.append(pd.Series(model.feature_importances_, index=feat_names))

            thr = best_threshold(y[va_idx], predict(Xv))
            p_te = predict(Xt)
            oof[name][te_idx] = p_te
            m = metrics(y[te_idx], p_te, thr)
            rows.append({"model": name, "fold": fold, "n_test_chains": df["sample_id"].iloc[te_idx].nunique(), **m})
            log.info("fold %d %-8s MCC=%.3f AUROC=%.3f AUPRC=%.3f (%.0fs%s)",
                     fold, name, m["MCC"], m["AUROC"], m["AUPRC"], time.time() - t0, extra)

    # ---------------- reports ---------------- #
    res = pd.DataFrame(rows)
    res.to_csv(args.out / "metrics_per_fold.csv", index=False)
    cols = ["MCC", "AUROC", "AUPRC", "F1", "precision", "recall"]
    summ = res.groupby("model", sort=False)[cols].agg(["mean", "std"])
    lines = ["| Model | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for model_name, r in summ.iterrows():
        cells = [f"{r[(c, 'mean')]:.3f} ± {r[(c, 'std')]:.3f}" for c in cols]
        lines.append(f"| {model_name} | " + " | ".join(cells) + " |")
    prevalence = y.mean()
    header = (f"{args.folds}-fold protein-level CV, window ±{args.window}, "
              f"{df['sample_id'].nunique()} chains, {len(df)} residues, "
              f"{100 * prevalence:.1f}% binding (AUPRC of a random predictor ≈ {prevalence:.3f}).\n\n")
    (args.out / "summary.md").write_text(header + "\n".join(lines) + "\n")
    print("\n" + header + "\n".join(lines))

    pred = df[["sample_id", "resnum", "icode", "aa", "label"]].copy()
    for name in models:
        pred[f"p_{name}"] = oof[name]
    pred.to_csv(args.out / "oof_predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    for name in models:
        prec, rec, _ = precision_recall_curve(y, oof[name])
        ax.plot(rec, prec, label=f"{name} (AP={average_precision_score(y, oof[name]):.3f})")
    ax.axhline(prevalence, ls="--", c="grey", lw=1, label="random")
    ax.set(xlabel="Recall", ylabel="Precision", title="Out-of-fold precision-recall")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out / "pr_curves.png", dpi=150)

    if importances:
        imp = pd.concat(importances, axis=1).mean(axis=1).sort_values(ascending=False)
        imp.rename("importance").to_csv(args.out / "rf_feature_importance.csv")
        top = imp.head(20)[::-1]
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.barh(top.index, top.values)
        ax.set(xlabel="Mean decrease in impurity", title="rf_all: top 20 features")
        fig.tight_layout()
        fig.savefig(args.out / "rf_feature_importance.png", dpi=150)

    (args.out / "run_config.json").write_text(json.dumps(
        {k: str(v) for k, v in vars(args).items()}, indent=2))
    log.info("results written to %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
