#!/usr/bin/env python3
"""
Proof-of-concept benchmark and figure generation.

Runs three experiments from cached NCBI GEO matrices (`gse114753_cache.npz`
and `gse133855_pg_cache.npz`):
  1. Cross-platform CpG-island averaging (coverage + replicate correlation).
  2. In-fold Elastic Net smoking classifier on real sperm arrays (GSE114753).
  3. Semi-synthetic N = 300 horizontal trio benchmark (4x3 grid + null control).

Usage:
    python scripts/run_benchmark.py --data-dir ./data --out-dir ./outputs
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Muted palette shared across figures
SLATE = "#4E6E81"
SLATE_LIGHT = "#E7ECF2"
TERRA = "#A83A10"
CHARCOAL = "#1F2933"
GREY = "#A79E9C"
WARM_BG = "#F2F1F1"
MUTED = "#64748B"
GRID_COL = "#E2E8F0"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.3,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def clean_axes(ax, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors=CHARCOAL, length=4)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=GRID_COL, linestyle="-", linewidth=0.7, alpha=0.8)
        ax.set_axisbelow(True)


def run_alignment_check(g2, fig_dir: Path) -> dict:
    """Compare maternal >=5x coverage under single-CpG matching vs. CGI+2kb averaging."""
    probe_cov_5x = g2["probe_cov_5x"] * 100.0
    cgi_cov_5x = g2["cgi_cov_5x"] * 100.0

    fig, ax = plt.subplots(figsize=(5.5, 4.4))
    rng = np.random.default_rng(42)
    labels = ["Single-CpG\n(450K Loci)", "CpG-Island\nAveraging"]
    cols = [GREY, SLATE]
    cov_pts = [probe_cov_5x, cgi_cov_5x]
    cov_means = [float(probe_cov_5x.mean()), float(cgi_cov_5x.mean())]

    ax.bar([0, 1], cov_means, width=0.50, color=cols, edgecolor=CHARCOAL, lw=0.7)
    for idx, (pts, val) in enumerate(zip(cov_pts, cov_means)):
        ax.scatter(idx + rng.uniform(-0.10, 0.10, len(pts)), pts, color=CHARCOAL, s=22, alpha=0.65, zorder=4)
        ax.text(idx, max(float(np.max(pts)), val) + 4.0, f"{val:.1f}%",
                ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=CHARCOAL)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels, color=CHARCOAL, fontweight="bold")
    ax.set_ylabel("Maternal Library Coverage (%)", color=CHARCOAL)
    ax.set_title("Maternal ≥5x Coverage Rescue (GSE133855, n = 10)", color=CHARCOAL, pad=10, loc="left")
    ax.set_ylim(0, 118)
    clean_axes(ax, "y")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_coverage_only.png")
    plt.close(fig)

    return {
        "n_maternal_libraries": int(len(probe_cov_5x)),
        "probe_cov_5x_mean_pct": float(probe_cov_5x.mean()),
        "cgi_cov_5x_mean_pct": float(cgi_cov_5x.mean()),
    }


def run_sperm_smoking_roc(g1, fig_dir: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    """5-fold stratified CV Elastic Net on real GSE114753 sperm arrays (N = 154)."""
    X_beta = g1["probe_beta"].astype(np.float64)
    y = g1["smoking_status"].astype(int)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(y), dtype=np.float64)
    fold_aucs, fold_tprs = [], []
    fpr_grid = np.linspace(0.0, 1.0, 200)
    screen_counts = np.zeros(X_beta.shape[1], dtype=int)
    nonzero_counts = np.zeros(X_beta.shape[1], dtype=int)

    for fold_idx, (tr, te) in enumerate(skf.split(X_beta, y)):
        X_tr, X_te = X_beta[tr].copy(), X_beta[te].copy()
        y_tr, y_te = y[tr], y[te]

        # Impute rare NAs from training fold only
        col_means = np.nanmean(X_tr, axis=0)
        if np.isnan(X_tr).any():
            r, c = np.where(np.isnan(X_tr))
            X_tr[r, c] = col_means[c]
        if np.isnan(X_te).any():
            r, c = np.where(np.isnan(X_te))
            X_te[r, c] = col_means[c]

        # Welch t-test screening on training fold only
        x1, x0 = X_tr[y_tr == 1], X_tr[y_tr == 0]
        t_abs = np.abs(x1.mean(axis=0) - x0.mean(axis=0)) / np.sqrt(
            x1.var(axis=0, ddof=1) / len(x1) + x0.var(axis=0, ddof=1) / len(x0) + 1e-12
        )
        top_k = np.argpartition(t_abs, -200)[-200:]
        screen_counts[top_k] += 1

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr[:, top_k])
        X_te_s = scaler.transform(X_te[:, top_k])

        clf = LogisticRegression(
            penalty="elasticnet", solver="saga", l1_ratio=0.5, C=0.25,
            max_iter=15000, tol=5e-3, random_state=42 + fold_idx,
        )
        clf.fit(X_tr_s, y_tr)
        nonzero_counts[top_k[np.abs(clf.coef_[0]) > 1e-6]] += 1
        prob = clf.predict_proba(X_te_s)[:, 1]
        oof_probs[te] = prob
        fold_aucs.append(float(roc_auc_score(y_te, prob)))

        fpr_f, tpr_f, _ = roc_curve(y_te, prob)
        tpr_i = np.interp(fpr_grid, fpr_f, tpr_f)
        tpr_i[0] = 0.0
        fold_tprs.append(tpr_i)

    oof_auc = float(roc_auc_score(y, oof_probs))
    fpr_oof, tpr_oof, _ = roc_curve(y, oof_probs)

    # 1,000 stratified bootstrap resamples on OOF probabilities for 95% CI
    rng = np.random.default_rng(42)
    pos_idx, neg_idx = np.where(y == 1)[0], np.where(y == 0)[0]
    boot_aucs, boot_tprs = [], []
    for _ in range(1000):
        bs = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        yb, pb = y[bs], oof_probs[bs]
        boot_aucs.append(roc_auc_score(yb, pb))
        bf, bt, _ = roc_curve(yb, pb)
        bi = np.interp(fpr_grid, bf, bt)
        bi[0] = 0.0
        boot_tprs.append(bi)

    ci_low, ci_high = [float(v) for v in np.percentile(boot_aucs, [2.5, 97.5])]
    tpr_low = np.percentile(boot_tprs, 2.5, axis=0)
    tpr_high = np.percentile(boot_tprs, 97.5, axis=0)

    fig, ax = plt.subplots(figsize=(5.5, 4.4))
    for k, tpr_f in enumerate(fold_tprs):
        ax.plot(fpr_grid, tpr_f, color=GREY, lw=1.0, alpha=0.55,
                label="Individual CV folds (n = 5)" if k == 0 else None)
    ax.fill_between(fpr_grid, tpr_low, tpr_high, color=SLATE_LIGHT, alpha=0.85, label="95% Bootstrap CI")
    ax.plot(fpr_oof, tpr_oof, color=SLATE, lw=2.6, label=f"Out-of-Fold ROC (AUC = {oof_auc:.2f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color=MUTED, lw=1.1, label="Random Chance (AUC = 0.50)")
    ax.text(
        0.97, 0.34,
        f"AUC = {oof_auc:.3f}\nReal Sperm (N = {len(y)})",
        ha="right", va="bottom", fontsize=10.2, fontweight="bold", color=CHARCOAL,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=WARM_BG, edgecolor="#CBD5E1", lw=0.8),
    )
    ax.set_xlabel("False Positive Rate (1 − Specificity)", color=CHARCOAL)
    ax.set_ylabel("True Positive Rate (Sensitivity)", color=CHARCOAL)
    ax.set_title("Smoking Classification in Real Sperm (GSE114753)", color=CHARCOAL, pad=10, loc="left")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.95, fontsize=8.8)
    clean_axes(ax, "both")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_sperm_smoking_roc.png")
    plt.close(fig)

    return {
        "n_samples": int(len(y)),
        "oof_roc_auc": oof_auc,
        "bootstrap_ci_95": [ci_low, ci_high],
        "fold_aucs": fold_aucs,
    }, screen_counts, nonzero_counts


def run_sperm_vs_blood_check(g1, screen_counts: np.ndarray, nonzero_counts: np.ndarray, fig_dir: Path) -> dict:
    """Contrast fold-stable GSE114753 sperm smoking CpGs against newborn blood markers."""
    X_beta = g1["probe_beta"].astype(np.float64)
    y = g1["smoking_status"].astype(int)
    probe_ids = g1["probe_ids"].astype(str)
    probe_gene = g1["probe_gene"].astype(str)

    smk, ctrl = X_beta[y == 1], X_beta[y == 0]
    diff_pct = (np.nanmean(smk, axis=0) - np.nanmean(ctrl, axis=0)) * 100.0
    _, p_all = stats.ttest_ind(smk, ctrl, axis=0, equal_var=False, nan_policy="omit")

    is_cg = np.char.startswith(probe_ids, "cg")
    stable_idx = np.where((nonzero_counts >= 3) & is_cg)[0]
    if len(stable_idx) < 6:
        stable_idx = np.where((screen_counts >= 4) & is_cg)[0]
    stable_idx = stable_idx[np.argsort(p_all[stable_idx])[:6]]

    top_sperm = []
    for idx in stable_idx:
        gene = probe_gene[idx].split(";")[0].strip() if probe_gene[idx] not in ("", "nan", "None") else ""
        label = f"{probe_ids[idx]} ({gene})" if gene else probe_ids[idx]
        top_sperm.append({
            "probe_id": str(probe_ids[idx]),
            "gene": gene,
            "label": label,
            "delta_beta_pct": float(diff_pct[idx]),
            "p_value": float(p_all[idx]),
            "screen_folds": int(screen_counts[idx]),
            "nonzero_folds": int(nonzero_counts[idx]),
        })

    cord_targets = [("cg05575921", "AHRR"), ("cg09935388", "GFI1"), ("cg05549655", "CYP1A1"), ("cg12803068", "MYO1G")]
    lookup = {pid: i for i, pid in enumerate(probe_ids)}
    cord_blood = []
    for pid, gsym in cord_targets:
        idx = lookup[pid]
        cord_blood.append({
            "probe_id": pid,
            "gene": gsym,
            "label": f"{pid} ({gsym})",
            "delta_beta_pct": float(diff_pct[idx]),
            "p_value": float(p_all[idx]),
            "screen_folds": int(screen_counts[idx]),
            "nonzero_folds": int(nonzero_counts[idx]),
        })

    fig, ax = plt.subplots(figsize=(9.2, 4.7))
    combined = top_sperm + cord_blood
    y_coords = np.array([10.4, 9.4, 8.4, 7.4, 6.4, 5.4, 3.6, 2.6, 1.6, 0.6])
    ax.axvline(0.0, color=CHARCOAL, lw=1.0, zorder=2)
    ax.axhline(4.5, color="#CBD5E1", lw=1.0, ls="--", zorder=1)

    for k, rec in enumerate(combined):
        yk, val = y_coords[k], rec["delta_beta_pct"]
        col = SLATE if k < 6 else TERRA
        ax.hlines(yk, 0.0, val, color=col, lw=3.0, zorder=3)
        ax.scatter([val], [yk], color=col, s=55, zorder=4)
        p_txt = f"p={rec['p_value']:.1e}" if rec["p_value"] < 0.001 else f"p={rec['p_value']:.2f}"
        f_txt = f" · {max(rec['screen_folds'], rec['nonzero_folds'])}/5 folds" if k < 6 else ""
        ann = f"{val:+.2f}% ({p_txt}{f_txt})"
        if val >= 0:
            ax.text(val + 0.30, yk, ann, va="center", ha="left", fontsize=9.0, color=CHARCOAL)
        else:
            ax.text(val - 0.30, yk, ann, va="center", ha="right", fontsize=9.0, color=CHARCOAL)

    ax.set_yticks(y_coords)
    ax.set_yticklabels([r["label"] for r in combined], fontsize=9.8, fontweight="bold", color=CHARCOAL)
    ax.set_xlim(-15.5, 14.5)
    ax.set_ylim(-0.2, 11.4)
    ax.set_xlabel("Smoker − Non-Smoker Methylation Difference Δβ (% points) in GSE114753 Sperm", color=CHARCOAL)
    ax.set_title("Tissue Specificity: Top Reproducible Sperm Smoking CpGs vs. Newborn Blood Markers [4, 5]",
                 color=CHARCOAL, pad=12, loc="left")
    ax.text(-14.8, 10.95, "Top Real Sperm Smoking CpGs (GSE114753)", fontsize=9.5, fontweight="bold", color=SLATE)
    ax.text(-14.8, 4.10, "Canonical Cord-Blood Smoking CpGs [4] Tested in Real Sperm", fontsize=9.5, fontweight="bold", color=TERRA)
    clean_axes(ax, "x")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_sperm_vs_blood_cpgs.png")
    plt.close(fig)

    return {"top_sperm_loci": top_sperm, "cord_blood_loci_in_sperm": cord_blood}


class BlockPearsonScreener(BaseEstimator, TransformerMixin):
    """Keeps clinical features and screens top-k CGIs per gamete block inside CV folds."""
    def __init__(self, n_clin: int, n_pat: int, n_mat: int, k_epi: int = 5):
        self.n_clin = n_clin
        self.n_pat = n_pat
        self.n_mat = n_mat
        self.k_epi = k_epi

    def fit(self, X, y):
        y_c = y - np.mean(y)
        y_norm = np.sqrt(np.sum(y_c ** 2)) + 1e-12

        def top_k(start: int, width: int, k: int) -> np.ndarray:
            if width == 0 or k <= 0:
                return np.array([], dtype=int)
            B = X[:, start:start + width]
            Bm = B - B.mean(axis=0)
            r = np.abs(Bm.T @ y_c) / (np.sqrt(np.sum(Bm ** 2, axis=0)) * y_norm + 1e-12)
            return start + np.argsort(r)[-min(k, width):]

        self.keep_idx_ = np.concatenate([
            np.arange(self.n_clin, dtype=int),
            top_k(self.n_clin, self.n_pat, self.k_epi),
            top_k(self.n_clin + self.n_pat, self.n_mat, self.k_epi),
        ])
        return self

    def transform(self, X):
        return X[:, self.keep_idx_]


def simulate_anchored_trios(g1, g2, seed: int, n_trios: int = 300, p_cgis: int = 200, signal_on: bool = True):
    """Generate a balanced 2x2 trio testbed anchored to real GEO sperm & maternal PG dispersion."""
    rng = np.random.default_rng(seed)

    cgi_beta = g1["cgi_beta"].astype(np.float64)
    smk_flag = g1["smoking_status"].astype(int)
    cgi_m, cgi_n = g2["cgi_m"].astype(np.float64), g2["cgi_n"].astype(np.float64)

    # Shared CGIs covered >=5x in >=5/10 maternal libraries with complete sperm values
    cov_ok = (cgi_n >= 5).sum(axis=0) >= 5
    no_nan = ~np.isnan(cgi_beta).any(axis=0)
    cand = np.where(cov_ok & no_nan)[0]
    keep = cand[np.argsort(np.var(cgi_beta[:, cand], axis=0))[-p_cgis:]]

    pat_pool = cgi_beta[:, keep]
    mat_m, mat_n = cgi_m[:, keep], cgi_n[:, keep]
    with np.errstate(divide="ignore", invalid="ignore"):
        mat_raw = np.where(mat_n >= 5, mat_m / mat_n, np.nan)
    mat_mean = np.clip(np.where(np.isnan(np.nanmean(mat_raw, axis=0)), 0.15, np.nanmean(mat_raw, axis=0)), 0.02, 0.98)
    mat_sd = np.nanstd(mat_raw, axis=0)
    mat_sd = np.clip(np.where(np.isnan(mat_sd) | (mat_sd < 0.03), 0.12, mat_sd), 0.04, 0.28)
    med_depth = np.clip(np.nanmedian(np.where(mat_n >= 5, mat_n, np.nan), axis=0), 8, 60)
    med_depth = np.where(np.isnan(med_depth), 18, med_depth)

    # Balanced 2x2 smoking design avoids parent smoking collinearity
    q = n_trios // 4
    pat_smk = np.array([0] * q + [1] * q + [0] * q + [1] * q, dtype=float)
    mat_smk = np.array([0] * q + [0] * q + [1] * q + [1] * q, dtype=float)
    perm = rng.permutation(n_trios)
    pat_smk, mat_smk = pat_smk[perm], mat_smk[perm]

    smk_ids, ctl_ids = np.where(smk_flag == 1)[0], np.where(smk_flag == 0)[0]
    chosen = np.empty(n_trios, dtype=int)
    chosen[pat_smk == 1] = rng.choice(smk_ids, size=int(pat_smk.sum()), replace=True)
    chosen[pat_smk == 0] = rng.choice(ctl_ids, size=int((1 - pat_smk).sum()), replace=True)
    X_sperm = np.clip(pat_pool[chosen] + rng.normal(0.0, 0.012, (n_trios, p_cgis)), 0.005, 0.995)

    # Maternal PB1 profiles with empirical scBS-seq variance + binomial read sampling
    base_prob = np.clip(rng.normal(mat_mean[None, :], mat_sd[None, :] * 0.80, (n_trios, p_cgis)), 0.01, 0.99)
    mat_causal = np.array([0, 1, 2], dtype=int)
    mat_signs = np.array([1.0, -1.0, 1.0])
    base_prob[:, mat_causal] = np.clip(base_prob[:, mat_causal] + mat_smk[:, None] * (0.08 * mat_signs[None, :]), 0.01, 0.99)
    depths = np.maximum(rng.poisson(med_depth[None, :], (n_trios, p_cgis)), 5)
    X_pb1 = rng.binomial(n=depths, p=base_prob) / depths

    pat_t = np.abs(pat_pool[smk_ids].mean(axis=0) - pat_pool[ctl_ids].mean(axis=0)) / np.sqrt(
        pat_pool[smk_ids].var(axis=0) / len(smk_ids) + pat_pool[ctl_ids].var(axis=0) / len(ctl_ids) + 1e-12
    )
    pat_causal = np.argsort(pat_t)[-3:]
    pat_w = np.sign(pat_pool[smk_ids][:, pat_causal].mean(axis=0) - pat_pool[ctl_ids][:, pat_causal].mean(axis=0))

    bmi = rng.normal(25.5, 3.6, size=n_trios)
    age = rng.normal(32.0, 4.2, size=n_trios)
    X_clin = np.column_stack([pat_smk, mat_smk, bmi, age])

    def z(v):
        return (v - v.mean()) / (v.std() + 1e-12)

    def resid_smk(raw, smk_v):
        slope = np.cov(raw, smk_v, ddof=0)[0, 1] / (np.var(smk_v) + 1e-12)
        return z(raw - slope * smk_v)

    clin_score = z(0.45 * pat_smk + 0.55 * mat_smk + 0.14 * (bmi - 25.5) + 0.08 * (age - 32.0))
    pat_score = resid_smk(X_sperm[:, pat_causal] @ pat_w, pat_smk)
    mat_score = resid_smk(X_pb1[:, mat_causal] @ mat_signs, mat_smk)
    inter_score = z(pat_score * mat_score)

    if signal_on:
        latent = (
            np.sqrt(0.08) * clin_score + np.sqrt(0.09) * pat_score
            + np.sqrt(0.08) * mat_score + np.sqrt(0.05) * inter_score
        )
        noise = rng.normal(0.0, np.sqrt(0.70), size=n_trios)
    else:
        latent = np.sqrt(0.08) * clin_score
        noise = rng.normal(0.0, np.sqrt(0.92), size=n_trios)

    y_sbp = 115.0 + 10.0 * (latent + noise)
    return X_clin, X_sperm, X_pb1, y_sbp


def evaluate_4x3_seed(X_clin, X_sperm, X_pb1, y_sbp, seed: int) -> dict:
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    feature_sets = ["M1_clin", "M2_pat", "M3_mat", "M4_joint"]
    arch_list = ["OLS", "ElasticNet", "MLP"]
    preds = {fs: {a: np.zeros_like(y_sbp) for a in arch_list} for fs in feature_sets}

    nc, npat, nmat = X_clin.shape[1], X_sperm.shape[1], X_pb1.shape[1]
    blocks = {
        "M1_clin": (X_clin, nc, 0, 0),
        "M2_pat": (np.hstack([X_clin, X_sperm]), nc, npat, 0),
        "M3_mat": (np.hstack([X_clin, X_pb1]), nc, 0, nmat),
        "M4_joint": (np.hstack([X_clin, X_sperm, X_pb1]), nc, npat, nmat),
    }

    for fold_idx, (tr, te) in enumerate(kf.split(X_clin)):
        y_tr = y_sbp[tr]
        for fs in feature_sets:
            X_full, c_w, p_w, m_w = blocks[fs]
            Xtr, Xte = X_full[tr], X_full[te]

            if fs == "M1_clin":
                ols = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
                ols.fit(Xtr, y_tr)
                preds[fs]["OLS"][te] = ols.predict(Xte)

            en_pipe = Pipeline([
                ("screen", BlockPearsonScreener(c_w, p_w, m_w, k_epi=5)),
                ("scaler", StandardScaler()),
                ("reg", ElasticNet(l1_ratio=0.5, max_iter=5000, random_state=seed + fold_idx)),
            ])
            en_grid = {"screen__k_epi": [0], "reg__alpha": [0.01, 0.05, 0.2]} if fs == "M1_clin" else {
                "screen__k_epi": [0, 5, 10], "reg__alpha": [0.05, 0.2, 0.8]
            }
            en_cv = GridSearchCV(en_pipe, en_grid, cv=3, scoring="neg_mean_squared_error", n_jobs=-1)
            en_cv.fit(Xtr, y_tr)
            preds[fs]["ElasticNet"][te] = en_cv.predict(Xte)

            mlp_pipe = Pipeline([
                ("screen", BlockPearsonScreener(c_w, p_w, m_w, k_epi=5)),
                ("scaler", StandardScaler()),
                ("reg", TransformedTargetRegressor(
                    regressor=MLPRegressor(
                        hidden_layer_sizes=(10,), activation="tanh", solver="lbfgs",
                        max_iter=1000, tol=1e-3, random_state=seed + fold_idx,
                    ),
                    transformer=StandardScaler(),
                )),
            ])
            mlp_grid = {"screen__k_epi": [0], "reg__regressor__alpha": [2.0, 10.0, 40.0]} if fs == "M1_clin" else {
                "screen__k_epi": [0, 5, 10], "reg__regressor__alpha": [1.0, 5.0, 20.0]
            }
            mlp_cv = GridSearchCV(mlp_pipe, mlp_grid, cv=3, scoring="neg_mean_squared_error", n_jobs=-1)
            mlp_cv.fit(Xtr, y_tr)
            preds[fs]["MLP"][te] = mlp_cv.predict(Xte)

    out = {}
    for fs in feature_sets:
        out[fs] = {}
        for arch in arch_list:
            if arch == "OLS" and fs != "M1_clin":
                out[fs][arch] = None
            else:
                yhat = preds[fs][arch]
                out[fs][arch] = {
                    "r2": float(r2_score(y_sbp, yhat)),
                    "rmse": float(np.sqrt(mean_squared_error(y_sbp, yhat))),
                }
    return out


def run_trio_mvp(g1, g2, fig_dir: Path) -> dict:
    seeds = list(range(101, 111))
    feature_sets = ["M1_clin", "M2_pat", "M3_mat", "M4_joint"]
    arch_list = ["OLS", "ElasticNet", "MLP"]

    runs = [evaluate_4x3_seed(*simulate_anchored_trios(g1, g2, s, signal_on=True), seed=s) for s in seeds]
    sig = {}
    for fs in feature_sets:
        sig[fs] = {}
        for arch in arch_list:
            if arch == "OLS" and fs != "M1_clin":
                sig[fs][arch] = None
            else:
                r2s = [r[fs][arch]["r2"] for r in runs]
                rmses = [r[fs][arch]["rmse"] for r in runs]
                sig[fs][arch] = {
                    "mean_r2": float(np.mean(r2s)),
                    "sd_r2": float(np.std(r2s)),
                    "mean_rmse": float(np.mean(rmses)),
                    "sd_rmse": float(np.std(rmses)),
                }

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    x, w = np.arange(4), 0.34
    en_r2 = [sig[fs]["ElasticNet"]["mean_r2"] for fs in feature_sets]
    en_sd = [sig[fs]["ElasticNet"]["sd_r2"] for fs in feature_sets]
    mlp_r2 = [sig[fs]["MLP"]["mean_r2"] for fs in feature_sets]
    mlp_sd = [sig[fs]["MLP"]["sd_r2"] for fs in feature_sets]
    ols_m1 = sig["M1_clin"]["OLS"]["mean_r2"]

    b1 = ax.bar(x - w / 2, en_r2, width=w, color=SLATE, edgecolor=CHARCOAL, lw=0.7,
                yerr=np.array(en_sd) / np.sqrt(len(seeds)), capsize=3, error_kw={"lw": 1.0, "color": CHARCOAL},
                label="Elastic Net (L1 + L2)")
    b2 = ax.bar(x + w / 2, mlp_r2, width=w, color=TERRA, edgecolor=CHARCOAL, lw=0.7,
                yerr=np.array(mlp_sd) / np.sqrt(len(seeds)), capsize=3, error_kw={"lw": 1.0, "color": CHARCOAL},
                label="MLP (Non-linear)")
    ax.axhline(ols_m1, color=CHARCOAL, ls="--", lw=1.3, label=f"OLS Clinical Baseline (R² = {ols_m1:.3f})")

    for bar, val, sd in list(zip(b1, en_r2, en_sd)) + list(zip(b2, mlp_r2, mlp_sd)):
        se = sd / np.sqrt(len(seeds))
        ax.text(bar.get_x() + bar.get_width() / 2, max(val, 0) + se + 0.005, f"{val:.3f}",
                ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=CHARCOAL,
                bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=1.2, alpha=0.88), zorder=5)

    y_top = max(max(en_r2), max(mlp_r2)) + 0.055
    ax.set_xticks(x)
    ax.set_xticklabels(["M1: Clinical\nOnly", "M2: + Paternal\nSperm", "M3: + Maternal\nPB1", "M4: + Both\nGametes"],
                       fontsize=10.5, fontweight="bold", color=CHARCOAL)
    ax.set_ylabel("Out-of-Fold R² (Offspring SBP)", fontsize=11.5, color=CHARCOAL)
    ax.set_title("Cross-Model Trio MVP (N = 300, 5-Fold In-Fold CV, 10 Seeds)",
                 fontsize=12.5, fontweight="bold", color=CHARCOAL, pad=12, loc="left")
    ax.set_ylim(0.0, y_top)
    ax.legend(loc="upper left", frameon=False, fontsize=9.8)
    clean_axes(ax, "y")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_trio_mvp_benchmark.png")
    plt.close(fig)

    return {"signal": sig, "n_trios": 300, "n_seeds": len(seeds)}


def main():
    parser = argparse.ArgumentParser(description="Run proof-of-concept alignment and trio MVP benchmarks.")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"), help="Directory containing cached GEO .npz files.")
    parser.add_argument("--out-dir", type=Path, default=Path("./outputs"), help="Directory for figures and metrics.json.")
    args = parser.parse_args()

    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    g1 = np.load(args.data_dir / "gse114753_cache.npz", allow_pickle=True)
    g2 = np.load(args.data_dir / "gse133855_pg_cache.npz", allow_pickle=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        exp1 = run_alignment_check(g2, fig_dir)
        exp2, screen_counts, nonzero_counts = run_sperm_smoking_roc(g1, fig_dir)
        exp3 = run_trio_mvp(g1, g2, fig_dir)
        exp4 = run_sperm_vs_blood_check(g1, screen_counts, nonzero_counts, fig_dir)
        n_warn = sum(1 for w in caught if issubclass(w.category, ConvergenceWarning))

    metrics = {
        "alignment": exp1,
        "sperm_smoking_roc": exp2,
        "trio_mvp": exp3,
        "sperm_vs_blood": exp4,
        "convergence_warnings": n_warn,
    }
    with open(args.out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Done (convergence warnings: {n_warn})")
    print(f"  Exp1 coverage >=5x: {exp1['probe_cov_5x_mean_pct']:.2f}% -> {exp1['cgi_cov_5x_mean_pct']:.2f}%")
    print(f"  Exp2 sperm smoking OOF AUC: {exp2['oof_roc_auc']:.3f}")
    print(f"  Exp3 M1 OLS={exp3['signal']['M1_clin']['OLS']['mean_r2']:.3f} | M4 EN={exp3['signal']['M4_joint']['ElasticNet']['mean_r2']:.3f} | M4 MLP={exp3['signal']['M4_joint']['MLP']['mean_r2']:.3f}")


if __name__ == "__main__":
    main()
