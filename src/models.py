"""Unsupervised LDA (Nousiainen et al., 2024) and Supervised sLDA (Stein et al., 2026) engines."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import tomotopy as tp
from sklearn.model_selection import GroupShuffleSplit


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """Compute smoothed KL(p || q) = sum(p * log(p / q))."""
    p_s = np.asarray(p, dtype=np.float64) + eps
    q_s = np.asarray(q, dtype=np.float64) + eps
    p_s /= p_s.sum()
    q_s /= q_s.sum()
    return float(np.sum(p_s * np.log(p_s / q_s)))


def zscore(series: pd.Series) -> pd.Series:
    std = series.std(ddof=0)
    if pd.isna(std) or std == 0:
        return pd.Series(0.0, index=series.index)
    return (series - series.mean()) / std


@dataclass
class UnsupervisedLDAResult:
    k: int
    scores_df: pd.DataFrame
    best_topic_id: int
    best_topic_kl: float
    topics_df: pd.DataFrame


def run_unsupervised_lda(
    tokenized_docs: Sequence[List[str]],
    ref_tokens: List[str],
    meta_df: pd.DataFrame,
    k: int = 40,
    iterations: int = 300,
    alpha: float = 0.1,
    eta: float = 0.01,
    seed: int = 42,
) -> UnsupervisedLDAResult:
    """Fit Unsupervised LDA and compute Topic Distribution & Topic Weight innovation scores."""
    model = tp.LDAModel(k=k, alpha=alpha, eta=eta, seed=seed)

    doc_indices: List[Optional[int]] = []
    for tokens in tokenized_docs:
        if tokens:
            idx = len(model.docs)
            added = model.add_doc(tokens)
            doc_indices.append(idx if added else None)
        else:
            doc_indices.append(None)

    model.train(iterations)

    # 1. Topic Distribution Method (Nousiainen et al., 2024)
    valid_ref = [w for w in ref_tokens if w in model.used_vocabs]
    if not valid_ref:
        raise ValueError(
            "Reference text has no overlapping vocabulary with the corpus. "
            "Check that your reference text is in English and not empty."
        )
    ref_doc = model.make_doc(valid_ref)
    ref_topic_dist, _ = model.infer(ref_doc, iterations=100)

    # 2. Topic Weight Method (Bellstam et al., 2021; Nousiainen et al., 2024)
    vocab_list = list(model.used_vocabs)
    ref_counts = Counter(valid_ref)
    ref_word_dist = np.array([ref_counts.get(w, 0) for w in vocab_list], dtype=np.float64)
    if ref_word_dist.sum() > 0:
        ref_word_dist /= ref_word_dist.sum()

    topic_kls: List[Tuple[int, float]] = []
    for tid in range(k):
        t_dist = model.get_topic_word_dist(tid)
        topic_kls.append((tid, kl_divergence(t_dist, ref_word_dist)))
    best_topic_id, best_topic_kl = min(topic_kls, key=lambda x: x[1])

    docs_list = list(model.docs)
    raw_kls: List[float] = []
    topic_weights: List[float] = []
    for h in doc_indices:
        if h is None:
            raw_kls.append(np.nan)
            topic_weights.append(np.nan)
        else:
            d_dist = np.asarray(docs_list[h].get_topic_dist(), dtype=np.float64)
            raw_kls.append(kl_divergence(d_dist, ref_topic_dist))
            topic_weights.append(float(d_dist[best_topic_id]))

    out = meta_df[["doc_id", "cin", "company_name", "year", "total_word_count"]].copy()
    out["k"] = k
    out["raw_kl_divergence"] = raw_kls
    out["inverted_kl_score"] = -out["raw_kl_divergence"]
    out["text_innovation_score"] = zscore(out["inverted_kl_score"])

    if out["year"].notna().any():
        out["innovation_percentile"] = (
            out.groupby("year")["text_innovation_score"].rank(pct=True) * 100.0
        )
    else:
        out["innovation_percentile"] = out["text_innovation_score"].rank(pct=True) * 100.0

    out["topic_weight_score"] = topic_weights
    out["topic_weight_zscore"] = zscore(out["topic_weight_score"])

    # Extract top 10 words per topic
    topic_rows = []
    kl_map = dict(topic_kls)
    for tid in range(k):
        top_words = model.get_topic_words(tid, top_n=10)
        topic_rows.append(
            {
                "topic_id": tid,
                "is_innovation_topic": tid == best_topic_id,
                "kl_to_reference": round(kl_map[tid], 4),
                "top_keywords": ", ".join(f"{w} ({p:.3f})" for w, p in top_words),
            }
        )
    topics_df = pd.DataFrame(topic_rows).sort_values("kl_to_reference")

    return UnsupervisedLDAResult(
        k=k,
        scores_df=out,
        best_topic_id=best_topic_id,
        best_topic_kl=best_topic_kl,
        topics_df=topics_df,
    )


@dataclass
class SupervisedLDAResult:
    k: int
    scores_df: pd.DataFrame
    metrics: Dict[str, float]
    pfi_df: pd.DataFrame
    topics_df: pd.DataFrame


def _rank_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    r_true = pd.Series(y_true).rank(method="average").to_numpy()
    r_pred = pd.Series(y_pred).rank(method="average").to_numpy()
    return float(np.mean(np.abs(r_true - r_pred)))


def run_supervised_lda(
    tokenized_docs: Sequence[List[str]],
    meta_df: pd.DataFrame,
    rd_intensity: pd.Series,
    industry: Optional[pd.Series] = None,
    k: int = 100,
    iterations: int = 100,
    alpha: float = 0.1,
    eta: float = 0.01,
    mu: float = -2.0,
    nu_sq: float = 5.0,
    glm_param: float = 2.0,
    seed: int = 42,
) -> SupervisedLDAResult:
    """Train Supervised LDA (Stein et al., 2026) on R&D intensity and infer out-of-sample scores."""
    valid_mask = rd_intensity.notna() & pd.Series([len(t) > 0 for t in tokenized_docs], index=meta_df.index)
    labeled_idx = meta_df.index[valid_mask].to_numpy()

    if len(labeled_idx) < 4:
        raise ValueError(
            f"Need at least 4 labeled documents with R&D intensity to train sLDA (found {len(labeled_idx)})."
        )

    groups = meta_df.loc[labeled_idx, "company_name"].astype(str).to_numpy()
    unique_groups = np.unique(groups)

    if len(unique_groups) >= 3:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.35, random_state=seed)
        tr_pos, te_pos = next(splitter.split(labeled_idx, groups=groups))
        train_idx = labeled_idx[tr_pos]
        test_idx = labeled_idx[te_pos]
    else:
        # Small pilot fallback when fewer than 3 unique companies have R&D labels
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(labeled_idx))
        split = max(2, int(0.7 * len(labeled_idx)))
        train_idx = labeled_idx[perm[:split]]
        test_idx = labeled_idx[perm[split:]] if split < len(labeled_idx) else train_idx

    model = tp.SLDAModel(
        k=k,
        vars="l",
        alpha=alpha,
        eta=eta,
        mu=[mu],
        nu_sq=[nu_sq],
        glm_param=[glm_param],
        seed=seed,
    )

    for idx in train_idx:
        tokens = tokenized_docs[idx]
        y_val = float(rd_intensity.loc[idx])
        model.add_doc(tokens, y=[y_val])

    model.train(iterations)

    # Infer scores for ALL documents
    slda_scores: List[float] = []
    topic_loadings: List[np.ndarray] = []
    for tokens in tokenized_docs:
        valid_toks = [w for w in tokens if w in model.used_vocabs]
        if valid_toks:
            doc = model.make_doc(valid_toks)
            _, _ = model.infer(doc, iterations=50)
            pred = float(model.estimate(doc)[0])
            slda_scores.append(pred)
            topic_loadings.append(np.asarray(doc.get_topic_dist(), dtype=np.float64))
        else:
            slda_scores.append(np.nan)
            topic_loadings.append(np.full(k, np.nan))

    out = meta_df[["doc_id", "cin", "company_name", "year", "total_word_count"]].copy()
    out["slda_raw_score"] = slda_scores
    out["slda_zscore"] = zscore(out["slda_raw_score"])
    if out["year"].notna().any():
        out["slda_percentile"] = out.groupby("year")["slda_raw_score"].rank(pct=True) * 100.0
    else:
        out["slda_percentile"] = out["slda_raw_score"].rank(pct=True) * 100.0

    # Evaluation on test set
    y_test = rd_intensity.loc[test_idx].to_numpy(dtype=np.float64)
    p_test = out.loc[test_idx, "slda_raw_score"].to_numpy(dtype=np.float64)
    valid_eval = ~np.isnan(p_test)
    slda_mae = _rank_mae(y_test[valid_eval], p_test[valid_eval]) if valid_eval.any() else np.nan
    # Benchmark 1: predict constant mean rank
    mean_pred = np.full_like(y_test[valid_eval], np.mean(y_test[valid_eval]))
    bench1_mae = _rank_mae(y_test[valid_eval], mean_pred) if valid_eval.any() else np.nan

    metrics = {
        "n_labeled_total": int(len(labeled_idx)),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "slda_test_rank_mae": round(slda_mae, 3) if not np.isnan(slda_mae) else np.nan,
        "benchmark1_mean_rank_mae": round(bench1_mae, 3) if not np.isnan(bench1_mae) else np.nan,
    }

    if industry is not None and industry.loc[test_idx].notna().any():
        ind_means = (
            pd.DataFrame({"y": rd_intensity.loc[train_idx], "ind": industry.loc[train_idx]})
            .groupby("ind")["y"]
            .mean()
        )
        ind_pred = industry.loc[test_idx].map(ind_means).fillna(rd_intensity.loc[train_idx].mean()).to_numpy()
        metrics["benchmark2_industry_rank_mae"] = round(_rank_mae(y_test[valid_eval], ind_pred[valid_eval]), 3)

    # Permutation Feature Importance (PFI) on evaluation set
    # Use regression weights (glm_param / regression coefficients) + permutation MAE delta
    gamma_test = np.vstack([topic_loadings[i] for i in test_idx if not np.isnan(slda_scores[i])])
    y_eval = rd_intensity.loc[[i for i in test_idx if not np.isnan(slda_scores[i])]].to_numpy(dtype=np.float64)
    pfi_rows = []
    if len(y_eval) >= 2:
        # Get linear regression weights from model (last k elements or get_regression_coeff)
        try:
            coeffs = np.array([model.get_regression_coeff(tid) for tid in range(k)], dtype=np.float64)
        except Exception:
            coeffs = np.zeros(k, dtype=np.float64)

        base_pred = gamma_test @ coeffs
        base_mae = _rank_mae(y_eval, base_pred)
        rng = np.random.default_rng(seed)
        for tid in range(k):
            perm_gamma = gamma_test.copy()
            perm_gamma[:, tid] = rng.permutation(perm_gamma[:, tid])
            perm_mae = _rank_mae(y_eval, perm_gamma @ coeffs)
            pfi_rows.append(
                {
                    "topic_id": tid,
                    "pfi_mae_increase": round(float(perm_mae - base_mae), 4),
                    "slda_coeff": round(float(coeffs[tid]), 4),
                    "top_keywords": ", ".join(f"{w} ({p:.3f})" for w, p in model.get_topic_words(tid, top_n=10)),
                }
            )
    pfi_df = pd.DataFrame(pfi_rows)
    if not pfi_df.empty:
        pfi_df = pfi_df.sort_values("pfi_mae_increase", ascending=False)

    topic_rows = []
    for tid in range(k):
        topic_rows.append(
            {
                "topic_id": tid,
                "top_keywords": ", ".join(f"{w} ({p:.3f})" for w, p in model.get_topic_words(tid, top_n=10)),
            }
        )
    topics_df = pd.DataFrame(topic_rows)

    return SupervisedLDAResult(
        k=k,
        scores_df=out,
        metrics=metrics,
        pfi_df=pfi_df,
        topics_df=topics_df,
    )
