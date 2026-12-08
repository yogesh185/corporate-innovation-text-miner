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
    doc_topic_dist_df: pd.DataFrame
    topic_word_df: pd.DataFrame
    ref_topic_dist: List[float]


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
    """Fit Unsupervised LDA and compute Topic Distribution & Topic Weight scores + full distributions."""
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
    ref_topic_dist_arr = np.asarray(ref_topic_dist, dtype=np.float64)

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
    gamma_rows: List[np.ndarray] = []
    for h in doc_indices:
        if h is None:
            raw_kls.append(np.nan)
            topic_weights.append(np.nan)
            gamma_rows.append(np.full(k, np.nan))
        else:
            d_dist = np.asarray(docs_list[h].get_topic_dist(), dtype=np.float64)
            raw_kls.append(kl_divergence(d_dist, ref_topic_dist_arr))
            topic_weights.append(float(d_dist[best_topic_id]))
            gamma_rows.append(d_dist)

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

    # Full Document-Topic Distribution Matrix (gamma) + Reference Textbook Row
    topic_cols = [f"Topic_{tid}" for tid in range(k)]
    gamma_df = pd.DataFrame(np.vstack(gamma_rows), columns=topic_cols).round(6)
    doc_topic_dist_df = pd.concat(
        [
            meta_df[["cin", "company_name", "year"]].rename(
                columns={"cin": "CIN", "company_name": "Company_Name", "year": "Year"}
            ).reset_index(drop=True),
            gamma_df,
        ],
        axis=1,
    )
    ref_row = {"CIN": "REFERENCE", "Company_Name": "Reference_Innovation_Text", "Year": pd.NA}
    for tid in range(k):
        ref_row[f"Topic_{tid}"] = round(float(ref_topic_dist_arr[tid]), 6)
    doc_topic_dist_df = pd.concat([pd.DataFrame([ref_row]), doc_topic_dist_df], ignore_index=True)

    # Extract top 10 words per topic (summary) & top 25 words per topic (beta export)
    topic_rows = []
    beta_rows = []
    kl_map = dict(topic_kls)
    for tid in range(k):
        top_words_10 = model.get_topic_words(tid, top_n=10)
        topic_rows.append(
            {
                "topic_id": tid,
                "is_innovation_topic": tid == best_topic_id,
                "kl_to_reference": round(kl_map[tid], 4),
                "top_keywords": ", ".join(f"{w} ({p:.3f})" for w, p in top_words_10),
            }
        )
        for rank_idx, (word, prob) in enumerate(model.get_topic_words(tid, top_n=25), start=1):
            beta_rows.append(
                {
                    "k": k,
                    "topic_id": tid,
                    "is_innovation_topic": tid == best_topic_id,
                    "word_rank": rank_idx,
                    "word": word,
                    "probability": round(float(prob), 6),
                }
            )
    topics_df = pd.DataFrame(topic_rows).sort_values("kl_to_reference")
    topic_word_df = pd.DataFrame(beta_rows)

    return UnsupervisedLDAResult(
        k=k,
        scores_df=out,
        best_topic_id=best_topic_id,
        best_topic_kl=best_topic_kl,
        topics_df=topics_df,
        doc_topic_dist_df=doc_topic_dist_df,
        topic_word_df=topic_word_df,
        ref_topic_dist=[round(float(x), 6) for x in ref_topic_dist_arr],
    )


@dataclass
class SupervisedLDAResult:
    k: int
    scores_df: pd.DataFrame
    metrics: Dict[str, object]
    pfi_df: pd.DataFrame
    topics_df: pd.DataFrame
    mae_by_year_df: pd.DataFrame
    mae_by_industry_df: pd.DataFrame


def _rank_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    r_true = pd.Series(y_true).rank(method="average").to_numpy()
    r_pred = pd.Series(y_pred).rank(method="average").to_numpy()
    return float(np.mean(np.abs(r_true - r_pred)))


def _three_way_group_split(
    labeled_idx: np.ndarray,
    groups: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Perform firm-grouped Train (~60%) / Validation (~20%) / Test (~20%) split per Stein et al. (2026)."""
    unique_groups = np.unique(groups)
    if len(unique_groups) >= 5:
        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.40, random_state=seed)
        tr_pos, rest_pos = next(gss1.split(labeled_idx, groups=groups))
        train_idx = labeled_idx[tr_pos]
        rest_idx = labeled_idx[rest_pos]
        rest_groups = groups[rest_pos]
        if len(np.unique(rest_groups)) >= 2:
            gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
            va_pos, te_pos = next(gss2.split(rest_idx, groups=rest_groups))
            return train_idx, rest_idx[va_pos], rest_idx[te_pos]
        return train_idx, rest_idx, rest_idx
    if len(unique_groups) >= 3:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.35, random_state=seed)
        tr_pos, te_pos = next(gss.split(labeled_idx, groups=groups))
        return labeled_idx[tr_pos], labeled_idx[te_pos], labeled_idx[te_pos]

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(labeled_idx))
    s1 = max(2, int(0.6 * len(labeled_idx)))
    s2 = max(s1 + 1, int(0.8 * len(labeled_idx))) if len(labeled_idx) >= 5 else s1
    train_idx = labeled_idx[perm[:s1]]
    val_idx = labeled_idx[perm[s1:s2]] if s2 > s1 else labeled_idx[perm[s1:]]
    test_idx = labeled_idx[perm[s2:]] if s2 < len(labeled_idx) else val_idx
    if len(val_idx) == 0:
        val_idx = train_idx
    if len(test_idx) == 0:
        test_idx = val_idx
    return train_idx, val_idx, test_idx


def _train_and_eval_slda_once(
    tokenized_docs: Sequence[List[str]],
    rd_intensity: pd.Series,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    k: int,
    iterations: int,
    alpha: float,
    eta: float,
    mu: float,
    nu_sq: float,
    glm_param: float,
    seed: int,
) -> Tuple[tp.SLDAModel, float]:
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
        model.add_doc(tokenized_docs[idx], y=[float(rd_intensity.loc[idx])])
    model.train(iterations)

    preds, trues = [], []
    for idx in eval_idx:
        valid_toks = [w for w in tokenized_docs[idx] if w in model.used_vocabs]
        if valid_toks:
            doc = model.make_doc(valid_toks)
            _, _ = model.infer(doc, iterations=50)
            preds.append(float(model.estimate(doc)[0]))
            trues.append(float(rd_intensity.loc[idx]))
    mae = _rank_mae(np.asarray(trues), np.asarray(preds))
    return model, mae


def run_supervised_lda(
    tokenized_docs: Sequence[List[str]],
    meta_df: pd.DataFrame,
    rd_intensity: pd.Series,
    industry: Optional[pd.Series] = None,
    k: int = 100,
    k_candidates: Optional[List[int]] = None,
    iterations: int = 100,
    alpha: float = 0.1,
    eta: float = 0.01,
    mu: float = -2.0,
    nu_sq: float = 5.0,
    glm_param: float = 2.0,
    seed: int = 42,
) -> SupervisedLDAResult:
    """Train Supervised LDA (Stein et al., 2026) with 3-way split, validation K selection, and PFI."""
    valid_mask = rd_intensity.notna() & pd.Series([len(t) > 0 for t in tokenized_docs], index=meta_df.index)
    labeled_idx = meta_df.index[valid_mask].to_numpy()

    if len(labeled_idx) < 4:
        raise ValueError(
            f"Need at least 4 labeled documents with R&D intensity to train sLDA (found {len(labeled_idx)})."
        )

    groups = meta_df.loc[labeled_idx, "company_name"].astype(str).to_numpy()
    train_idx, val_idx, test_idx = _three_way_group_split(labeled_idx, groups, seed)

    candidates = sorted(set(k_candidates)) if k_candidates and len(k_candidates) > 1 else [k]
    best_k = candidates[0]
    best_model = None
    best_val_mae = float("inf")
    val_mae_by_k: Dict[int, float] = {}

    for cand_k in candidates:
        m, v_mae = _train_and_eval_slda_once(
            tokenized_docs=tokenized_docs,
            rd_intensity=rd_intensity,
            train_idx=train_idx,
            eval_idx=val_idx,
            k=cand_k,
            iterations=iterations,
            alpha=alpha,
            eta=eta,
            mu=mu,
            nu_sq=nu_sq,
            glm_param=glm_param,
            seed=seed,
        )
        val_mae_by_k[cand_k] = round(v_mae, 3) if not np.isnan(v_mae) else float("nan")
        if best_model is None or (not np.isnan(v_mae) and v_mae < best_val_mae):
            best_val_mae = v_mae
            best_k = cand_k
            best_model = m

    model = best_model
    assert model is not None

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
            topic_loadings.append(np.full(best_k, np.nan))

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
    mean_pred = np.full_like(y_test[valid_eval], np.mean(y_test[valid_eval]))
    bench1_mae = _rank_mae(y_test[valid_eval], mean_pred) if valid_eval.any() else np.nan

    metrics: Dict[str, object] = {
        "selected_k": int(best_k),
        "n_labeled_total": int(len(labeled_idx)),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "slda_test_rank_mae": round(slda_mae, 3) if not np.isnan(slda_mae) else None,
        "benchmark1_mean_rank_mae": round(bench1_mae, 3) if not np.isnan(bench1_mae) else None,
        "validation_mae_by_k": val_mae_by_k,
    }

    ind_pred_all = None
    if industry is not None and industry.loc[test_idx].notna().any():
        ind_means = (
            pd.DataFrame({"y": rd_intensity.loc[train_idx], "ind": industry.loc[train_idx]})
            .groupby("ind")["y"]
            .mean()
        )
        ind_pred_all = industry.loc[test_idx].map(ind_means).fillna(rd_intensity.loc[train_idx].mean()).to_numpy()
        metrics["benchmark2_industry_rank_mae"] = round(
            _rank_mae(y_test[valid_eval], ind_pred_all[valid_eval]), 3
        )

    # Year-wise and Industry-wise MAE Breakdown (Stein et al., 2026 Table 5)
    test_eval_df = pd.DataFrame(
        {
            "year": meta_df.loc[test_idx, "year"].to_numpy(),
            "industry": industry.loc[test_idx].to_numpy() if industry is not None else "All",
            "y_true": y_test,
            "slda_pred": p_test,
            "bench1_pred": np.mean(y_test[valid_eval]) if valid_eval.any() else np.nan,
            "bench2_pred": ind_pred_all if ind_pred_all is not None else np.nan,
        }
    ).dropna(subset=["y_true", "slda_pred"])

    year_rows = []
    if not test_eval_df.empty and test_eval_df["year"].notna().any():
        for yr, grp in test_eval_df.groupby("year"):
            row = {
                "Year": int(yr),
                "N": len(grp),
                "Benchmark_1_MAE": round(_rank_mae(grp["y_true"].to_numpy(), grp["bench1_pred"].to_numpy()), 3),
                "sLDA_MAE": round(_rank_mae(grp["y_true"].to_numpy(), grp["slda_pred"].to_numpy()), 3),
            }
            if grp["bench2_pred"].notna().any():
                row["Benchmark_2_Industry_MAE"] = round(
                    _rank_mae(grp["y_true"].to_numpy(), grp["bench2_pred"].to_numpy()), 3
                )
            year_rows.append(row)
    mae_by_year_df = pd.DataFrame(year_rows)

    ind_rows = []
    if not test_eval_df.empty and test_eval_df["industry"].notna().any():
        for ind_val, grp in test_eval_df.groupby("industry"):
            row = {
                "Industry": str(ind_val),
                "N": len(grp),
                "Benchmark_1_MAE": round(_rank_mae(grp["y_true"].to_numpy(), grp["bench1_pred"].to_numpy()), 3),
                "sLDA_MAE": round(_rank_mae(grp["y_true"].to_numpy(), grp["slda_pred"].to_numpy()), 3),
            }
            if grp["bench2_pred"].notna().any():
                row["Benchmark_2_Industry_MAE"] = round(
                    _rank_mae(grp["y_true"].to_numpy(), grp["bench2_pred"].to_numpy()), 3
                )
            ind_rows.append(row)
    mae_by_industry_df = pd.DataFrame(ind_rows)

    # Permutation Feature Importance (PFI)
    gamma_test = np.vstack([topic_loadings[i] for i in test_idx if not np.isnan(slda_scores[i])])
    y_eval = rd_intensity.loc[[i for i in test_idx if not np.isnan(slda_scores[i])]].to_numpy(dtype=np.float64)
    pfi_rows = []
    if len(y_eval) >= 2:
        try:
            coeffs = np.array([model.get_regression_coeff(tid) for tid in range(best_k)], dtype=np.float64)
        except Exception:
            coeffs = np.zeros(best_k, dtype=np.float64)

        base_pred = gamma_test @ coeffs
        base_mae = _rank_mae(y_eval, base_pred)
        rng = np.random.default_rng(seed)
        for tid in range(best_k):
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

    topic_rows = [
        {
            "topic_id": tid,
            "top_keywords": ", ".join(f"{w} ({p:.3f})" for w, p in model.get_topic_words(tid, top_n=10)),
        }
        for tid in range(best_k)
    ]
    topics_df = pd.DataFrame(topic_rows)

    return SupervisedLDAResult(
        k=best_k,
        scores_df=out,
        metrics=metrics,
        pfi_df=pfi_df,
        topics_df=topics_df,
        mae_by_year_df=mae_by_year_df,
        mae_by_industry_df=mae_by_industry_df,
    )
