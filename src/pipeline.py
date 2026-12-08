"""End-to-end orchestration for the Innovation Text Mining Pipeline."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Callable, Dict, List, Optional

import pandas as pd
import pymupdf

from .extract import extract_corpus
from .models import SupervisedLDAResult, UnsupervisedLDAResult, run_supervised_lda, run_unsupervised_lda
from .preprocess import TextPreprocessor


def read_reference_text(path: Path) -> str:
    """Read reference innovation text from a .txt or .pdf file."""
    if path.suffix.lower() == ".pdf":
        doc = pymupdf.open(str(path))
        text = "\n".join(page.get_text("text") or "" for page in doc)
        doc.close()
        return text
    return path.read_text(encoding="utf-8", errors="ignore")


def _norm_name(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", " ", str(name).lower()).strip()
    for suf in ("limited", "ltd", "india", "inc", "corp", "pvt", "private"):
        s = re.sub(rf"\b{suf}\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def merge_financial_data(corpus_df: pd.DataFrame, fin_df: pd.DataFrame) -> pd.DataFrame:
    """Merge financial/R&D data onto extracted documents using CIN+Year or Company_Name+Year."""
    df = corpus_df.copy()
    fin = fin_df.copy()
    fin.columns = [c.strip() for c in fin.columns]

    col_map = {}
    for c in fin.columns:
        cl = c.lower().replace(" ", "_")
        if cl in ("cin", "company_cin"):
            col_map[c] = "fin_cin"
        elif cl in ("company_name", "company", "firm_name", "name"):
            col_map[c] = "fin_company_name"
        elif cl in ("year", "fiscal_year", "fy"):
            col_map[c] = "fin_year"
        elif cl in ("r&d_expenses", "rd_expenses", "rnd_expenses", "rd", "r_and_d"):
            col_map[c] = "rd_expenses"
        elif cl in ("total_sales", "sales", "revenue", "net_sales"):
            col_map[c] = "total_sales"
        elif cl in ("rd_intensity", "r&d_intensity", "rnd_intensity"):
            col_map[c] = "rd_intensity"
        elif cl in ("industry", "nic", "sic", "sector", "gics"):
            col_map[c] = "industry"
    fin = fin.rename(columns=col_map)

    if "rd_intensity" not in fin.columns and {"rd_expenses", "total_sales"}.issubset(fin.columns):
        sales = pd.to_numeric(fin["total_sales"], errors="coerce").replace(0, pd.NA)
        rd = pd.to_numeric(fin["rd_expenses"], errors="coerce")
        fin["rd_intensity"] = rd / sales

    if "fin_year" in fin.columns:
        fin["fin_year"] = pd.to_numeric(fin["fin_year"], errors="coerce").astype("Int64")
        df["year_int"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")

    if "fin_cin" in fin.columns and (df["cin"].astype(str).str.len() > 0).any():
        fin["fin_cin_upper"] = fin["fin_cin"].astype(str).str.upper().str.strip()
        df["cin_upper"] = df["cin"].astype(str).str.upper().str.strip()
        merged = df.merge(
            fin,
            left_on=["cin_upper", "year_int"],
            right_on=["fin_cin_upper", "fin_year"],
            how="left",
        )
    elif "fin_company_name" in fin.columns:
        fin["norm_name"] = fin["fin_company_name"].map(_norm_name)
        df["norm_name"] = df["company_name"].map(_norm_name)
        merged = df.merge(
            fin,
            left_on=["norm_name", "year_int"],
            right_on=["norm_name", "fin_year"],
            how="left",
        )
    else:
        return df

    if "fin_cin" in merged.columns:
        merged["cin"] = merged["cin"].where(merged["cin"].astype(str).str.len() > 0, merged["fin_cin"].fillna(""))
    if "fin_company_name" in merged.columns:
        merged["company_name"] = merged["fin_company_name"].fillna(merged["company_name"])

    return merged


def run_full_pipeline(
    pdf_dir: Path,
    output_dir: Path,
    reference_path: Path,
    k_list: List[int],
    primary_k: Optional[int] = None,
    financial_csv: Optional[Path] = None,
    run_unsupervised: bool = True,
    run_supervised: bool = False,
    slda_k: int = 100,
    slda_k_candidates: Optional[List[int]] = None,
    lda_iterations: int = 300,
    slda_iterations: int = 100,
    enable_ocr: bool = False,
    workers: int = 1,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> Dict[str, object]:
    """Run extraction, preprocessing, LDA/sLDA modeling, and export full panel + distributions."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "cache"

    if progress_callback:
        progress_callback("Extracting PDFs (with checkpointing)...", 0.1)

    corpus_df = extract_corpus(
        input_dir=pdf_dir,
        cache_dir=cache_dir,
        enable_ocr=enable_ocr,
        workers=workers,
    )

    if financial_csv is not None and financial_csv.exists():
        fin_df = pd.read_csv(financial_csv) if financial_csv.suffix.lower() == ".csv" else pd.read_excel(financial_csv)
        corpus_df = merge_financial_data(corpus_df, fin_df)

    if progress_callback:
        progress_callback("Preprocessing text corpus...", 0.35)

    prep = TextPreprocessor()
    tokenized_docs, vocab = prep.fit_transform_corpus(
        corpus_df["text"].fillna("").tolist(),
        corpus_df["company_name"].fillna("").tolist(),
    )

    ref_text = read_reference_text(reference_path)
    ref_tokens = prep.transform_reference(ref_text)

    if primary_k is None:
        primary_k = 40 if 40 in k_list else k_list[0]

    panel = corpus_df[["cin", "company_name", "year", "total_word_count", "page_count", "used_ocr", "file_name"]].copy()
    panel = panel.rename(
        columns={
            "cin": "CIN",
            "company_name": "Company_Name",
            "year": "Year",
            "total_word_count": "Total_Word_Count",
            "page_count": "Page_Count",
            "used_ocr": "Used_OCR",
            "file_name": "Source_File",
        }
    )

    lda_results: Dict[int, UnsupervisedLDAResult] = {}
    if run_unsupervised:
        for idx, k in enumerate(k_list):
            if progress_callback:
                frac = 0.45 + 0.35 * ((idx + 1) / max(1, len(k_list)))
                progress_callback(f"Training Unsupervised LDA (K={k})...", frac)

            res = run_unsupervised_lda(
                tokenized_docs=tokenized_docs,
                ref_tokens=ref_tokens,
                meta_df=corpus_df,
                k=k,
                iterations=lda_iterations,
            )
            lda_results[k] = res
            if k == primary_k:
                panel["Raw_KL_Divergence"] = res.scores_df["raw_kl_divergence"].round(4)
                panel["Text_Innovation_Score"] = res.scores_df["text_innovation_score"].round(4)
                panel["Innovation_Percentile"] = res.scores_df["innovation_percentile"].round(2)
                panel["Topic_Weight_Score"] = res.scores_df["topic_weight_score"].round(4)
            else:
                panel[f"KL_Div_K{k}"] = res.scores_df["raw_kl_divergence"].round(4)
                panel[f"Text_Innovation_Score_K{k}"] = res.scores_df["text_innovation_score"].round(4)

    slda_result: Optional[SupervisedLDAResult] = None
    if run_supervised:
        if "rd_intensity" not in corpus_df.columns or corpus_df["rd_intensity"].notna().sum() < 4:
            raise ValueError(
                "Supervised LDA requires a financial CSV/Excel with at least 4 rows having "
                "R&D_Intensity (or both R&D_Expenses and Total_Sales)."
            )
        if progress_callback:
            progress_callback(f"Training Supervised sLDA (K={slda_k})...", 0.85)

        industry_col = corpus_df["industry"] if "industry" in corpus_df.columns else None
        slda_result = run_supervised_lda(
            tokenized_docs=tokenized_docs,
            meta_df=corpus_df,
            rd_intensity=pd.to_numeric(corpus_df["rd_intensity"], errors="coerce"),
            industry=industry_col,
            k=slda_k,
            k_candidates=slda_k_candidates,
            iterations=slda_iterations,
        )
        panel["sLDA_Score"] = slda_result.scores_df["slda_zscore"].round(4)
        panel["sLDA_Percentile"] = slda_result.scores_df["slda_percentile"].round(2)

    score_cols = [c for c in panel.columns if c == "Text_Innovation_Score" or c.startswith("Text_Innovation_Score_K")]
    corr_df = panel[score_cols].corr().round(4) if len(score_cols) > 1 else pd.DataFrame()

    if progress_callback:
        progress_callback("Exporting panel & distribution files...", 0.95)

    csv_path = output_dir / "innovation_panel_output.csv"
    xlsx_path = output_dir / "innovation_panel_output.xlsx"
    doc_dist_csv_path = output_dir / "document_topic_distribution.csv"
    topic_word_csv_path = output_dir / "topic_word_distribution.csv"
    bundle_zip_path = output_dir / "all_outputs_bundle.zip"

    panel.to_csv(csv_path, index=False)

    primary_lda = lda_results.get(primary_k)
    if primary_lda is not None:
        primary_lda.doc_topic_dist_df.to_csv(doc_dist_csv_path, index=False)
        all_beta = pd.concat([r.topic_word_df for r in lda_results.values()], ignore_index=True)
        all_beta.to_csv(topic_word_csv_path, index=False)
    else:
        pd.DataFrame().to_csv(doc_dist_csv_path, index=False)
        pd.DataFrame().to_csv(topic_word_csv_path, index=False)

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        panel.to_excel(writer, sheet_name="Innovation_Panel", index=False)
        if primary_lda is not None:
            primary_lda.doc_topic_dist_df.to_excel(
                writer, sheet_name=f"Doc_Topic_Dist_K{primary_k}", index=False
            )
            primary_lda.topics_df.to_excel(writer, sheet_name=f"LDA_Topics_K{primary_k}", index=False)
        if slda_result is not None:
            if not slda_result.pfi_df.empty:
                slda_result.pfi_df.to_excel(writer, sheet_name="sLDA_PFI_Topics", index=False)
            if not slda_result.mae_by_year_df.empty:
                slda_result.mae_by_year_df.to_excel(writer, sheet_name="sLDA_MAE_By_Year", index=False)
            if not slda_result.mae_by_industry_df.empty:
                slda_result.mae_by_industry_df.to_excel(writer, sheet_name="sLDA_MAE_By_Industry", index=False)
        if not corr_df.empty:
            corr_df.to_excel(writer, sheet_name="Cross_K_Correlations")

    with zipfile.ZipFile(bundle_zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fpath in (csv_path, xlsx_path, doc_dist_csv_path, topic_word_csv_path):
            if fpath.exists():
                zf.write(fpath, arcname=fpath.name)

    if progress_callback:
        progress_callback("Completed!", 1.0)

    return {
        "panel": panel,
        "vocab_size": len(vocab),
        "lda_results": lda_results,
        "primary_k": primary_k,
        "slda_result": slda_result,
        "corr_df": corr_df,
        "csv_path": csv_path,
        "xlsx_path": xlsx_path,
        "doc_dist_csv_path": doc_dist_csv_path,
        "topic_word_csv_path": topic_word_csv_path,
        "bundle_zip_path": bundle_zip_path,
    }
