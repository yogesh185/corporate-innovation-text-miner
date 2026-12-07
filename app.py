"""Local Streamlit Web App for Firm-Level Innovation Measurement (LDA & sLDA)."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.pipeline import run_full_pipeline

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PDF_DIR = BASE_DIR / "sample_data"
DEFAULT_OUTPUT_DIR = BASE_DIR / "output"
DEFAULT_REF_TEXT = BASE_DIR / "reference_texts" / "default_innovation_baseline.txt"
TEMPLATE_FIN_CSV = BASE_DIR / "templates" / "financial_data_template.csv"

st.set_page_config(
    page_title="Corporate Innovation Text Miner (LDA & sLDA)",
    page_icon="📊",
    layout="wide",
)

st.title("Corporate Innovation Text Miner (LDA & sLDA)")
st.caption(
    "Implements Unsupervised LDA (Nousiainen et al., 2024) & Supervised LDA (Stein et al., 2026) "
    "for firm-year annual report panels."
)

with st.sidebar:
    st.header("1. Data & Paths")
    pdf_dir_str = st.text_input("Annual Reports Folder (PDFs)", value=str(DEFAULT_PDF_DIR))
    output_dir_str = st.text_input("Output Folder", value=str(DEFAULT_OUTPUT_DIR))

    st.subheader("Reference Textbook")
    ref_upload = st.file_uploader("Upload Reference Text (.txt or .pdf)", type=["txt", "pdf"])
    ref_path_str = st.text_input(
        "Or Local Reference File Path",
        value=str(DEFAULT_REF_TEXT),
        help="e.g., Managing Innovation (Tidd et al., 2005) as .txt or .pdf",
    )

    st.subheader("Financial / R&D Data (for sLDA & CIN)")
    fin_upload = st.file_uploader("Upload Financial CSV/Excel", type=["csv", "xlsx"])
    fin_path_str = st.text_input(
        "Or Local Financial File Path (optional)",
        value="",
        help="Must include Company_Name or CIN, Year, and R&D_Expenses + Total_Sales (or RD_Intensity) for sLDA.",
    )
    use_sample_fin = st.checkbox(
        "Use illustrative sample financial template (for pilot demo only)",
        value=False,
    )

    st.header("2. Model Settings")
    run_unsupervised = st.checkbox("Run Unsupervised LDA (KL Divergence)", value=True)
    k_list = st.multiselect(
        "Topic Counts (K) for Unsupervised LDA",
        options=[10, 15, 20, 25, 30, 35, 40, 60, 80],
        default=[15, 40],
    )
    primary_k = st.selectbox(
        "Primary K for Main Score Columns",
        options=k_list if k_list else [40],
        index=(k_list.index(40) if 40 in k_list else 0) if k_list else 0,
    )
    lda_iterations = st.slider("LDA Training Iterations", min_value=100, max_value=1000, value=300, step=50)

    run_supervised = st.checkbox("Run Supervised LDA (sLDA on R&D Intensity)", value=False)
    slda_k = st.number_input("sLDA Topic Count (K)", min_value=5, max_value=150, value=20, step=5)
    slda_iterations = st.slider("sLDA Training Iterations", min_value=50, max_value=500, value=100, step=25)

    st.header("3. Performance & OCR")
    enable_ocr = st.checkbox("Enable OCR fallback for scanned PDFs (requires Tesseract)", value=False)
    workers = st.slider("Parallel PDF Workers", min_value=1, max_value=min(8, os.cpu_count() or 4), value=1)

    run_btn = st.button("Run Pipeline", type="primary", use_container_width=True)


if run_btn:
    pdf_dir = Path(pdf_dir_str)
    output_dir = Path(output_dir_str)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not pdf_dir.exists():
        st.error(f"PDF folder not found: `{pdf_dir}`")
        st.stop()

    if run_unsupervised and not k_list:
        st.error("Please select at least one topic count K for Unsupervised LDA.")
        st.stop()

    # Resolve reference file
    if ref_upload is not None:
        ref_path = output_dir / f"uploaded_ref{Path(ref_upload.name).suffix}"
        ref_path.write_bytes(ref_upload.getbuffer())
    else:
        ref_path = Path(ref_path_str)
    if not ref_path.exists():
        st.error(f"Reference file not found: `{ref_path}`")
        st.stop()

    # Resolve financial file
    fin_path = None
    if fin_upload is not None:
        fin_path = output_dir / f"uploaded_fin{Path(fin_upload.name).suffix}"
        fin_path.write_bytes(fin_upload.getbuffer())
    elif fin_path_str.strip():
        fin_path = Path(fin_path_str.strip())
    elif use_sample_fin:
        fin_path = TEMPLATE_FIN_CSV

    progress_bar = st.progress(0.0, text="Starting pipeline...")
    try:
        results = run_full_pipeline(
            pdf_dir=pdf_dir,
            output_dir=output_dir,
            reference_path=ref_path,
            k_list=sorted(k_list) if k_list else [40],
            primary_k=primary_k,
            financial_csv=fin_path,
            run_unsupervised=run_unsupervised,
            run_supervised=run_supervised,
            slda_k=int(slda_k),
            lda_iterations=int(lda_iterations),
            slda_iterations=int(slda_iterations),
            enable_ocr=enable_ocr,
            workers=int(workers),
            progress_callback=lambda msg, frac: progress_bar.progress(frac, text=msg),
        )
        st.session_state["results"] = results
        st.success(f"Completed! Output saved to `{results['csv_path']}`")
    except Exception as exc:
        st.error(f"Pipeline error: {exc}")
        st.stop()


if "results" in st.session_state:
    res = st.session_state["results"]
    panel: pd.DataFrame = res["panel"]

    tab1, tab2, tab3 = st.tabs(["Panel Output & Download", "Topics & Feature Importance", "Robustness & Benchmarks"])

    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Documents Processed", len(panel))
        c2.metric("Unique Companies", panel["Company_Name"].nunique())
        c3.metric("Pruned Vocabulary Size", f"{res['vocab_size']:,}")
        if res["slda_result"] is not None:
            c4.metric("sLDA Test Rank MAE", res["slda_result"].metrics.get("slda_test_rank_mae", "N/A"))
        else:
            c4.metric("Primary LDA K", res["primary_k"])

        st.dataframe(panel, use_container_width=True)

        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "Download Panel CSV",
            data=Path(res["csv_path"]).read_bytes(),
            file_name="innovation_panel_output.csv",
            mime="text/csv",
            use_container_width=True,
        )
        dl2.download_button(
            "Download Full Excel Workbook (.xlsx)",
            data=Path(res["xlsx_path"]).read_bytes(),
            file_name="innovation_panel_output.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    with tab2:
        if res["lda_results"]:
            pk = res["primary_k"]
            st.subheader(f"Unsupervised LDA Topics (K={pk}) — Ranked by Similarity to Reference Text")
            st.dataframe(res["lda_results"][pk].topics_df, use_container_width=True)

        if res["slda_result"] is not None and not res["slda_result"].pfi_df.empty:
            st.subheader("Supervised LDA — Top Topics by Permutation Feature Importance (PFI)")
            pfi_top = res["slda_result"].pfi_df.head(10)
            fig = px.bar(
                pfi_top.sort_values("pfi_mae_increase"),
                x="pfi_mae_increase",
                y=pfi_top.sort_values("pfi_mae_increase")["topic_id"].astype(str),
                orientation="h",
                labels={"x": "MAE Increase When Permuted", "y": "Topic ID"},
                title="Top 10 Most Influential sLDA Topics",
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(res["slda_result"].pfi_df, use_container_width=True)

    with tab3:
        if not res["corr_df"].empty:
            st.subheader("Cross-K Robustness: Correlation Matrix of Text Innovation Scores")
            st.dataframe(res["corr_df"], use_container_width=True)
        else:
            st.info("Select 2 or more K values for Unsupervised LDA to view the cross-K correlation matrix.")

        if res["slda_result"] is not None:
            st.subheader("Supervised LDA Evaluation Metrics")
            st.json(res["slda_result"].metrics)
else:
    st.info(
        "Configure your folders and model settings in the left sidebar, then click **Run Pipeline** "
        "to generate your firm-year innovation panel."
    )
