"""FastAPI backend for Corporate Innovation Text Miner (Production & Demo Modes)."""

from __future__ import annotations

import json
import math
import shutil
import threading
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from src.extract import discover_pdfs, parse_metadata_from_path
from src.pipeline import run_full_pipeline

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
JOBS_DIR = BASE_DIR / "output" / "jobs"
DEFAULT_REF_TEXT = BASE_DIR / "reference_texts" / "default_innovation_baseline.txt"
DEMO_PDF_DIR = BASE_DIR / "sample_data"
DEMO_FIN_CSV = BASE_DIR / "templates" / "financial_data_template.csv"

STATIC_DIR.mkdir(parents=True, exist_ok=True)
JOBS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Corporate Innovation Text Miner (LDA & sLDA)")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

JOBS: Dict[str, Dict[str, Any]] = {}


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json(v) for v in obj]
    return obj


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.post("/api/scan-folder")
def scan_folder(folder_path: str = Form(...)) -> Dict[str, Any]:
    p = Path(folder_path.strip())
    if not p.exists() or not p.is_dir():
        raise HTTPException(status_code=400, detail=f"Folder not found: {p}")
    pdfs = discover_pdfs(p)
    companies = set()
    samples = []
    for pdf in pdfs[:500]:
        _, cname, yr = parse_metadata_from_path(pdf, p)
        companies.add(cname)
        if len(samples) < 8:
            samples.append({"file": pdf.name, "company": cname, "year": yr})
    return {
        "total_pdfs": len(pdfs),
        "companies_sampled": len(companies),
        "samples": samples,
    }


def _execute_job(
    job_id: str,
    mode: str,
    pdf_dir: Path,
    out_dir: Path,
    ref_path: Path,
    fin_path: Optional[Path],
    k_list: List[int],
    primary_k: int,
    run_unsupervised: bool,
    run_supervised: bool,
    slda_k: int,
    lda_iterations: int,
    slda_iterations: int,
    enable_ocr: bool,
    workers: int,
) -> None:
    try:
        def on_progress(msg: str, frac: float) -> None:
            JOBS[job_id]["message"] = msg
            JOBS[job_id]["progress"] = round(frac * 100, 1)

        res = run_full_pipeline(
            pdf_dir=pdf_dir,
            output_dir=out_dir,
            reference_path=ref_path,
            k_list=k_list,
            primary_k=primary_k,
            financial_csv=fin_path,
            run_unsupervised=run_unsupervised,
            run_supervised=run_supervised,
            slda_k=slda_k,
            lda_iterations=lda_iterations,
            slda_iterations=slda_iterations,
            enable_ocr=enable_ocr,
            workers=workers,
            progress_callback=on_progress,
        )

        panel: pd.DataFrame = res["panel"]
        pk = res["primary_k"]
        lda_res = res["lda_results"].get(pk)
        slda_res = res["slda_result"]
        corr_df: pd.DataFrame = res["corr_df"]

        # Build chart-ready payloads
        doc_dist_records: List[Dict[str, Any]] = []
        topics_records: List[Dict[str, Any]] = []
        ref_dist: List[float] = []
        if lda_res is not None:
            doc_dist_records = lda_res.doc_topic_dist_df.head(100).to_dict(orient="records")
            topics_records = lda_res.topics_df.to_dict(orient="records")
            ref_dist = lda_res.ref_topic_dist

        slda_payload: Optional[Dict[str, Any]] = None
        if slda_res is not None:
            slda_payload = {
                "metrics": slda_res.metrics,
                "pfi_top": slda_res.pfi_df.head(15).to_dict(orient="records"),
                "mae_by_year": slda_res.mae_by_year_df.to_dict(orient="records"),
                "mae_by_industry": slda_res.mae_by_industry_df.to_dict(orient="records"),
            }

        corr_payload = {}
        if not corr_df.empty:
            corr_payload = {
                "columns": list(corr_df.columns),
                "matrix": corr_df.values.tolist(),
            }

        JOBS[job_id]["files"] = {
            "panel_csv": str(res["csv_path"]),
            "panel_xlsx": str(res["xlsx_path"]),
            "doc_dist_csv": str(res["doc_dist_csv_path"]),
            "topic_word_csv": str(res["topic_word_csv_path"]),
            "bundle_zip": str(res["bundle_zip_path"]),
        }
        JOBS[job_id]["result"] = _clean_json(
            {
                "mode": mode,
                "summary": {
                    "documents": int(len(panel)),
                    "companies": int(panel["Company_Name"].nunique()),
                    "vocab_size": int(res["vocab_size"]),
                    "primary_k": int(pk),
                    "slda_mae": slda_res.metrics.get("slda_test_rank_mae") if slda_res else None,
                    "best_topic_id": lda_res.best_topic_id if lda_res else None,
                },
                "panel": panel.to_dict(orient="records"),
                "panel_columns": list(panel.columns),
                "topics": topics_records,
                "doc_topic_dist": doc_dist_records,
                "ref_topic_dist": ref_dist,
                "slda": slda_payload,
                "corr": corr_payload,
            }
        )
        JOBS[job_id]["status"] = "completed"
        JOBS[job_id]["progress"] = 100.0
        JOBS[job_id]["message"] = "Completed!"
    except Exception as exc:
        JOBS[job_id]["status"] = "error"
        JOBS[job_id]["error"] = str(exc)
        JOBS[job_id]["message"] = f"Error: {exc}"


@app.post("/api/run")
async def start_run(
    mode: str = Form("production"),
    pdf_dir: str = Form(""),
    reference_path: str = Form(""),
    financial_path: str = Form(""),
    k_list: str = Form("15,40"),
    primary_k: int = Form(40),
    run_unsupervised: bool = Form(True),
    run_supervised: bool = Form(False),
    slda_k: int = Form(20),
    lda_iterations: int = Form(300),
    slda_iterations: int = Form(100),
    enable_ocr: bool = Form(False),
    workers: int = Form(2),
    pdf_files: List[UploadFile] = File(default=[]),
    reference_file: Optional[UploadFile] = File(default=None),
    financial_file: Optional[UploadFile] = File(default=None),
) -> Dict[str, str]:
    job_id = uuid.uuid4().hex[:10]
    job_dir = JOBS_DIR / job_id
    upload_pdf_dir = job_dir / "pdfs"
    out_dir = job_dir / "output"
    upload_pdf_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Parse K list
    parsed_k = sorted({int(x.strip()) for x in k_list.split(",") if x.strip().isdigit() and int(x.strip()) > 1})
    if not parsed_k:
        parsed_k = [40]
    if primary_k not in parsed_k:
        primary_k = parsed_k[0]

    # Resolve inputs strictly by mode (Production vs Demo)
    if mode == "demo":
        resolved_pdf_dir = DEMO_PDF_DIR
        resolved_ref_path = DEFAULT_REF_TEXT
        resolved_fin_path: Optional[Path] = DEMO_FIN_CSV if run_supervised else DEMO_FIN_CSV
    else:
        # Production mode: never silently fall back to demo PDFs or demo financial data
        has_uploads = any(f.filename for f in pdf_files)
        if has_uploads:
            for uf in pdf_files:
                if not uf.filename:
                    continue
                fname = Path(uf.filename).name
                dest = upload_pdf_dir / fname
                dest.write_bytes(await uf.read())
                if dest.suffix.lower() == ".zip":
                    extract_target = upload_pdf_dir / dest.stem
                    with zipfile.ZipFile(dest, "r") as zf:
                        zf.extractall(extract_target)
                    dest.unlink(missing_ok=True)
            resolved_pdf_dir = upload_pdf_dir
        elif pdf_dir.strip():
            resolved_pdf_dir = Path(pdf_dir.strip())
            if not resolved_pdf_dir.exists():
                raise HTTPException(status_code=400, detail=f"PDF folder not found: {resolved_pdf_dir}")
        else:
            raise HTTPException(
                status_code=400,
                detail="Production mode requires uploading PDFs/ZIPs or specifying a local Annual Reports folder.",
            )

        if reference_file and reference_file.filename:
            resolved_ref_path = job_dir / f"reference{Path(reference_file.filename).suffix}"
            resolved_ref_path.write_bytes(await reference_file.read())
        elif reference_path.strip():
            resolved_ref_path = Path(reference_path.strip())
            if not resolved_ref_path.exists():
                raise HTTPException(status_code=400, detail=f"Reference text not found: {resolved_ref_path}")
        else:
            resolved_ref_path = DEFAULT_REF_TEXT

        resolved_fin_path = None
        if financial_file and financial_file.filename:
            resolved_fin_path = job_dir / f"financial{Path(financial_file.filename).suffix}"
            resolved_fin_path.write_bytes(await financial_file.read())
        elif financial_path.strip():
            resolved_fin_path = Path(financial_path.strip())
            if not resolved_fin_path.exists():
                raise HTTPException(status_code=400, detail=f"Financial CSV/Excel not found: {resolved_fin_path}")

        if run_supervised and resolved_fin_path is None:
            raise HTTPException(
                status_code=400,
                detail="Supervised LDA requires a real Financial/R&D CSV or Excel file in Production mode.",
            )

    JOBS[job_id] = {
        "status": "running",
        "progress": 2.0,
        "message": "Queued...",
        "error": None,
        "files": {},
        "result": None,
    }

    t = threading.Thread(
        target=_execute_job,
        args=(
            job_id,
            mode,
            resolved_pdf_dir,
            out_dir,
            resolved_ref_path,
            resolved_fin_path,
            parsed_k,
            primary_k,
            run_unsupervised,
            run_supervised,
            slda_k,
            lda_iterations,
            slda_iterations,
            enable_ocr,
            workers,
        ),
        daemon=True,
    )
    t.start()
    return {"job_id": job_id}


@app.get("/api/status/{job_id}")
def job_status(job_id: str) -> Dict[str, Any]:
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    j = JOBS[job_id]
    return {
        "status": j["status"],
        "progress": j["progress"],
        "message": j["message"],
        "error": j["error"],
        "result": j["result"],
    }


@app.get("/api/download/{job_id}/{file_key}")
def download_file(job_id: str, file_key: str) -> FileResponse:
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    files = JOBS[job_id].get("files", {})
    if file_key not in files:
        raise HTTPException(status_code=404, detail=f"File '{file_key}' not available")
    path = Path(files[file_key])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Export file missing on disk")
    return FileResponse(path=str(path), filename=path.name, media_type="application/octet-stream")
