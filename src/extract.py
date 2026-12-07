"""PDF text extraction with multiprocessing, OCR fallback, and checkpointing."""

from __future__ import annotations

import json
import os
import re
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd
import pymupdf

CIN_PATTERN = re.compile(r"\b([LU]\d{5}[A-Z]{2}\d{4}[A-Z]{3}\d{6})\b", re.IGNORECASE)
YEAR_PATTERN = re.compile(r"(19\d{2}|20\d{2})")


@dataclass
class ExtractedDocument:
    doc_id: str
    rel_path: str
    file_name: str
    cin: str
    company_name: str
    year: Optional[int]
    page_count: int
    total_word_count: int
    char_count: int
    used_ocr: bool
    status: str
    error: str
    text: str


def parse_metadata_from_path(pdf_path: Path, root_dir: Path) -> Tuple[str, str, Optional[int]]:
    """Infer (cin, company_name, year) from filename and parent directory."""
    rel = pdf_path.relative_to(root_dir)
    stem = pdf_path.stem

    cin_match = CIN_PATTERN.search(str(rel))
    cin = cin_match.group(1).upper() if cin_match else ""

    years = YEAR_PATTERN.findall(stem)
    if not years and len(rel.parts) > 1:
        years = YEAR_PATTERN.findall(str(rel.parent))
    year = int(years[-1]) if years else None

    # Build clean company name from stem (removing CIN and year) or parent folder
    name_part = stem
    if cin:
        name_part = re.sub(re.escape(cin), "", name_part, flags=re.IGNORECASE)
    if year is not None:
        name_part = re.sub(rf"\b{year}\b|_{year}|-{year}", "", name_part)
    name_part = re.sub(r"[_\-]+", " ", name_part).strip()

    if not name_part and len(rel.parts) > 1:
        name_part = re.sub(r"[_\-]+", " ", rel.parent.name).strip()
    if not name_part:
        name_part = stem

    company_name = " ".join(w.capitalize() for w in name_part.split())
    return cin, company_name, year


def _tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def extract_single_pdf(
    pdf_path_str: str,
    root_dir_str: str,
    enable_ocr: bool = False,
    min_chars_per_page: int = 80,
) -> ExtractedDocument:
    """Extract text from a single PDF with optional OCR fallback for scanned pages."""
    pdf_path = Path(pdf_path_str)
    root_dir = Path(root_dir_str)
    rel_path = str(pdf_path.relative_to(root_dir)).replace("\\", "/")
    cin, company_name, year = parse_metadata_from_path(pdf_path, root_dir)
    doc_id = rel_path

    try:
        doc = pymupdf.open(pdf_path_str)
        page_count = len(doc)
        texts: List[str] = []
        used_ocr = False

        ocr_ready = enable_ocr and _tesseract_available()
        if ocr_ready:
            import pytesseract
            from PIL import Image
            import io

        for page in doc:
            page_text = page.get_text("text") or ""
            if ocr_ready and len(page_text.strip()) < min_chars_per_page:
                pix = page.get_pixmap(dpi=200)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                ocr_text = pytesseract.image_to_string(img)
                if len(ocr_text.strip()) > len(page_text.strip()):
                    page_text = ocr_text
                    used_ocr = True
            texts.append(page_text)

        doc.close()
        full_text = "\n".join(texts).strip()
        word_count = len(full_text.split())
        status = "ok" if word_count > 0 else "empty"
        return ExtractedDocument(
            doc_id=doc_id,
            rel_path=rel_path,
            file_name=pdf_path.name,
            cin=cin,
            company_name=company_name,
            year=year,
            page_count=page_count,
            total_word_count=word_count,
            char_count=len(full_text),
            used_ocr=used_ocr,
            status=status,
            error="",
            text=full_text,
        )
    except Exception as exc:
        return ExtractedDocument(
            doc_id=doc_id,
            rel_path=rel_path,
            file_name=pdf_path.name,
            cin=cin,
            company_name=company_name,
            year=year,
            page_count=0,
            total_word_count=0,
            char_count=0,
            used_ocr=False,
            status="error",
            error=str(exc),
            text="",
        )


def discover_pdfs(input_dir: Path) -> List[Path]:
    """Recursively find all PDF files sorted deterministically."""
    return sorted(input_dir.rglob("*.pdf"))


def load_checkpoint(checkpoint_path: Path) -> Dict[str, dict]:
    """Load already-extracted documents from JSONL checkpoint."""
    records: Dict[str, dict] = {}
    if not checkpoint_path.exists():
        return records
    with checkpoint_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                records[rec["rel_path"]] = rec
            except json.JSONDecodeError:
                continue
    return records


def extract_corpus(
    input_dir: Path,
    cache_dir: Path,
    enable_ocr: bool = False,
    workers: int = 1,
    checkpoint_every: int = 25,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> pd.DataFrame:
    """Extract all PDFs in input_dir with checkpoint/resume support.

    Returns a DataFrame with one row per PDF including `text` and metadata.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = cache_dir / "extracted_checkpoint.jsonl"
    existing = load_checkpoint(checkpoint_path)

    pdfs = discover_pdfs(input_dir)
    total = len(pdfs)
    if total == 0:
        raise FileNotFoundError(f"No PDF files found in {input_dir}")

    todo: List[Path] = []
    for p in pdfs:
        rel = str(p.relative_to(input_dir)).replace("\\", "/")
        if rel not in existing or existing[rel].get("status") == "error":
            todo.append(p)

    done_count = total - len(todo)
    if progress_callback and done_count > 0:
        progress_callback(done_count, total, f"Resumed {done_count}/{total} cached PDFs")

    if todo:
        buffer: List[dict] = []
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futures = {
                    ex.submit(extract_single_pdf, str(p), str(input_dir), enable_ocr): p
                    for p in todo
                }
                for fut in as_completed(futures):
                    rec = asdict(fut.result())
                    existing[rec["rel_path"]] = rec
                    buffer.append(rec)
                    done_count += 1
                    if len(buffer) >= checkpoint_every:
                        _append_checkpoint(checkpoint_path, buffer)
                        buffer.clear()
                    if progress_callback:
                        progress_callback(done_count, total, f"Extracted {rec['file_name']}")
        else:
            for p in todo:
                rec = asdict(extract_single_pdf(str(p), str(input_dir), enable_ocr))
                existing[rec["rel_path"]] = rec
                buffer.append(rec)
                done_count += 1
                if len(buffer) >= checkpoint_every:
                    _append_checkpoint(checkpoint_path, buffer)
                    buffer.clear()
                if progress_callback:
                    progress_callback(done_count, total, f"Extracted {rec['file_name']}")

        if buffer:
            _append_checkpoint(checkpoint_path, buffer)

    rows = [existing[str(p.relative_to(input_dir)).replace("\\", "/")] for p in pdfs]
    df = pd.DataFrame(rows)
    parquet_path = cache_dir / "extracted_corpus.parquet"
    df.to_parquet(parquet_path, index=False)
    return df


def _append_checkpoint(checkpoint_path: Path, records: List[dict]) -> None:
    with checkpoint_path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
