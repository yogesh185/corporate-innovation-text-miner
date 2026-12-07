"""Command-line runner for large-scale batch processing (e.g., 75,000 PDFs)."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.pipeline import run_full_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Innovation Text Mining Pipeline (LDA & sLDA)")
    parser.add_argument("--pdf-dir", type=Path, required=True, help="Root folder containing annual report PDFs")
    parser.add_argument("--output-dir", type=Path, default=Path("output"), help="Folder for outputs and cache")
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("reference_texts/default_innovation_baseline.txt"),
        help="Path to Managing Innovation reference .txt or .pdf",
    )
    parser.add_argument("--financial-csv", type=Path, default=None, help="Optional CSV/Excel with CIN, Year, R&D, Sales")
    parser.add_argument("--k-list", type=int, nargs="+", default=[15, 40], help="Topic counts K for Unsupervised LDA")
    parser.add_argument("--primary-k", type=int, default=40, help="Primary K for main score columns")
    parser.add_argument("--no-unsupervised", action="store_true", help="Skip Unsupervised LDA")
    parser.add_argument("--supervised", action="store_true", help="Run Supervised LDA (requires financial CSV)")
    parser.add_argument("--slda-k", type=int, default=100, help="Topic count K for Supervised LDA")
    parser.add_argument("--lda-iter", type=int, default=300, help="Unsupervised LDA iterations")
    parser.add_argument("--slda-iter", type=int, default=100, help="Supervised sLDA iterations")
    parser.add_argument("--ocr", action="store_true", help="Enable OCR fallback for scanned PDFs")
    parser.add_argument("--workers", type=int, default=4, help="Parallel workers for PDF extraction")
    args = parser.parse_args()

    res = run_full_pipeline(
        pdf_dir=args.pdf_dir,
        output_dir=args.output_dir,
        reference_path=args.reference,
        k_list=args.k_list,
        primary_k=args.primary_k,
        financial_csv=args.financial_csv,
        run_unsupervised=not args.no_unsupervised,
        run_supervised=args.supervised,
        slda_k=args.slda_k,
        lda_iterations=args.lda_iter,
        slda_iterations=args.slda_iter,
        enable_ocr=args.ocr,
        workers=args.workers,
        progress_callback=lambda msg, frac: print(f"[{int(frac * 100):3d}%] {msg}"),
    )
    print(f"\nSaved panel CSV:   {res['csv_path']}")
    print(f"Saved panel Excel: {res['xlsx_path']}")


if __name__ == "__main__":
    main()
