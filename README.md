# Corporate Innovation Text Miner (LDA & sLDA)

A local web application and batch CLI tool for measuring firm-level corporate innovation from annual report PDFs, built for PhD research on Indian listed firms.

It implements both methodologies from your reference papers:
1. **Unsupervised LDA** (Topic Distribution & Topic Weight KL-Divergence): Nousiainen et al. (2024), *Accounting & Finance* (`doi:10.1111/acfi.13245`)
2. **Supervised LDA (sLDA)** (trained on R&D intensity with Permutation Feature Importance): Stein et al. (2026), *Technovation* (`doi:10.1016/j.technovation.2025.103440`)

---

## What Was Developed

| File / Folder | Purpose |
|---|---|
| `server.py` | FastAPI backend (`http://127.0.0.1:8000`) supporting multi-PDF/ZIP upload, local folder scanning, live progress, and direct CSV/Excel/ZIP exports. |
| `static/index.html` & `static/app.js` | Multi-page animated ECharts dashboard (Upload & Configure, Research Dashboard, Research Guide) with Light/Dark mode and blocking loading modal. |
| `run_cli.py` | Command-line batch runner for large datasets (~75,000 PDFs) on a laptop or lab server. |
| `src/extract.py` | Fast `pymupdf` PDF text extraction with multiprocessing, optional Tesseract OCR fallback for scanned reports, and incremental checkpoint/resume (`cache/`). |
| `src/preprocess.py` | Lowercasing, number/stopword removal, Porter stemming, concerned-company name masking, and vocabulary pruning (top 100k words, excluding $>90\%$ or $<4$ docs). |
| `src/models.py` | `tomotopy` Unsupervised LDA (Topic Distribution + Topic Weight KL divergence) and Supervised sLDA (group-wise train/test split, MAE rank evaluation, PFI). |
| `src/pipeline.py` | End-to-end orchestration, CIN / Company+Year financial CSV merging, and `.csv` / `.xlsx` export. |
| `setup.py` / `setup_env.bat` | One-command setup scripts that create `.venv` and install all dependencies. |
| `run_app.bat` | One-click Windows launcher for the web app. |
| `reference_texts/` | Includes `default_innovation_baseline.txt` for testing (replace/upload *Managing Innovation* by Tidd et al., 2005 for final runs). |
| `templates/` | Includes `financial_data_template.csv` showing the expected R&D / sales / CIN format. |
| `sample_data/` | 9 sample annual reports (`ABB_INDIA` 1997–2000 and `TATA_ELXSI` 1997–2001) for pilot testing. |

---

## Easy 1-Command Setup (On Her MANIT Laptop)

**Prerequisites**: Windows/Mac/Linux with **Python 3.10+** installed (on Windows, check **"Add Python to PATH"** during Python installation).

1. Unzip the shared folder (e.g., to `D:\Innovation_Text_Miner\`).
2. Open PowerShell / Terminal inside that folder and run **one command**:
   ```powershell
   python setup.py --launch
   ```
   *(This creates `.venv`, installs all packages from `requirements.txt`, and opens the web dashboard in her browser at `http://127.0.0.1:8000`. On Windows, she can also just double-click `setup_env.bat` once, and then double-click `run_app.bat` anytime after that.)*

---

## How to Use

### Option A: Web Dashboard (Recommended for Exploration & Testing)
1. Double-click `run_app.bat` (or run `python setup.py --launch`).
2. In the left sidebar:
   - **Annual Reports Folder**: Enter the path to her annual reports folder (subfolders per company are supported, e.g. `D:\PhD_Data\Annual_Reports\`).
   - **Reference Textbook**: Upload or point to her `.txt` or `.pdf` copy of *Managing Innovation* (Tidd et al., 2005).
   - **Financial / R&D Data**: Upload or point to her CMIE Prowess / Capitaline / Refinitiv CSV or Excel file (`CIN`, `Company_Name`, `Year`, `R&D_Expenses`, `Total_Sales`, `Industry`).
   - Choose topic counts ($K$) for **Unsupervised LDA** and optionally enable **Supervised LDA (sLDA)**.
3. Click **Start Analysis**, wait for the circular progress modal to complete, inspect the interactive charts, and download `innovation_panel_output.csv`, `innovation_panel_output.xlsx`, `document_topic_distribution.csv`, `topic_word_distribution.csv`, or `all_outputs_bundle.zip`.

### Option B: Command Line (Recommended for 75,000 PDFs Overnight)
```powershell
.venv\Scripts\python.exe run_cli.py ^
  --pdf-dir "D:\PhD_Data\Annual_Reports" ^
  --output-dir "D:\PhD_Data\Results" ^
  --reference "D:\PhD_Data\Managing_Innovation_Tidd_2005.pdf" ^
  --financial-csv "D:\PhD_Data\prowess_rd_panel.csv" ^
  --k-list 15 20 40 60 80 ^
  --primary-k 40 ^
  --supervised ^
  --slda-k 100 ^
  --workers 4
```
- **Pause & Resume**: Extracted text is cached in `<output-dir>/cache/extracted_checkpoint.jsonl`. If the laptop restarts or sleeps, re-running the same command resumes from where it stopped.
- **Scanned PDFs**: Add `--ocr` if older reports are image-only scans (requires [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) installed and on `PATH`).

---

## Output Columns

| Column | Description |
|---|---|
| `CIN` | Corporate Identification Number (parsed from filename or merged from financial CSV) |
| `Company_Name` | Firm name |
| `Year` | Reporting year |
| `Total_Word_Count` | Extracted raw word count of the annual report |
| `Raw_KL_Divergence` | KL divergence between report topic distribution and reference text (lower = closer to innovation benchmark) |
| `Text_Innovation_Score` | Inverted and standardized z-score of KL divergence (higher = more innovative) |
| `Innovation_Percentile` | Within-year percentile rank (0–100) |
| `Topic_Weight_Score` | Document loading on the single lowest-KL "innovation topic" (Bellstam et al., 2021) |
| `sLDA_Score` | Standardized out-of-sample Supervised LDA score trained on R&D intensity (Stein et al., 2026) |
| `sLDA_Percentile` | Within-year percentile rank of `sLDA_Score` |
