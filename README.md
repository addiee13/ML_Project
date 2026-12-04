# ML Course Projects: Spam Detection & Dry Bean Clustering

**Authors:** Adam Dalwai, Mahean Araf Seam, Ayushman Baliarsingh  
*All credit for this project goes to Adam Dalwai, Mahean Araf Seam, and Ayushman Baliarsingh.*

Course project repository covering two end-to-end machine learning pipelines:

1. **Project 1 — Spam Email Detection (Supervised):** Combines `spam_train1.csv` and `spam_train2.csv`, repairs fragmented SMS rows, removes 103 duplicate messages, and benchmarks 9 classifiers under 5-fold stratified cross-validation with fold-isolated TF-IDF features. A Platt-calibrated Linear SVM ($C=2.0$) is selected for probability threshold tuning ($\tau=0.50$ default; $\tau=0.70$ for low Ham FPR) and generates predictions on 6,447 test messages.
2. **Project 2 — Dry Bean Clustering (Unsupervised):** Clusters 13,611 dry bean samples across 16 geometric features ($k=7$) with the ground-truth `Class` column strictly excluded. Compares K-Means and Gaussian Mixture Models on 16D standardized features vs. 4D PCA features (95.02% cumulative variance), selecting K-Means on 4D PCA based on internal validation metrics and multi-seed stability (mean ARI 0.9978).

## Requirements & Setup

- **Python:** 3.10+ (tested on Python 3.13.2)
- **Dependencies:** Pinned in `requirements.txt` (`numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `openpyxl`, `python-pptx`, `reportlab`)

```bash
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing Results

Run the full pipeline from the repository root:

```bash
python3 src/run_all.py
```

All stochastic operations (stratified CV splits, TF-IDF/estimator initialization, PCA, K-Means, and GMM) are pinned to `random_state=42`. Full execution takes ~45 seconds.

To recompile the LaTeX report (`docs/report.tex` $\rightarrow$ `docs/report.pdf` and `report.pdf`):

```bash
cd docs && pdflatex -interaction=nonstopmode report.tex && pdflatex -interaction=nonstopmode report.tex && cp report.pdf ../report.pdf
```

## Repository Structure

```text
├── datasets/                  # Raw training, test, and dry bean datasets
├── src/
│   ├── run_all.py             # Master end-to-end execution script
│   ├── spam_detection/        # Project 1 preprocessing, CV, calibration, error analysis
│   └── dry_bean/              # Project 2 scaling, PCA, clustering, profiling
├── outputs/
│   ├── figures/               # Diagnostic plots (ROC/PR, confusion matrix, PCA, clusters)
│   └── tables/                # Verified CSV/JSON metrics, tradeoffs, error cases, profiles
├── docs/
│   ├── report.tex             # LaTeX source for the 5-page project report
│   ├── report.pdf             # Compiled project report
│   └── report.md              # Markdown version of the project report
├── report.pdf                 # Top-level copy of the compiled report (<= 6 pages)
├── Dalwai_Spam.txt            # Final test predictions (6,447 lines, 0/1, no header)
├── Dalwai_DryBeanClusters.csv # Final cluster assignments (13,611 rows, sample_id,Class_id)
├── presentation_slides.pdf    # 5-minute presentation slides (PDF)
└── presentation_slides.pptx   # 5-minute presentation slides (PowerPoint)
```

## Expected Outputs

| Deliverable | Format & Verification |
|---|---|
| `Dalwai_Spam.txt` | 6,447 lines, no header, binary `{0, 1}` (79.17% Ham / 20.83% Spam) |
| `Dalwai_DryBeanClusters.csv` | 13,612 lines (`sample_id,Class_id`, IDs `1..13611`, clusters `0..6`) |
| `report.pdf` / `docs/report.pdf` | Academic report, $\le 6$ pages |
| `outputs/tables/` & `outputs/figures/` | All CV metrics, threshold tables, error analysis, PCA, and cluster plots |
