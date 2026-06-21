$ErrorActionPreference = "Stop"

python scripts/01_check_data.py
python scripts/02_prepare_clean_data.py
python scripts/03_qc_pca_umap.py
python scripts/04_compute_pathway_scores.py
python scripts/05_run_unified_nested_benchmark.py --data-dir data_processed --output-dir results/benchmark_reproduced --mode full
python scripts/06_run_graphmlp_diagnostics.py --data-dir data_processed --output-dir results/graphmlp_reproduced --device auto --random-state 20260619
python scripts/07_plot_graphmlp_results.py --results-dir results/graphmlp_reproduced --output-dir figures/reproduced
python -m unittest discover -s tests -v

