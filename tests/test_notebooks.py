"""Run notebooks top to bottom in tiny mode on the synthetic archive.

Catches notebook breakage before anything is taken to Colab. Marked ``slow``; skip
with ``pytest -m "not slow"``.
"""

from __future__ import annotations

from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


def run_notebook(name: str, timeout: int = 600) -> nbformat.NotebookNode:
    nb = nbformat.read(NOTEBOOKS / name, as_version=4)
    client = NotebookClient(nb, timeout=timeout, kernel_name="python3",
                            resources={"metadata": {"path": str(NOTEBOOKS)}})
    client.execute()   # environment variables are inherited by the kernel
    return nb


@pytest.mark.slow
def test_notebook_00_data_audit(storage: Path) -> None:
    run_notebook("00_setup_and_data_audit.ipynb")
    report = storage / "results" / "audit" / "audit_report.md"
    assert report.exists()
    text = report.read_text(encoding="utf-8")
    for heading in ("### Schema", "### Quality filtering", "### Per-pianist stats",
                    "### Duplicate summary", "### MIDI sample: distribution"):
        assert heading in text
    assert (storage / "results" / "audit" / "pianist_stats_filtered.csv").exists()


@pytest.mark.slow
def test_notebook_01_xgboost(storage: Path) -> None:
    run_notebook("01_xgboost_baseline.ipynb")
    run_dirs = sorted((storage / "results" / "xgb_baseline").iterdir())
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    for name in ("runs.csv", "summary_N3.csv", "confusion.png", "importance.png",
                 "importance_groups_N3.csv", "run_info.json", "summary.json"):
        assert (run_dir / name).exists(), name
    import pandas as pd
    runs = pd.read_csv(run_dir / "runs.csv")
    assert set(runs["split"]) == {"work", "random"} and len(runs) == 6
    work = runs[runs["split"] == "work"]
    assert work["perf_acc"].mean() > work["chance"].iloc[0]


@pytest.mark.slow
def test_notebook_02_protocol_v2(storage: Path) -> None:
    run_notebook("02_protocol_v2_classical.ipynb")
    import json
    import pandas as pd
    manifest = json.loads((storage / "splits" / "v2" / "MANIFEST.json").read_text())
    assert len(manifest["splits"]) == 9                      # 3 kinds x 3 seeds, N=3
    draws = json.loads((storage / "splits" / "v2_draws" / "MANIFEST.json").read_text())
    assert sorted(draws["splits"]) == [f"N3_work_seed{s}" for s in range(4)]
    for name in ("N3_work_seed0", "N3_work_seed2"):           # shared seeds = main splits
        assert draws["splits"][name]["sha256"] == manifest["splits"][name]["sha256"]
    run_dir = next((storage / "results" / "v2" / "baselines").iterdir())
    runs = pd.read_csv(run_dir / "runs.csv")
    assert set(runs["model"]) == {"majority", "logreg", "xgb_default", "xgb_tuned"}
    assert len(runs) == 4 * 9
    majority = runs[runs["model"] == "majority"]
    assert (majority["perf_acc"] == majority["majority_rate"]).all()
    tuned = runs[(runs["model"] == "xgb_tuned") & (runs["split"] == "work")]
    assert tuned["perf_acc"].mean() > tuned["chance"].iloc[0]
    for name in ("summary.csv", "table_N3.csv", "importance_groups.png", "splits_MANIFEST.json",
                 "run_info.json", "config.yaml", "recording_links.csv"):
        assert (run_dir / name).exists(), name
    assert len(list((run_dir / "models").glob("*.ubj"))) == 9
    assert (storage / "results" / "v2" / "xgb_search" / "best_params.yaml").exists()
    # a second run verifies the frozen splits instead of rewriting them
    run_notebook("02_protocol_v2_classical.ipynb")
    assert json.loads((storage / "splits" / "v2" / "MANIFEST.json").read_text()) == manifest
    assert json.loads((storage / "splits" / "v2_draws" / "MANIFEST.json").read_text()) == draws


@pytest.mark.slow
def test_notebooks_02_to_05_final_phase(storage: Path) -> None:
    import pandas as pd
    v2 = storage / "results" / "v2"
    run_notebook("02_protocol_v2_classical.ipynb")

    run_notebook("03_sequence_models.ipynb")
    seq = v2 / "sequence"
    summary = next((v2 / "sequence_summary").iterdir())
    runs = pd.read_csv(summary / "runs.csv")
    assert set(runs["model"]) == {"transformer", "cnn", "transformer_timing_only", "lstm"}
    assert len(runs) == 4 * 3
    for name in ("table_N3.csv", "per_pianist_f1.csv", "training_curves.png", "run_info.json"):
        assert (summary / name).exists(), name
    # test metrics only for the runs picked on validation (transformer: 2 lrs, 3 seeds)
    assert len(list((seq / "transformer" / "N3_work").glob("lr*_seed0"))) == 2
    assert len(list((seq / "transformer" / "N3_work").glob("*/test_metrics.json"))) == 3
    # a rerun skips finished runs and gives the same table
    run_notebook("03_sequence_models.ipynb")
    again = sorted((v2 / "sequence_summary").iterdir())[-1]
    pd.testing.assert_frame_equal(pd.read_csv(again / "runs.csv"), runs)

    run_notebook("04_ablations.ipynb")
    abl = next((v2 / "ablations").iterdir())
    runs = pd.read_csv(abl / "runs.csv")
    assert len(runs) == 8 * 2 * 3 and set(runs["split"]) == {"work", "album"}
    assert (runs.groupby("feature_set")["n_features"].first()["content_only"]) == 6
    for name in ("table_N3.csv", "drop_N3.csv", "per_pianist_f1_N3.csv", "per_pianist_f1.png",
                 "draws_summary.csv", "draws.png", "run_info.json"):
        assert (abl / name).exists(), name
    draws = pd.read_csv(abl / "draws.csv")
    assert sorted(draws["seed"]) == [0, 1, 2, 3] and draws["main_split"].sum() == 3
    # seed 0 of the draws is the main work split, so the tuned full model gives the same result
    main = runs.query("feature_set == 'full' and split == 'work' and seed == 0")["perf_acc"].item()
    assert draws.query("seed == 0")["perf_acc"].item() == pytest.approx(main)

    run_notebook("05_analyses.ipynb")
    out = next((v2 / "analyses").iterdir())
    for name in ("final_table.csv", "final_table.md", "album_effect.csv", "album_shared_share.csv",
                 "accuracy_by_album_decade.csv", "accuracy_by_album_decade.png",
                 "recording_sensitivity_groups.csv", "recording_sensitivity.png", "pianist_profile.csv",
                 "permutation_importance_groups.csv", "permutation_importance.png",
                 "shap_groups_by_pianist.csv", "shap_groups.png", "run_info.json"):
        assert (out / name).exists(), name
    final = pd.read_csv(out / "final_table.csv")
    assert {"xgb_tuned", "transformer", "majority"} <= set(final["model"])
    share = pd.read_csv(out / "album_shared_share.csv", index_col=0)
    assert (share["album"] == 0).all()          # album-disjoint split shares no album group


@pytest.mark.slow
def test_notebook_06_ta_feedback(storage: Path) -> None:
    import pandas as pd
    v2 = storage / "results" / "v2"
    run_notebook("02_protocol_v2_classical.ipynb")
    run_notebook("03_sequence_models.ipynb")
    run_notebook("06_ta_feedback.ipynb")
    out = next((v2 / "ta_feedback").iterdir())
    for name in ("feature_summary.csv", "class_counts.csv", "feature_separation.csv",
                 "feature_separation.png", "feature_means_by_pianist.csv", "feature_boxplots.png",
                 "feature_histograms.png", "feature_correlation.png", "lstm_grid_val.csv",
                 "lstm_loss_curves.png", "lstm_loss_analysis.csv", "lstm_tuned_vs_models.csv",
                 "run_info.json"):
        assert (out / name).exists(), name
    assert len(pd.read_csv(out / "lstm_grid_val.csv")) == 4          # tiny grid: 2 x 2
    assert len(pd.read_csv(out / "lstm_tuned_runs.csv")) == 3          # 3 seeds, tested once
    # notebook 05 reads only results/v2/sequence, which the tuning runs do not touch
    assert not list((v2 / "sequence").glob("h*"))
