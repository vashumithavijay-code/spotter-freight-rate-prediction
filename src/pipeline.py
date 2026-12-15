"""Single reproducible end-to-end training, evaluation, and prediction pipeline."""

from __future__ import annotations

import argparse
import subprocess
import sys

from src.model_experiments import run_benchmark
from src.predict import run_prediction
from src.train import train_and_evaluate
from src.utils import get_project_root, load_config, resolve_path, setup_logger


logger = setup_logger("pipeline")


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end Spotter freight rate ML pipeline.")
    parser.add_argument("--skip-benchmark", action="store_true", help="Skip multi-model benchmark suite.")
    parser.add_argument("--run-scorer", action="store_true", help="Run official score.py after predicting.")
    args = parser.parse_args()

    cfg = load_config()
    if not args.skip_benchmark:
        logger.info("Phase 4: Running multi-model chronological benchmark...")
        bench = run_benchmark(cfg)
        import json
        bench_path = resolve_path(cfg["paths"]["benchmark_results"])
        bench_path.parent.mkdir(parents=True, exist_ok=True)
        with bench_path.open("w", encoding="utf-8") as fh:
            json.dump(bench, fh, indent=2)

    logger.info("Phase 5-7: Training, validating, and serializing final model...")
    train_and_evaluate(cfg)

    logger.info("Phase 7-8: Generating validation and December chart predictions...")
    val_df, dec_df = run_prediction(cfg)
    logger.info(
        "Generated predictions: validation=%d rows (mean=$%.2f), december=%d rows (mean=$%.2f)",
        len(val_df),
        val_df["predicted_rate"].mean(),
        len(dec_df),
        dec_df["predicted_rate"].mean(),
    )

    if args.run_scorer:
        root = get_project_root()
        cmd = [
            sys.executable,
            str(root / "score.py"),
            "--predictions",
            str(resolve_path(cfg["paths"]["validation_predictions"])),
            "--december-predictions",
            str(resolve_path(cfg["paths"]["december_inputs"])),
            "--output-dir",
            str(resolve_path(cfg["paths"]["scorer_results_dir"])),
        ]
        logger.info("Phase 9: Running official scorer: %s", " ".join(cmd))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
