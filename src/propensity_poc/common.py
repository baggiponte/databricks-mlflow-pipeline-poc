"""Shared helpers: CLI args, Spark/dbutils access, MLflow setup and run tagging."""

from __future__ import annotations

import argparse
import os

import mlflow

from propensity_poc.config import ExperimentConfig

EMB_DIM = 64
N_FLAGS = 10
MACRO = [f"macro_{i}" for i in range(8)]
SUB = [f"sub_{i}" for i in range(6)]
TARGETS = {"macro": MACRO, "sub": SUB}
FEATURE_COLS = (
    [f"emb_{i}" for i in range(EMB_DIM)]
    + ["month_sin", "month_cos"]
    + [f"owns_p{i}" for i in range(N_FLAGS)]
)


def parse_args(extra: list[tuple[str, dict]] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    for name in [
        "--catalog",
        "--schema",
        "--experiment",
        "--job-id",
        "--job-run-id",
        "--task-key",
    ]:
        p.add_argument(name, required=True)
    p.add_argument(
        "--config", required=True, help="experiment YAML (see configs/experiments/)"
    )
    p.add_argument(
        "--overrides", default="", help='e.g. "--model.lr 3e-4 --train.epochs 5"'
    )
    p.add_argument("--git-commit", default="unknown")
    p.add_argument("--parent-run-id", default=None)
    for name, kw in extra or []:
        p.add_argument(name, **kw)
    args, _ = p.parse_known_args()
    args.fq = lambda t: f"{args.catalog}.{args.schema}.{t}"
    args.cfg = ExperimentConfig.load(args.config, args.overrides)
    print(
        f"[config] {args.config} overrides={args.overrides!r}\n{args.cfg.model_dump_json(indent=2)}"
    )
    return args


def spark_session():
    from pyspark.sql import SparkSession

    return SparkSession.builder.getOrCreate()


def dbutils():
    from databricks.sdk.runtime import dbutils as _dbutils

    return _dbutils


def _patch_mlflow_tmp_dir() -> None:
    """Serverless: mlflow sometimes picks /tmp/repl_tmp_data/<repl> which is not writable -> log_model fails."""
    import mlflow.utils.file_utils as fu

    original = fu._get_tmp_dir

    def safe_tmp_dir():
        d = original()
        try:
            if d:
                os.makedirs(d, exist_ok=True)
            return d
        except OSError:
            return None

    fu._get_tmp_dir = safe_tmp_dir


def setup_mlflow(args) -> None:
    # Export spans synchronously: with async export the job process can exit before traces are uploaded.
    os.environ["MLFLOW_ENABLE_ASYNC_TRACE_LOGGING"] = "false"
    _patch_mlflow_tmp_dir()
    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment(args.experiment)
    # System metrics sampled every 5s (psutil is preinstalled on serverless env 6).
    os.environ.setdefault("MLFLOW_SYSTEM_METRICS_SAMPLING_INTERVAL", "5")


def run_tags(args, **extra) -> dict:
    tags = {
        "job_id": args.job_id,
        "job_run_id": args.job_run_id,
        "task_key": args.task_key,
        "mlflow.source.git.commit": args.git_commit,
        "git_commit": args.git_commit,
        "pipeline": "propensity_poc",
        "experiment_config": args.cfg.name,
        "config_path": args.config,
        "config_overrides": args.overrides,
    }
    tags.update({k: str(v) for k, v in extra.items()})
    return tags


def log_config(args) -> None:
    """Resolved config (YAML + overrides) as artifact and flattened params, e.g. `train.epochs`."""
    mlflow.log_dict(args.cfg.model_dump(), "config.yaml")
    mlflow.log_params(args.cfg.flat())


def delta_version(spark, table: str) -> int:
    return int(spark.sql(f"DESCRIBE HISTORY {table} LIMIT 1").collect()[0]["version"])


def log_delta_input(spark, table: str, context: str) -> None:
    """Dataset lineage: register the Delta table (name + version) as a run input."""
    version = delta_version(spark, table)
    try:
        ds = mlflow.data.load_delta(
            table_name=table, version=version, name=table.split(".")[-1]
        )
        mlflow.log_input(ds, context=context)
    except Exception as e:  # keep the pipeline running even if lineage capture fails
        print(f"[lineage] load_delta failed for {table}: {e!r}")
    mlflow.set_tag(f"input.{context}", f"{table}@v{version}")
