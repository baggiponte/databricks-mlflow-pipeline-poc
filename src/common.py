"""Shared helpers: CLI args, Spark/dbutils access, MLflow setup and run tagging."""

from __future__ import annotations

import argparse
import os

import mlflow

EMB_DIM = 64
N_FLAGS = 10
MACRO = [f"macro_{i}" for i in range(8)]
SUB = [f"sub_{i}" for i in range(6)]
TARGETS = {"macro": MACRO, "sub": SUB}
FEATURE_COLS = [f"emb_{i}" for i in range(EMB_DIM)] + ["month_sin", "month_cos"] + [
    f"owns_p{i}" for i in range(N_FLAGS)
]


def parse_args(extra: list[tuple[str, dict]] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    for name in ["--catalog", "--schema", "--experiment", "--job-id", "--job-run-id", "--task-key"]:
        p.add_argument(name, required=True)
    p.add_argument("--git-commit", default="unknown")
    p.add_argument("--parent-run-id", default=None)
    for name, kw in extra or []:
        p.add_argument(name, **kw)
    args, _ = p.parse_known_args()
    args.fq = lambda t: f"{args.catalog}.{args.schema}.{t}"
    return args


def spark_session():
    from pyspark.sql import SparkSession

    return SparkSession.builder.getOrCreate()


def dbutils():
    from databricks.sdk.runtime import dbutils as _dbutils

    return _dbutils


def setup_mlflow(args) -> None:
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
    }
    tags.update({k: str(v) for k, v in extra.items()})
    return tags


def delta_version(spark, table: str) -> int:
    return int(spark.sql(f"DESCRIBE HISTORY {table} LIMIT 1").collect()[0]["version"])


def log_delta_input(spark, table: str, context: str) -> None:
    """Dataset lineage: register the Delta table (name + version) as a run input."""
    version = delta_version(spark, table)
    try:
        ds = mlflow.data.load_delta(table_name=table, version=version, name=table.split(".")[-1])
        mlflow.log_input(ds, context=context)
    except Exception as e:  # keep the pipeline running even if lineage capture fails
        print(f"[lineage] load_delta failed for {table}: {e!r}")
    mlflow.set_tag(f"input.{context}", f"{table}@v{version}")
