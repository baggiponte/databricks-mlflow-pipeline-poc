"""Step 1: build synthetic monthly customer snapshots and split by month cohort into Delta tables."""

import math
import inspect
import os
import sys

# serverless runs scripts via exec(): __file__ is undefined, the code object's filename is not
sys.path.insert(0, os.path.dirname(inspect.currentframe().f_code.co_filename))

import mlflow
import numpy as np
import pandas as pd

from common import (
    EMB_DIM,
    MACRO,
    N_FLAGS,
    SUB,
    dbutils,
    log_config,
    log_delta_input,
    parse_args,
    run_tags,
    setup_mlflow,
    spark_session,
)

MONTHS = pd.period_range(
    "2025-01", "2025-09", freq="M"
)  # 01-06 train, 07 val, 08 test, 09 scoring
SPLITS = {
    "train": MONTHS[:6],
    "validation": MONTHS[6:7],
    "test": MONTHS[7:8],
    "scoring": MONTHS[8:9],
}


def month_encoding_naive(df: pd.DataFrame) -> pd.DataFrame:
    """Deliberately slow: row-by-row iterrows (the bottleneck the agent should find)."""
    df["month_sin"], df["month_cos"] = 0.0, 0.0
    for idx, row in df.iterrows():
        m = int(row["month_num"])
        df.loc[idx, "month_sin"] = math.sin(2 * math.pi * m / 12)
        df.loc[idx, "month_cos"] = math.cos(2 * math.pi * m / 12)
    return df


def month_encoding_vectorized(df: pd.DataFrame) -> pd.DataFrame:
    df["month_sin"] = np.sin(2 * np.pi * df["month_num"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month_num"] / 12)
    return df


def generate(rng: np.random.Generator, n_customers: int) -> pd.DataFrame:
    base_emb = rng.normal(size=(n_customers, EMB_DIM)).astype("float32")
    w_flags = rng.normal(size=(EMB_DIM, N_FLAGS)) / math.sqrt(EMB_DIM)
    w_macro = rng.normal(size=(EMB_DIM + N_FLAGS, len(MACRO))) * 0.6
    w_sub = rng.normal(size=(EMB_DIM + N_FLAGS, len(SUB))) * 0.6
    bias_macro = np.linspace(-2.5, -4.5, len(MACRO))  # imbalanced, rare positives
    bias_sub = np.linspace(-3.5, -5.0, len(SUB))
    frames = []
    for i, month in enumerate(MONTHS):
        emb = base_emb + 0.3 * rng.normal(size=base_emb.shape).astype("float32") * (
            1 + i / 10
        )
        flags = (emb @ w_flags + rng.normal(size=(n_customers, N_FLAGS)) > 0.8).astype(
            "int8"
        )
        x = np.hstack([emb, flags]) / math.sqrt(EMB_DIM / 8)
        season = 0.5 * math.sin(2 * math.pi * month.month / 12)
        y_macro = rng.random((n_customers, len(MACRO))) < 1 / (
            1 + np.exp(-(x @ w_macro + bias_macro + season))
        )
        y_sub = rng.random((n_customers, len(SUB))) < 1 / (
            1 + np.exp(-(x @ w_sub + bias_sub - season))
        )
        df = pd.DataFrame(emb, columns=[f"emb_{j}" for j in range(EMB_DIM)])
        df.insert(0, "customer_id", np.arange(n_customers, dtype="int64"))
        df.insert(1, "snapshot_month", str(month))
        df.insert(2, "month_num", month.month)
        for j in range(N_FLAGS):
            df[f"owns_p{j}"] = flags[:, j]
        for j, c in enumerate(MACRO):
            df[c] = y_macro[:, j].astype("int8")
        for j, c in enumerate(SUB):
            df[c] = y_sub[:, j].astype("int8")
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def main():
    args = parse_args()
    cfg = args.cfg.data
    slow = cfg.slow_features
    setup_mlflow(args)
    spark = spark_session()

    # Parent run groups every MLflow run of this job run (DAG view in the MLflow UI).
    with mlflow.start_run(
        run_name=f"pipeline-{args.job_run_id}", tags=run_tags(args, level="pipeline")
    ) as parent:
        parent_run_id = parent.info.run_id
        log_config(args)

    with mlflow.start_run(
        run_name=f"build_dataset-{args.job_run_id}",
        parent_run_id=parent_run_id,
        tags=run_tags(args, level="task"),
        log_system_metrics=True,
    ):
        log_config(args)
        mlflow.log_params(
            {"n_months": len(MONTHS), "emb_dim": EMB_DIM, "n_flags": N_FLAGS}
        )
        with mlflow.start_span("build_dataset") as root:
            root.set_attributes(
                {"job_run_id": args.job_run_id, "task_key": args.task_key}
            )
            with mlflow.start_span("generate_synthetic_snapshots"):
                df = generate(np.random.default_rng(cfg.seed), cfg.n_customers)
            with mlflow.start_span(
                "month_encoding", attributes={"naive": slow, "rows": len(df)}
            ):
                df = month_encoding_naive(df) if slow else month_encoding_vectorized(df)
            for split, months in SPLITS.items():
                table = args.fq(f"features_{split}")
                with mlflow.start_span(
                    f"write_delta.{split}", attributes={"table": table}
                ) as s:
                    part = df[df["snapshot_month"].isin([str(m) for m in months])]
                    spark.createDataFrame(part).write.mode("overwrite").option(
                        "overwriteSchema", "true"
                    ).saveAsTable(table)
                    s.set_attribute("rows", len(part))
                    mlflow.log_metric(f"rows_{split}", len(part))
            with mlflow.start_span("log_lineage"):
                for split in SPLITS:
                    log_delta_input(spark, args.fq(f"features_{split}"), context=split)
            prevalence = df[
                df["snapshot_month"].isin([str(m) for m in SPLITS["train"]])
            ][MACRO + SUB].mean()
            mlflow.log_dict(prevalence.round(4).to_dict(), "train_prevalence.json")

    dbutils().jobs.taskValues.set(key="parent_run_id", value=parent_run_id)
    print(f"parent_run_id={parent_run_id}")


if __name__ == "__main__":
    main()
