"""Step 3: load BOTH models by explicit MLflow run id (from upstream task values) and score a monthly table."""

import inspect
import os
import sys

# serverless runs scripts via exec(): __file__ is undefined, the code object's filename is not
sys.path.insert(0, os.path.dirname(inspect.currentframe().f_code.co_filename))

import mlflow
import numpy as np
import pandas as pd
import torch

from common import (
    FEATURE_COLS,
    TARGETS,
    log_config,
    log_delta_input,
    parse_args,
    run_tags,
    setup_mlflow,
    spark_session,
)


def main():
    args = parse_args(
        [("--macro-run-id", {"required": True}), ("--sub-run-id", {"required": True})]
    )
    setup_mlflow(args)
    spark = spark_session()
    source = args.fq("features_scoring")
    target = args.fq("scores")
    model_runs = {"macro": args.macro_run_id, "sub": args.sub_run_id}

    with mlflow.start_run(
        run_name=f"inference-{args.job_run_id}",
        parent_run_id=args.parent_run_id,
        tags=run_tags(
            args,
            level="task",
            macro_run_id=args.macro_run_id,
            sub_run_id=args.sub_run_id,
        ),
        log_system_metrics=True,
    ):
        log_config(args)
        mlflow.log_params(
            {
                "macro_run_id": args.macro_run_id,
                "sub_run_id": args.sub_run_id,
                "source": source,
                "target": target,
            }
        )
        with mlflow.start_span("inference") as root:
            root.set_attributes(
                {"job_run_id": args.job_run_id, "task_key": args.task_key, **model_runs}
            )
            with mlflow.start_span("load_models"):
                models = {}
                for group, run_id in model_runs.items():
                    models[group] = {
                        "model": mlflow.pytorch.load_model(f"runs:/{run_id}/model"),
                        "calibration": mlflow.artifacts.load_dict(
                            f"runs:/{run_id}/calibration.json"
                        ),
                        "thresholds": mlflow.artifacts.load_dict(
                            f"runs:/{run_id}/thresholds.json"
                        ),
                    }
            with mlflow.start_span("load_data"):
                df = (
                    spark.table(source)
                    .select("customer_id", "snapshot_month", *FEATURE_COLS)
                    .toPandas()
                )
                log_delta_input(spark, source, context="scoring")
                x = torch.tensor(df[FEATURE_COLS].to_numpy(dtype="float32"))
            out = df[["customer_id", "snapshot_month"]].copy()
            for group, m in models.items():
                with mlflow.start_span(f"score.{group}", attributes={"rows": len(df)}):
                    labels = TARGETS[group]
                    m["model"].eval()
                    with torch.no_grad():
                        logits = m["model"](x).numpy()
                    a = np.array([m["calibration"][c]["a"] for c in labels])
                    b = np.array([m["calibration"][c]["b"] for c in labels])
                    probs = 1 / (1 + np.exp(-(logits * a + b)))
                    for j, c in enumerate(labels):
                        out[f"p_{c}"] = probs[:, j].astype("float32")
                        out[f"y_{c}"] = (probs[:, j] >= m["thresholds"][c]).astype(
                            "int8"
                        )
                    mlflow.log_metric(
                        f"positive_rate_{group}",
                        float(out[[f"y_{c}" for c in labels]].mean().mean()),
                    )
            out["macro_run_id"], out["sub_run_id"], out["job_run_id"] = (
                args.macro_run_id,
                args.sub_run_id,
                args.job_run_id,
            )
            out["scored_at"] = pd.Timestamp.utcnow()
            with mlflow.start_span("write_scores", attributes={"table": target}):
                spark.createDataFrame(out).write.mode("overwrite").option(
                    "overwriteSchema", "true"
                ).saveAsTable(target)
            mlflow.log_metric("rows_scored", len(out))


if __name__ == "__main__":
    main()
