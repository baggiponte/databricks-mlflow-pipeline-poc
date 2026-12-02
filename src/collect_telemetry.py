"""Step 4: persist job task timings, MLflow metrics and trace span durations to Delta (dashboard source)."""

import inspect
import os
import sys

# serverless runs scripts via exec(): __file__ is undefined, the code object's filename is not
sys.path.insert(0, os.path.dirname(inspect.currentframe().f_code.co_filename))

import mlflow
import pandas as pd
from databricks.sdk import WorkspaceClient

from common import parse_args, setup_mlflow, spark_session


def spans_frame(run_ids: dict[str, str]) -> pd.DataFrame:
    rows = []
    for task_key, rid in run_ids.items():
        for trace in mlflow.search_traces(run_id=rid, return_type="list"):
            spans = trace.data.spans
            by_id = {s.span_id: s for s in spans}
            for s in spans:
                depth, p = 0, s.parent_id
                while p in by_id:
                    depth, p = depth + 1, by_id[p].parent_id
                rows.append(
                    {
                        "task_key": task_key,
                        "mlflow_run_id": rid,
                        "trace_id": trace.info.trace_id,
                        "span_name": s.name,
                        "depth": depth,
                        "start_time": pd.Timestamp(s.start_time_ns, unit="ns"),
                        "duration_s": (s.end_time_ns - s.start_time_ns) / 1e9,
                    }
                )
    return pd.DataFrame(rows)


def append(spark, df: pd.DataFrame, table: str, job_run_id: str) -> None:
    if df.empty:
        print(f"[telemetry] nothing to write for {table}")
        return
    df["job_run_id"] = job_run_id
    if spark.catalog.tableExists(table):
        spark.sql(f"DELETE FROM {table} WHERE job_run_id = '{job_run_id}'")
    spark.createDataFrame(df).write.mode("append").option(
        "mergeSchema", "true"
    ).saveAsTable(table)
    print(f"[telemetry] {table}: +{len(df)} rows")


def main():
    args = parse_args()
    setup_mlflow(args)
    spark = spark_session()

    run = WorkspaceClient().jobs.get_run(int(args.job_run_id))
    tasks = pd.DataFrame(
        [
            {
                "task_key": t.task_key,
                "state": t.state.result_state.value
                if t.state and t.state.result_state
                else None,
                "start_time": pd.Timestamp(t.start_time, unit="ms"),
                "end_time": pd.Timestamp(t.end_time, unit="ms") if t.end_time else None,
                "queue_s": (t.queue_duration or 0) / 1e3,
                "setup_s": (t.setup_duration or 0) / 1e3,
                "execution_s": (t.execution_duration or 0) / 1e3,
                "wall_s": ((t.end_time - t.start_time) / 1e3) if t.end_time else None,
            }
            for t in run.tasks
            if t.task_key != args.task_key
        ]
    )
    tasks["run_start"] = pd.Timestamp(run.start_time, unit="ms")
    append(spark, tasks, args.fq("task_timings"), args.job_run_id)

    runs = mlflow.search_runs(
        experiment_names=[args.experiment],
        filter_string=f"tags.job_run_id = '{args.job_run_id}' and tags.level = 'task' "
        "and attributes.status = 'FINISHED'",
    )
    run_ids = dict(zip(runs["tags.task_key"], runs["run_id"]))
    metric_cols = [c for c in runs.columns if c.startswith("metrics.")]
    metrics = runs.melt(
        id_vars=["run_id", "tags.task_key", "start_time"],
        value_vars=metric_cols,
        var_name="metric",
        value_name="value",
    ).dropna(subset=["value"])
    metrics = metrics.rename(
        columns={
            "run_id": "mlflow_run_id",
            "tags.task_key": "task_key",
            "start_time": "run_start",
        }
    )
    metrics["metric"] = metrics["metric"].str.removeprefix("metrics.")
    metrics["run_start"] = pd.to_datetime(metrics["run_start"]).dt.tz_localize(None)
    append(spark, metrics, args.fq("run_metrics"), args.job_run_id)

    append(spark, spans_frame(run_ids), args.fq("step_timings"), args.job_run_id)


if __name__ == "__main__":
    main()
