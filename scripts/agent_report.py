"""Agent loop helper: summarize a job run (task durations, MLflow runs/metrics, trace span breakdown).

Usage:
  DATABRICKS_CONFIG_PROFILE=free python scripts/agent_report.py                 # latest run
  DATABRICKS_CONFIG_PROFILE=free python scripts/agent_report.py --run-id 123    # specific run
  DATABRICKS_CONFIG_PROFILE=free python scripts/agent_report.py --compare 456   # diff spans vs another run
"""

import argparse
import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import pandas as pd
from databricks.sdk import WorkspaceClient

JOB_NAME = "propensity_poc_training"
EXPERIMENT = "/Users/{user}/propensity_poc"
KEY_METRICS = [
    "best_epoch",
    "best_val_mean_pr_auc",
    "test_mean_pr_auc",
    "test_macro_f1",
    "rows_scored",
]


def task_durations(w: WorkspaceClient, run_id: int) -> tuple[pd.DataFrame, object]:
    run = w.jobs.get_run(run_id)
    rows = [
        {
            "task": t.task_key,
            "attempt": t.attempt_number,
            "state": t.state.result_state.value,
            "setup_s": (t.setup_duration or 0) / 1e3,
            "exec_s": (t.execution_duration or 0) / 1e3,
            "wall_s": (t.end_time - t.start_time) / 1e3,
        }
        for t in run.tasks
    ]
    return pd.DataFrame(rows), run


def span_breakdown(experiment_id: str, job_run_id: str) -> pd.DataFrame:
    runs = mlflow.search_runs(
        [experiment_id],
        filter_string=f"tags.job_run_id = '{job_run_id}' "
        "and tags.level = 'task' and attributes.status = 'FINISHED'",
    )
    rows = []
    for task, rid in zip(runs["tags.task_key"], runs["run_id"]):
        for trace in mlflow.search_traces(
            locations=[experiment_id], run_id=rid, return_type="list"
        ):
            root = next(s for s in trace.data.spans if s.parent_id is None)
            root_s = (root.end_time_ns - root.start_time_ns) / 1e9
            for s in trace.data.spans:
                if s.parent_id == root.span_id:
                    d = (s.end_time_ns - s.start_time_ns) / 1e9
                    rows.append(
                        {
                            "task": task,
                            "span": s.name,
                            "duration_s": round(d, 2),
                            "pct_of_task_trace": round(100 * d / root_s, 1),
                        }
                    )
    return pd.DataFrame(rows).sort_values("duration_s", ascending=False), runs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", type=int, help="job run id (default: latest)")
    p.add_argument(
        "--compare", type=int, help="another job run id to diff span durations against"
    )
    p.add_argument("--top", type=int, default=15)
    args = p.parse_args()

    w = WorkspaceClient()
    mlflow.set_tracking_uri("databricks")
    exp = mlflow.set_experiment(EXPERIMENT.format(user=w.current_user.me().user_name))
    job_id = next(j.job_id for j in w.jobs.list(name=JOB_NAME))
    run_id = (
        args.run_id
        or next(iter(w.jobs.list_runs(job_id=job_id, completed_only=True))).run_id
    )

    tasks, run = task_durations(w, run_id)
    print(f"# Job run {run_id}: {run.state.result_state.value}\n{run.run_page_url}\n")
    print("## Task durations (Jobs API)\n" + tasks.to_markdown(index=False) + "\n")

    spans, runs = span_breakdown(exp.experiment_id, str(run_id))
    cols = ["tags.task_key", "run_id"] + [
        f"metrics.{m}" for m in KEY_METRICS if f"metrics.{m}" in runs
    ]
    print(
        "## MLflow runs\n"
        + runs[cols].rename(columns=lambda c: c.split(".")[-1]).to_markdown(index=False)
        + "\n"
    )
    print(
        f"## Top {args.top} steps (MLflow trace spans)\n"
        + spans.head(args.top).to_markdown(index=False)
        + "\n"
    )

    if args.compare:
        other, _ = span_breakdown(exp.experiment_id, str(args.compare))
        diff = spans.merge(other, on=["task", "span"], suffixes=("", "_base"))
        diff["delta_s"] = (diff["duration_s"] - diff["duration_s_base"]).round(2)
        diff = diff.reindex(diff["delta_s"].abs().sort_values(ascending=False).index)
        print(
            f"## Span diff vs run {args.compare}\n"
            + diff[["task", "span", "duration_s_base", "duration_s", "delta_s"]]
            .head(args.top)
            .to_markdown(index=False)
        )


if __name__ == "__main__":
    main()
