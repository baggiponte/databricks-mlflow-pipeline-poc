"""Generate dashboards/control_panel.lvdash.json (AI/BI dashboard deployed by the bundle).

Tables are unqualified: the bundle injects catalog/schema via dataset_catalog / dataset_schema.
Run: python scripts/gen_dashboard.py
"""

import json
from pathlib import Path

DATASETS = {
    "task_timings": """
        SELECT job_run_id, run_start, task_key, wall_s, setup_s, execution_s, queue_s
        FROM task_timings WHERE state = 'SUCCESS'""",
    "step_timings": """
        SELECT s.job_run_id, t.run_start, concat(s.task_key, ' / ', s.span_name) AS step, s.duration_s
        FROM step_timings s
        JOIN (SELECT DISTINCT job_run_id, run_start FROM task_timings) t USING (job_run_id)
        WHERE s.depth = 1""",
    "step_timings_last": """
        SELECT concat(task_key, ' / ', span_name) AS step, duration_s
        FROM step_timings
        WHERE depth = 1 AND job_run_id = (SELECT max_by(job_run_id, run_start) FROM task_timings)""",
    "quality": """
        SELECT m.job_run_id, t.run_start, concat(m.task_key, ' ', m.metric) AS series, m.value
        FROM run_metrics m
        JOIN (SELECT DISTINCT job_run_id, run_start FROM task_timings) t USING (job_run_id)
        WHERE m.metric IN ('best_val_mean_pr_auc', 'test_mean_pr_auc', 'test_macro_f1')""",
    "runs_kpi": """
        SELECT count(DISTINCT job_run_id) AS runs,
               round(avg(run_wall_s), 1) AS avg_critical_path_s
        FROM (SELECT job_run_id,
                     (unix_millis(max(end_time)) - unix_millis(min(start_time))) / 1000 AS run_wall_s
              FROM task_timings WHERE state = 'SUCCESS' GROUP BY job_run_id)""",
}


def field(name: str, expr: str) -> dict:
    return {"name": name, "expression": expr}


def widget(name, dataset, fields, spec, pos, disaggregated=False):
    return {
        "widget": {
            "name": name,
            "queries": [
                {
                    "name": "main_query",
                    "query": {
                        "datasetName": dataset,
                        "fields": fields,
                        "disaggregated": disaggregated,
                    },
                }
            ],
            "spec": spec,
        },
        "position": pos,
    }


def enc(field_name, kind, title):
    return {"fieldName": field_name, "scale": {"type": kind}, "displayName": title}


def text(name, lines, pos):
    return {
        "widget": {"name": name, "multilineTextboxSpec": {"lines": lines}},
        "position": pos,
    }


layout = [
    text(
        "title",
        [
            "# Propensity PoC — control panel\n",
            "Durate dei task del job (Jobs API), durate degli step (span MLflow Tracing) e metriche MLflow. ",
            "Sorgente: tabelle Delta `task_timings`, `step_timings`, `run_metrics` scritte dal task `collect_telemetry`.",
        ],
        {"x": 0, "y": 0, "width": 4, "height": 2},
    ),
    widget(
        "kpi_runs",
        "runs_kpi",
        [field("runs", "SUM(`runs`)")],
        {
            "version": 2,
            "widgetType": "counter",
            "encodings": {
                "value": {"fieldName": "runs", "displayName": "Job runs riusciti"}
            },
            "frame": {"showTitle": True, "title": "Job runs"},
        },
        {"x": 4, "y": 0, "width": 1, "height": 2},
    ),
    widget(
        "kpi_wall",
        "runs_kpi",
        [field("avg_critical_path_s", "AVG(`avg_critical_path_s`)")],
        {
            "version": 2,
            "widgetType": "counter",
            "encodings": {
                "value": {"fieldName": "avg_critical_path_s", "displayName": "s"}
            },
            "frame": {"showTitle": True, "title": "Durata media run (s)"},
        },
        {"x": 5, "y": 0, "width": 1, "height": 2},
    ),
    widget(
        "task_durations",
        "task_timings",
        [
            field("job_run_id", "`job_run_id`"),
            field("task_key", "`task_key`"),
            field("sum(wall_s)", "SUM(`wall_s`)"),
        ],
        {
            "version": 3,
            "widgetType": "bar",
            "encodings": {
                "x": enc("job_run_id", "categorical", "Job run"),
                "y": enc("sum(wall_s)", "quantitative", "Durata task (s)"),
                "color": enc("task_key", "categorical", "Task"),
            },
            "frame": {
                "showTitle": True,
                "title": "Durata per task, per job run (stacked)",
            },
        },
        {"x": 0, "y": 2, "width": 3, "height": 7},
    ),
    widget(
        "last_run_steps",
        "step_timings_last",
        [field("step", "`step`"), field("sum(duration_s)", "SUM(`duration_s`)")],
        {
            "version": 3,
            "widgetType": "bar",
            "encodings": {
                "y": {
                    **enc("step", "categorical", "Step (task / span)"),
                    "sort": {"by": "x-reversed"},
                },
                "x": enc("sum(duration_s)", "quantitative", "Durata (s)"),
            },
            "frame": {
                "showTitle": True,
                "title": "Ultimo run: durata degli step (span MLflow)",
            },
        },
        {"x": 3, "y": 2, "width": 3, "height": 11},
    ),
    widget(
        "step_trend",
        "step_timings",
        [
            field("run_start", "`run_start`"),
            field("step", "`step`"),
            field("sum(duration_s)", "SUM(`duration_s`)"),
        ],
        {
            "version": 3,
            "widgetType": "line",
            "encodings": {
                "x": enc("run_start", "temporal", "Avvio run"),
                "y": enc("sum(duration_s)", "quantitative", "Durata (s)"),
                "color": enc("step", "categorical", "Step"),
            },
            "frame": {"showTitle": True, "title": "Trend durata step tra i run"},
        },
        {"x": 0, "y": 9, "width": 3, "height": 7},
    ),
    widget(
        "quality_trend",
        "quality",
        [
            field("run_start", "`run_start`"),
            field("series", "`series`"),
            field("avg(value)", "AVG(`value`)"),
        ],
        {
            "version": 3,
            "widgetType": "line",
            "encodings": {
                "x": enc("run_start", "temporal", "Avvio run"),
                "y": enc("avg(value)", "quantitative", "Valore"),
                "color": enc("series", "categorical", "Metrica"),
            },
            "frame": {
                "showTitle": True,
                "title": "Metriche MLflow (PR-AUC / F1) tra i run",
            },
        },
        {"x": 3, "y": 13, "width": 3, "height": 7},
    ),
]

dashboard = {
    "datasets": [
        {
            "name": k,
            "displayName": k,
            "queryLines": [l.strip() + "\n" for l in v.strip().splitlines()],
        }
        for k, v in DATASETS.items()
    ],
    "pages": [
        {
            "name": "control_panel",
            "displayName": "Control panel",
            "layout": layout,
            "pageType": "PAGE_TYPE_CANVAS",
        }
    ],
}

out = Path(__file__).resolve().parents[1] / "dashboards" / "control_panel.lvdash.json"
out.write_text(json.dumps(dashboard, indent=2) + "\n")
print(f"wrote {out}")
