"""Step 2: train a multilabel MLP (macro or sub targets), calibrate, pick thresholds, evaluate."""

import copy
import inspect
import os
import sys

# serverless runs scripts via exec(): __file__ is undefined, the code object's filename is not
sys.path.insert(0, os.path.dirname(inspect.currentframe().f_code.co_filename))

import mlflow
import numpy as np
import torch
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
)
from torch import nn

from common import (
    FEATURE_COLS,
    TARGETS,
    dbutils,
    log_config,
    log_delta_input,
    parse_args,
    run_tags,
    setup_mlflow,
    spark_session,
)


class MLP(nn.Module):
    def __init__(self, n_in: int, n_out: int, h1: int, h2: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h2, n_out),
        )

    def forward(self, x):
        return self.net(x)


def mean_pr_auc(y: np.ndarray, p: np.ndarray, labels: list[str]) -> tuple[float, dict]:
    per = {
        c: float(average_precision_score(y[:, j], p[:, j]))
        for j, c in enumerate(labels)
        if y[:, j].any()
    }
    return float(np.mean(list(per.values()))), per


@torch.no_grad()
def predict_logits(model: nn.Module, x: torch.Tensor) -> np.ndarray:
    model.eval()
    return model(x).numpy()


def main():
    args = parse_args(
        [("--target-group", {"required": True, "choices": list(TARGETS)})]
    )
    labels = TARGETS[args.target_group]
    hp, tr = args.cfg.model, args.cfg.train
    setup_mlflow(args)
    spark = spark_session()
    torch.manual_seed(tr.seed)
    torch.set_num_threads(os.cpu_count() or 1)

    with mlflow.start_run(
        run_name=f"train_{args.target_group}-{args.job_run_id}",
        parent_run_id=args.parent_run_id,
        tags=run_tags(args, level="task", target_group=args.target_group),
        log_system_metrics=True,
    ) as run:
        log_config(args)
        mlflow.log_params(
            {
                "target_group": args.target_group,
                "n_features": len(FEATURE_COLS),
                "n_labels": len(labels),
                "torch_version": torch.__version__,
                "torch_threads": torch.get_num_threads(),
            }
        )
        with mlflow.start_span(f"train_{args.target_group}") as root:
            root.set_attributes(
                {"job_run_id": args.job_run_id, "task_key": args.task_key}
            )

            data = {}
            with mlflow.start_span("load_data"):
                for split in ["train", "validation", "test"]:
                    table = args.fq(f"features_{split}")
                    data[split] = (
                        spark.table(table).select(*FEATURE_COLS, *labels).toPandas()
                    )
                    log_delta_input(spark, table, context=split)

            with mlflow.start_span("build_tensors"):
                X = {
                    s: torch.tensor(d[FEATURE_COLS].to_numpy(dtype="float32"))
                    for s, d in data.items()
                }
                Y = {s: d[labels].to_numpy(dtype="float32") for s, d in data.items()}
                train_ds = torch.utils.data.TensorDataset(
                    X["train"], torch.tensor(Y["train"])
                )
                loader = torch.utils.data.DataLoader(
                    train_ds, batch_size=tr.batch_size, shuffle=True
                )

            model = MLP(
                len(FEATURE_COLS), len(labels), hp.hidden_1, hp.hidden_2, hp.dropout
            )
            opt = torch.optim.Adam(model.parameters(), lr=hp.lr)
            loss_fn = nn.BCEWithLogitsLoss()
            best = {"pr_auc": -1.0, "epoch": -1, "state": None}

            for epoch in range(tr.epochs):
                with mlflow.start_span(
                    f"epoch_{epoch}", attributes={"epoch": epoch}
                ) as es:
                    model.train()
                    total = 0.0
                    for xb, yb in loader:
                        opt.zero_grad()
                        loss = loss_fn(model(xb), yb)
                        loss.backward()
                        opt.step()
                        total += loss.item() * len(xb)
                    val_logits = predict_logits(model, X["validation"])
                    val_loss = float(
                        loss_fn(torch.tensor(val_logits), torch.tensor(Y["validation"]))
                    )
                    val_pr_auc, _ = mean_pr_auc(Y["validation"], val_logits, labels)
                    mlflow.log_metrics(
                        {
                            "train_loss": total / len(train_ds),
                            "val_loss": val_loss,
                            "val_mean_pr_auc": val_pr_auc,
                        },
                        step=epoch,
                    )
                    es.set_attributes(
                        {"val_mean_pr_auc": val_pr_auc, "val_loss": val_loss}
                    )
                    if val_pr_auc > best["pr_auc"]:
                        best = {
                            "pr_auc": val_pr_auc,
                            "epoch": epoch,
                            "state": copy.deepcopy(model.state_dict()),
                        }

            model.load_state_dict(best["state"])
            mlflow.log_metrics(
                {"best_epoch": best["epoch"], "best_val_mean_pr_auc": best["pr_auc"]}
            )

            with mlflow.start_span("calibration"):
                val_logits = predict_logits(model, X["validation"])
                calibration = {}
                for j, c in enumerate(labels):
                    lr = LogisticRegression().fit(
                        val_logits[:, [j]], Y["validation"][:, j]
                    )
                    calibration[c] = {
                        "a": float(lr.coef_[0, 0]),
                        "b": float(lr.intercept_[0]),
                    }
                mlflow.log_dict(calibration, "calibration.json")

            def calibrate(logits: np.ndarray) -> np.ndarray:
                a = np.array([calibration[c]["a"] for c in labels])
                b = np.array([calibration[c]["b"] for c in labels])
                return 1 / (1 + np.exp(-(logits * a + b)))

            with mlflow.start_span("thresholds"):
                val_p = calibrate(val_logits)
                thresholds = {}
                for j, c in enumerate(labels):
                    prec, rec, thr = precision_recall_curve(
                        Y["validation"][:, j], val_p[:, j]
                    )
                    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
                    thresholds[c] = (
                        float(thr[int(np.argmax(f1[:-1]))]) if len(thr) else 0.5
                    )
                mlflow.log_dict(thresholds, "thresholds.json")

            with mlflow.start_span("evaluation"):
                test_p = calibrate(predict_logits(model, X["test"]))
                y = Y["test"]
                test_pr_auc, per_cat = mean_pr_auc(y, test_p, labels)
                preds = test_p >= np.array([thresholds[c] for c in labels])
                metrics = {
                    "test_mean_pr_auc": test_pr_auc,
                    "test_macro_f1": float(
                        f1_score(y, preds, average="macro", zero_division=0)
                    ),
                    "test_mean_brier": float(
                        np.mean(
                            [
                                brier_score_loss(y[:, j], test_p[:, j])
                                for j in range(len(labels))
                            ]
                        )
                    ),
                }
                metrics.update({f"test_pr_auc.{c}": v for c, v in per_cat.items()})
                mlflow.log_metrics(metrics)
                mlflow.log_dict(
                    {
                        "per_category_pr_auc": per_cat,
                        "prevalence": dict(zip(labels, y.mean(0).round(4).tolist())),
                    },
                    "test_report.json",
                )

            with mlflow.start_span("log_model"):
                example = X["validation"][:5].numpy()
                mlflow.pytorch.log_model(
                    model,
                    name="model",
                    input_example=example,
                    signature=infer_signature(
                        example, predict_logits(model, X["validation"][:5])
                    ),
                )

    dbutils().jobs.taskValues.set(key="mlflow_run_id", value=run.info.run_id)
    print(f"mlflow_run_id={run.info.run_id}")


if __name__ == "__main__":
    main()
