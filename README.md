# Propensity PoC su Databricks Free Edition

Proof of concept **end-to-end, eseguito davvero** sul workspace Free Edition (profilo CLI `free`), con dati **sintetici** e codice scritto da zero per una tipica pipeline di **customer propensity**: snapshot mensili cliente → feature (embedding 64d + sin/cos mese + 10 flag di possesso prodotto) → training multilabel *macro* (8 categorie) e *sub* (6 categorie) in parallelo → inferenza con entrambi i modelli.

Obiettivo: mostrare cosa offre Databricks nativamente (Asset Bundle, job DAG, MLflow tracking/system metrics/tracing/lineage, dashboard AI/BI) e preparare un **loop che un coding agent può usare** per trovare e risolvere colli di bottiglia.

## Architettura

```mermaid
flowchart LR
  subgraph CLI["Laptop / coding agent"]
    B["databricks bundle deploy / run"]
    R["scripts/agent_report.py<br/>(Jobs API + mlflow.search_traces)"]
  end

  subgraph JOB["Job propensity_poc_training (serverless, env v6)"]
    BD["build_dataset<br/>Delta features_{train,validation,test,scoring}"]
    TM["train_macro<br/>torch MLP + Platt + soglie"]
    TS["train_sub<br/>torch MLP + Platt + soglie"]
    INF["inference<br/>carica i 2 modelli per run ID"]
    CT["collect_telemetry<br/>task/step timings + metriche → Delta"]
    BD -->|"taskValues: parent_run_id"| TM & TS
    TM -->|"taskValues: mlflow_run_id"| INF
    TS -->|"taskValues: mlflow_run_id"| INF
    INF --> CT
  end

  subgraph ML["MLflow experiment /Users/…/propensity_poc"]
    RUNS["Run padre pipeline-&lt;job_run_id&gt;<br/>└ run figli per task: params, metriche per epoca,<br/>system metrics, log_input Delta@version, LoggedModel"]
    TR["Traces (span OpenTelemetry-compatibili)<br/>uno per task, uno span per step"]
  end

  subgraph UC["Unity Catalog workspace.propensity_poc"]
    T1["features_* / scores"]
    T2["task_timings / step_timings / run_metrics"]
  end

  DASH["Dashboard AI/BI<br/>Propensity PoC - control panel"]

  B --> JOB
  BD & TM & TS & INF --> RUNS & TR
  BD & INF --> T1
  CT --> T2
  T2 --> DASH
  R --> JOB & RUNS & TR
```

## Struttura

| Percorso | Contenuto |
|---|---|
| [databricks.yml](databricks.yml) | bundle, variabili, target `free` |
| [resources/job.yml](resources/job.yml) | job multi-task, 2 environment serverless (`default`, `torch`) task `python_wheel_task` (entry point del package) con la wheel buildata dal bundle come dipendenza (`../dist/*.whl`, `../dist/*.whl[train]`), parametri dinamici (`{{job.run_id}}`, `{{tasks.X.values.Y}}`) |
| [configs/experiments/](configs/experiments) | configurazioni versionate degli esperimenti (`baseline.yaml`, `fast.yaml`), vedi [Configurazione degli esperimenti](#configurazione-degli-esperimenti) |
| [src/propensity_poc/config.py](src/propensity_poc/config.py) | modelli pydantic della config (`data`, `model`, `train`) + caricamento YAML/override CLI con pydantic-settings |
| [pyproject.toml](pyproject.toml), [uv.lock](uv.lock) | package `propensity-poc`: unica fonte delle dipendenze (runtime, extra `train` con torch, gruppo dev con pytest/ruff/`databricks-connect` per avere `pyspark` in locale) ed entry point dei task. Il bundle builda la wheel (`artifacts` in [databricks.yml](databricks.yml), `uv build --wheel`, `dynamic_version` per non riusare environment serverless in cache) |
| [tests/](tests) | test pytest locali del caricamento config |
| [.github/workflows/train-on-merge.yml](.github/workflows/train-on-merge.yml) | CI: deploy + run per ogni config cambiata su `main` (disabilitata finché non si configurano i secret) |
| [resources/experiment.yml](resources/experiment.yml) | experiment MLflow |
| [resources/dashboard.yml](resources/dashboard.yml) | dashboard AI/BI (`dataset_catalog`/`dataset_schema` iniettati dal bundle) |
| [src/propensity_poc/common.py](src/propensity_poc/common.py) | args, setup MLflow, tag, lineage Delta, workaround serverless |
| [src/propensity_poc/build_dataset.py](src/propensity_poc/build_dataset.py) | dati sintetici + step **volutamente lento** (`iterrows` + `df.loc`) attivabile con `data.slow_features` |
| [src/propensity_poc/train.py](src/propensity_poc/train.py) | MLP torch (2 hidden + dropout), BCE, best epoch per mean PR-AUC su validation, Platt per categoria, soglia F1 per categoria, test |
| [src/propensity_poc/inference.py](src/propensity_poc/inference.py) | carica i modelli per **run ID esplicito** (task values), scrive `scores` |
| [src/propensity_poc/collect_telemetry.py](src/propensity_poc/collect_telemetry.py) | Jobs API + `mlflow.search_runs` + `mlflow.search_traces` → tabelle Delta per la dashboard |
| [scripts/agent_report.py](scripts/agent_report.py) | report locale per l'agente: durate task, run/metriche, top span, diff tra run |
| [scripts/gen_dashboard.py](scripts/gen_dashboard.py) | genera `dashboards/control_panel.lvdash.json` |

## Comandi

```bash
git clone git@github.com:baggiponte/databricks-mlflow-pipeline-poc.git && cd databricks-mlflow-pipeline-poc
databricks bundle validate -t free -p free
databricks bundle deploy   -t free -p free
databricks bundle run propensity_poc_training -t free -p free   # configs/experiments/baseline.yaml (step lento)
databricks bundle run propensity_poc_training -t free -p free \
  --params 'overrides=--data.slow_features false'                # "fix" applicato
databricks bundle summary  -t free -p free   # URL di job, experiment, dashboard

# ambiente locale (Python 3.12 come serverless env 6, versioni bloccate in uv.lock)
uv sync
uv run pytest            # test della config
uv run ruff format .     # formattazione
```

## Configurazione degli esperimenti

Gli iperparametri non sono nel codice né nel pacchetto: ogni esperimento è un file YAML versionato in
[configs/experiments/](configs/experiments), validato dai modelli pydantic in [src/propensity_poc/config.py](src/propensity_poc/config.py)
(sezioni `data`, `model`, `train`; chiavi sconosciute → errore, `extra="forbid"`). Niente OmegaConf/Hydra:
solo `pydantic-settings` (`YamlConfigSettingsSource` + parsing CLI con flag annidati `--sezione.campo`).

**Precedenza**: override CLI > file YAML > default dei modelli. Le chiavi omesse nel YAML (es. `model.dropout`
in `fast.yaml`) prendono il default.

Il job ha due parametri: `config` (path relativo alla root del bundle, default
`configs/experiments/baseline.yaml`) e `overrides` (stringa, default vuota). Ogni task riceve
`--config=${workspace.file_path}/{{job.parameters.config}}` e `--overrides={{job.parameters.overrides}}`;
lo script divide gli override con `shlex` e li passa a pydantic-settings, quindi tutti i task caricano la stessa
config risolta. Catalog, schema, experiment MLflow e git commit restano parametri derivati dal bundle
(dipendono dal target di deploy, non dall'esperimento).

Ogni run MLflow (padre e task) registra la config risolta come artefatto `config.yaml`, i parametri appiattiti
(`train.epochs`, `model.lr`, …) e i tag `experiment_config`, `config_path`, `config_overrides`, `git_commit`.

### a) In locale

```bash
databricks bundle deploy -t free -p free
databricks bundle run propensity_poc_training -t free -p free \
  --params 'config=configs/experiments/fast.yaml,overrides=--model.lr 3e-4 --train.epochs 5'
```

`--params` separa le coppie con la virgola: gli override non possono contenerne (per valori con virgole usare
`--json '{"job_parameters": {...}}'`). I booleani si passano come `--data.slow_features false`.

### b) In CI

Una PR aggiunge/modifica solo `configs/experiments/<nuovo>.yaml` (più codice se serve). Al merge su `main`,
[train-on-merge.yml](.github/workflows/train-on-merge.yml) trova i YAML aggiunti/modificati nel push, fa
`databricks bundle deploy` e poi `databricks bundle run ... --params config=<file>` per ognuno (anche lanciabile a
mano con `workflow_dispatch`). È **disabilitato** finché non si impostano la variabile di repo
`DATABRICKS_CI_ENABLED=true` e i secret `DATABRICKS_HOST` + `DATABRICKS_TOKEN` (oppure `DATABRICKS_CLIENT_ID`/
`DATABRICKS_CLIENT_SECRET` di un service principal OAuth); non è stato ancora eseguito.

### Verifica su Free Edition (2 dicembre 2026)

| Job run | config | overrides | esito | durata | train.epochs / model.lr in MLflow |
|---|---|---|---|---:|---|
| [695180794477182](https://dbc-06c4ea3d-2f02.cloud.databricks.com/jobs/439721275373246/runs/695180794477182) | baseline.yaml | – | SUCCESS | 300 s | 8 / 0.001 |
| [15553924264037](https://dbc-06c4ea3d-2f02.cloud.databricks.com/jobs/439721275373246/runs/15553924264037) | fast.yaml | `--train.epochs 2 --model.lr 3e-4` | SUCCESS | 241 s | 2 / 0.0003 (`batch_size` 1024 dal YAML) |

## Loop per coding agent

1. **Modifica** codice in `src/propensity_poc/` (o iperparametri in `configs/experiments/*.yaml` / `--params overrides=...`).
2. **Deploy + run** (bloccante, ritorna l'esito e l'URL):
   `databricks bundle deploy -t free -p free && databricks bundle run propensity_poc_training -t free -p free`
3. **Leggi tempi, metriche e span** dell'ultimo run:
   `DATABRICKS_CONFIG_PROFILE=free uv run scripts/agent_report.py`
4. **Confronta** con un run baseline (diff per span, ordinato per |delta|):
   `DATABRICKS_CONFIG_PROFILE=free uv run scripts/agent_report.py --run-id <nuovo> --compare <baseline>`
5. **Verifica che la qualità non cambi** (stesse `test_mean_pr_auc`/`test_macro_f1` nella tabella *MLflow runs*), poi commit.

Comandi grezzi utili:

```bash
databricks jobs list-runs --job-id <JOB_ID> -p free -o json | jq '.[] | {run_id, state: .state.result_state}'
databricks jobs get-run <RUN_ID> -p free -o json | jq -r '.tasks[] | [.task_key, .attempt_number, .state.result_state, (.end_time-.start_time)/1000] | @tsv'
databricks jobs get-run-output <TASK_RUN_ID> -p free -o json | jq -r '.error, .error_trace, .logs'   # debug di un task fallito
```

```python
import mlflow; mlflow.set_tracking_uri("databricks")
exp = mlflow.set_experiment("/Users/baggilu@duck.com/propensity_poc")
runs = mlflow.search_runs(filter_string="tags.job_run_id = '<RUN_ID>' and tags.level = 'task'")
traces = mlflow.search_traces(run_id=runs.run_id[0], return_type="list")   # span: name, start/end_time_ns
```

## Risultati (2 dicembre 2026)

- Repository: <https://github.com/baggiponte/databricks-mlflow-pipeline-poc> (privato)
- Job: <https://dbc-06c4ea3d-2f02.cloud.databricks.com/jobs/439721275373246>
- Experiment: <https://dbc-06c4ea3d-2f02.cloud.databricks.com/ml/experiments/7404746392509>
- Dashboard: <https://dbc-06c4ea3d-2f02.cloud.databricks.com/dashboardsv3/01f1ee61299a1969ba35d49031aed248/published?w=7474644469171905>

### Run riusciti (durate wall per task, secondi)

| Job run | slow_features | build_dataset | train_macro | train_sub | inference | collect_telemetry |
|---|---|---:|---:|---:|---:|---:|
| [56434541100748](https://dbc-06c4ea3d-2f02.cloud.databricks.com/jobs/439721275373246/runs/56434541100748) | true (versione meno lenta) | 57 | 141 (FAILED) + 83 (retry) | 134 | 58 | 38 |
| [882245462791005](https://dbc-06c4ea3d-2f02.cloud.databricks.com/jobs/439721275373246/runs/882245462791005) | true | 81 | 113 | 119 | 51 | 38 |
| [1121835038565591](https://dbc-06c4ea3d-2f02.cloud.databricks.com/jobs/439721275373246/runs/1121835038565591) | false | 56 | 116 | 123 | 54 | 40 |

Setup serverless per task: 1–3 s (dopo il primo avvio dell'environment). Il primo tentativo di `train_macro` nel run 1 è fallito per il bug del temp dir (vedi limiti) ed è stato ritentato automaticamente.

### MLflow run IDs (run 882245462791005)

| task | run_id | best_epoch | best_val_mean_pr_auc | test_mean_pr_auc | test_macro_f1 |
|---|---|---:|---:|---:|---:|
| pipeline (padre) | 063c9c1f3dba469ab1706c08f3e24de9 | | | | |
| build_dataset | 38085b4349ed4ea28757f386f558c1f5 | | | | |
| train_macro | 078def63f4a44924829eb80595f767ac | 7 | 0.442 | 0.436 | 0.446 |
| train_sub | dfebc0be401b424aaf99ad35c44402ea | 7 | 0.380 | 0.406 | 0.424 |
| inference | f5c5cd9148524bf89131edd97698db71 | | | | |

Artefatti del run di training: `calibration.json`, `thresholds.json`, `test_report.json`; modello come **LoggedModel** MLflow 3 (`m-f85945ccc6f74e6d85cf88f22e1ab8b6`: `MLmodel`, `data/`, `input_example.json`, `serving_input_example.json`, `requirements.txt`, `conda.yaml`, `python_env.yaml`). System metrics: `system/cpu_utilization_percentage`, `system/system_memory_usage_*`, `system/disk_*`, `system/network_*`. Lineage: input `features_{train,validation,test}` di tipo `delta_table` + tag `input.train = workspace.propensity_poc.features_train@v4`.

### Span breakdown (run 882245462791005, step lento attivo)

| task | span | durata (s) | % del trace del task |
|---|---|---:|---:|
| build_dataset | **month_encoding** | **27.72** | **59.7** |
| train_macro | log_model | 12.66 | 17.6 |
| train_sub | log_model | 8.68 | 12.5 |
| train_sub | epoch_4 | 7.64 | 11.0 |
| train_macro | epoch_6 | 7.62 | 10.6 |
| train_macro | load_data | 7.19 | 10.0 |

### Diff dopo il "fix" (run 1121835038565591 vs 882245462791005)

| task | span | prima (s) | dopo (s) | delta (s) |
|---|---|---:|---:|---:|
| build_dataset | month_encoding | 27.72 | 0.00 | −27.72 |

`build_dataset` passa da 81 s a 56 s; metriche di qualità identiche (seed fissi) → il fix è sicuro. Prossimi candidati visibili dal breakdown: `log_model` (~9–13 s) e la variabilità delle epoche (2–8 s, CPU serverless condivisa).

## System tables (Free Edition)

Gli schemi `system.{access, ai, ai_gateway, billing, compute, information_schema, lakeflow, mlflow, query, serving, sharing, storage}` sono **visibili e interrogabili** dal warehouse, ma **tutte le tabelle provate restituiscono 0 righe** (`lakeflow.jobs`, `lakeflow.job_run_timeline`, `lakeflow.job_task_run_timeline`, `billing.usage`, `compute.*`, `query.history`, `access.audit`, `mlflow.runs_latest/run_metrics_history`), anche ~25 min dopo il primo run (latenza o non popolate in Free Edition). Per questo la dashboard legge da tabelle Delta scritte dal job stesso (`task_timings`, `step_timings`, `run_metrics`). In un workspace Databricks a pagamento (Premium/Enterprise) le stesse query possono puntare a `system.lakeflow.job_task_run_timeline` e `system.mlflow.*`.

## Limiti Free Edition incontrati e workaround

| Problema | Workaround |
|---|---|
| Solo serverless, nessun cluster classico/GPU/ML Runtime | job serverless con `environments` (env v6, Python 3.12) |
| `torch` **non** preinstallato nell'env CPU v6 (la doc elenca torch, ma non è importabile nell'env CPU) | extra `train` (`torch==2.8.0`) in [pyproject.toml](pyproject.toml), installato solo dall'environment `torch` (train/inference) via `../dist/*.whl[train]` |
| Serverless gira su **aarch64**: wheel CPU x86 rifiutata; i marker `; platform_machine == …` non vengono rispettati | `torch` da PyPI: su aarch64 è già CPU-only (~100 MB) |
| `spark_python_task` serverless esegue gli script via `exec` (`__file__` non definito, import tra file fragili) | package installabile + `python_wheel_task` con entry point: import normali, nessun hack su `sys.path` |
| `mlflow.pytorch.log_model` a volte fallisce con `PermissionError /tmp/repl_tmp_data/...` | patch difensiva di `mlflow.utils.file_utils._get_tmp_dir` (fallback al tempdir standard) + retry automatico del task |
| Trace persi: l'export asincrono non fa in tempo prima dell'uscita del processo | `MLFLOW_ENABLE_ASYNC_TRACE_LOGGING=false` |
| Profiling dataset Spark in `log_input` fallisce (RDD non supportati su serverless) | solo warning; nome/versione/digest della tabella vengono comunque registrati |
| Dipendenze inline nello YAML, duplicate tra locale e serverless | dipendenze solo in `pyproject.toml`: la wheel le porta con sé; il bundle riscrive `../dist/*.whl[extra]` nel path della wheel caricata. Versione dinamica obbligatoria, altrimenti il serverless riusa l'environment in cache con codice vecchio |
| System tables vuote | telemetria scritta dal job in Delta |
| Quote giornaliere / warehouse 2X-Small | dati piccoli (135k righe, 15k da scorare); ~6 min per run |

In un workspace Databricks a pagamento (Premium/Enterprise) invece: cluster classici e GPU, ML Runtime (torch preinstallato), job cluster dimensionabili, system tables popolate (costi per job/task via `system.billing.usage`), policy/permessi di team.
