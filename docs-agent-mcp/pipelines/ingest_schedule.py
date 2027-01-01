"""Register the ingest pipelines in Kubeflow Pipelines as recurring runs, or run one now.

    python ingest_schedule.py register --config schedules.json
    python ingest_schedule.py run --config schedules.json --name docs-website
    python ingest_schedule.py run --config schedules.json --name docs-distribution \
        --set collection_name=kubeflow_docs_staging

`register` is what the chart's ingest Job runs after each sync (templates/ingest-schedule-job.yaml):
it compiles the pipelines in this directory, uploads them as a new pipeline version, and
replaces the recurring runs named in the config. Unrelated and retired schedules are left untouched.
Disable a managed schedule explicitly before removing it from the configuration.
Set preserveExisting to true for an additive registration that refuses any replacement.

Config (JSON):

    {
      "experiment": "flo-ingest",
      "schedules": [
        {"name": "docs-website", "pipeline": "docs", "cron": "0 0 2 * * *", "arguments": {}}
      ]
    }

`cron` has six fields (seconds first), as Kubeflow Pipelines expects. `arguments` override
the pipeline's defaults. From a laptop, port-forward first:
kubectl port-forward svc/ml-pipeline 8888:8888 -n kubeflow, then pass --host http://localhost:8888.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

PIPELINES_DIR = Path(__file__).resolve().parent
DEFAULT_HOST = "http://ml-pipeline.kubeflow.svc.cluster.local:8888"

# key in the config -> (source file, pipeline function)
PIPELINES = {
    "docs": ("kubeflow-pipeline.py", "github_rag_pipeline"),
    "issues": ("issues-pipeline.py", "github_issues_rag_pipeline"),
    "code": ("code-pipeline.py", "code_rag_pipeline"),
}


def _check_arguments(arguments):
    if any(any(word in key.lower() for word in ("token", "password", "secret", "github_pat")) for key in arguments):
        raise ValueError("Use Kubernetes secret references for credentials")


def load_config(path: str) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config.get("preserveExisting", False), bool):
        raise ValueError("preserveExisting must be boolean")
    schedules = config.get("schedules") or []
    names = [schedule.get("name") for schedule in schedules]
    if len(set(names)) != len(names) or not all(names):
        raise ValueError("every schedule needs a unique name")
    for schedule in schedules:
        if not isinstance(schedule.get("enabled", True), bool):
            raise ValueError(f"{schedule['name']}: enabled must be boolean")
        if schedule.get("pipeline") not in PIPELINES:
            raise ValueError(f"{schedule['name']}: pipeline must be one of {sorted(PIPELINES)}")
        if len(str(schedule.get("cron", "")).split()) != 6:
            raise ValueError(f"{schedule['name']}: cron needs six fields (seconds first)")
        if not isinstance(schedule.get("arguments", {}), dict):
            raise ValueError(f"{schedule['name']}: arguments must be an object")
        _check_arguments(schedule.get("arguments", {}))
    config.setdefault("experiment", "flo-ingest")
    return config


def compile_pipeline(key: str, out_dir: str) -> str:
    """Compile one pipeline to YAML and return the file path."""
    from kfp import compiler

    file_name, func_name = PIPELINES[key]
    for extra in (PIPELINES_DIR, PIPELINES_DIR / "utils"):
        if str(extra) not in sys.path:
            sys.path.insert(0, str(extra))
    spec = importlib.util.spec_from_file_location(f"flo_ingest_{key}", PIPELINES_DIR / file_name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    package_path = os.path.join(out_dir, f"{key}.yaml")
    compiler.Compiler().compile(pipeline_func=getattr(module, func_name), package_path=package_path)
    return package_path


def upload_version(client, key: str, package_path: str, version: str):
    """Upload the compiled pipeline as a new version of flo-ingest-<key>."""
    pipeline_name = f"flo-ingest-{key}"
    pipeline_id = client.get_pipeline_id(pipeline_name)
    if pipeline_id is None:
        pipeline = client.upload_pipeline(package_path, pipeline_name=pipeline_name)
        pipeline_id = pipeline.pipeline_id
    uploaded = client.upload_pipeline_version(package_path, version, pipeline_id=pipeline_id)
    return pipeline_id, uploaded.pipeline_version_id


def existing_recurring_runs(client, experiment_id: str) -> list:
    runs, token = [], ""
    while True:
        page = client.list_recurring_runs(page_token=token, page_size=100, experiment_id=experiment_id)
        runs.extend(page.recurring_runs or [])
        token = page.next_page_token or ""
        if not token:
            return runs


def register(client, config: dict, version: str) -> None:
    preserve = config.get("preserveExisting", False)
    if not isinstance(preserve, bool):
        raise ValueError("preserveExisting must be boolean")
    experiment = client.create_experiment(config["experiment"])
    experiment_id = experiment.experiment_id

    runs = existing_recurring_runs(client, experiment_id)
    changes = []
    for schedule in config["schedules"]:
        key = schedule["pipeline"]
        name = schedule["name"]
        pipeline_id = client.get_pipeline_id(f"flo-ingest-{key}")
        matching = [run for run in runs if run.display_name == name]
        for run in matching:
            ref = getattr(run, "pipeline_version_reference", None)
            if (
                not pipeline_id
                or getattr(ref, "pipeline_id", None) != pipeline_id
                or not (run.description or "").startswith("flo ingest (")
                or run.mode not in ("ENABLE", "DISABLE")
            ):
                raise ValueError(f"refusing to replace unverified schedule {name}")
        # INGEST_VERSION is the immutable release tag. The upload timestamp varies on retries.
        release = os.environ.get("INGEST_VERSION") or version
        digest = hashlib.sha256(json.dumps([release, schedule], sort_keys=True).encode()).hexdigest()
        description = f"flo ingest ({digest})"
        mode = "ENABLE" if schedule.get("enabled", True) else "DISABLE"
        if len(matching) == 1 and matching[0].description == description and matching[0].mode == mode:
            continue
        if matching and preserve:
            raise ValueError(f"preserveExisting prevents replacement of schedule {name}")
        changes.append((schedule, description, matching))

    with tempfile.TemporaryDirectory() as out_dir:
        versions = {
            key: upload_version(client, key, compile_pipeline(key, out_dir), version)
            for key in sorted({schedule["pipeline"] for schedule, _, _ in changes})
        }

    # Stage replacements disabled. A failure before activation cannot create overlapping triggers.
    replacements = []
    suspended = []
    try:
        for schedule, description, matching in changes:
            pipeline_id, version_id = versions[schedule["pipeline"]]
            created = client.create_recurring_run(
                experiment_id=experiment_id,
                job_name=schedule["name"],
                description=description,
                cron_expression=schedule["cron"],
                max_concurrency=1,
                no_catchup=True,
                params=schedule.get("arguments", {}),
                pipeline_id=pipeline_id,
                version_id=version_id,
                enabled=False,
                enable_caching=False,
            )
            replacements.append((created.recurring_run_id, schedule.get("enabled", True), schedule["name"]))
        for _, _, matching in changes:
            for run in matching:
                if run.mode == "ENABLE":
                    suspended.append((run.recurring_run_id, run.display_name))
                    client.disable_recurring_run(run.recurring_run_id)
        for run_id, enabled, _ in replacements:
            if enabled:
                client.enable_recurring_run(run_id)
    except Exception as activation_error:
        # An activation timeout may mean the new job is already active. Try to
        # disable it if deletion fails. Restore independent schedules even if one
        # cleanup fails, without enabling a pair whose new trigger is uncertain.
        cleanup_errors = set()
        uncertain = set()
        for run_id, enabled, name in replacements:
            try:
                client.delete_recurring_run(run_id)
            except Exception:
                cleanup_errors.add(name)
                if enabled:
                    try:
                        client.disable_recurring_run(run_id)
                    except Exception:
                        uncertain.add(name)
        for run_id, name in suspended:
            if name not in uncertain:
                try:
                    client.enable_recurring_run(run_id)
                except Exception:
                    cleanup_errors.add(name)
        if cleanup_errors:
            raise RuntimeError(f"Review recurring run rollback for {sorted(cleanup_errors)}") from activation_error
        raise

    for _, _, matching in changes:
        for run in matching:
            client.delete_recurring_run(run.recurring_run_id)


def run_once(client, config: dict, name: str, overrides: dict) -> str:
    schedule = next((s for s in config["schedules"] if s["name"] == name), None)
    if schedule is None:
        raise SystemExit(f"no schedule named {name!r}; have {[s['name'] for s in config['schedules']]}")
    arguments = {**schedule.get("arguments", {}), **overrides}
    _check_arguments(arguments)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with tempfile.TemporaryDirectory() as out_dir:
        result = client.create_run_from_pipeline_package(
            pipeline_file=compile_pipeline(schedule["pipeline"], out_dir),
            arguments=arguments,
            run_name=f"{name}-manual-{stamp}",
            experiment_name=config["experiment"],
            enable_caching=False,
        )
    print(f"started run {result.run_id} ({name})")
    return result.run_id


def parse_overrides(pairs: list[str]) -> dict:
    """key=value pairs; values are parsed as JSON when possible (true, 300, "text")."""
    overrides = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise SystemExit(f"--set expects key=value, got {pair!r}")
        try:
            overrides[key] = json.loads(value)
        except json.JSONDecodeError:
            overrides[key] = value
    return overrides


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["register", "run"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--host", default=os.environ.get("KFP_HOST", DEFAULT_HOST))
    parser.add_argument("--name", help="schedule to run (run only)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="argument override (run only)")
    args = parser.parse_args(argv)

    import kfp

    config = load_config(args.config)
    client = kfp.Client(host=args.host)
    if args.command == "register":
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        register(client, config, f"{os.environ.get('INGEST_VERSION', 'dev')}-{stamp}")
    else:
        if not args.name:
            raise SystemExit("run needs --name")
        run_once(client, config, args.name, parse_overrides(args.set))


if __name__ == "__main__":
    main()
