"""Verify the API example payloads against live BeWER computation.

Recomputes every metric value, confidence interval, and alignment in
``examples/post_evaluations_response.jsonc`` from
``examples/post_evaluations_request.jsonc`` and reports each field that differs.
Also checks each ``examples/get_metrics_response.jsonc`` entry's type and
alignments against BeWER's registry and dependency graph.

Usage:
    poetry run python docs/api/verify_examples.py [EXAMPLES_DIR]

Exits 0 and prints ``FAILED: none`` when every check passes; exits 1 otherwise.
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

from bewer.configs.config import get_config
from bewer.core.dataset import Dataset
from bewer.key_term.vocabulary import Vocabulary
from bewer.metrics.base import METRIC_REGISTRY, MetricPropertyType

DEFAULT_EXAMPLES_DIR = pathlib.Path(__file__).parent / "examples"

# API metric types are BeWER registry names. The API's `vocabulary` param is BeWER's `vocab`.
VOCABULARY_PARAM = "vocabulary"

# API value name -> BeWER attribute name, where they differ.
VALUE_NAMES = {"num_false_positives": "num_fp"}

# API stage params; each matches the BeWER metric kwarg of the same name.
STAGES = ("standardizer", "tokenizer", "normalizer")

# API params that are not BeWER metric params.
ENVELOPE = ("alignment", "confidence_interval", *STAGES)

ALIGNMENT_COUNTS = ("num_matches", "num_substitutions", "num_insertions", "num_deletions", "num_edits")


def strip_comments(text: str) -> str:
    """Convert JSONC to JSON by dropping `//` comments outside string values."""
    out = []
    for line in text.splitlines():
        in_str = False
        kept = ""
        for i, c in enumerate(line):
            if c == '"' and (i == 0 or line[i - 1] != "\\"):
                in_str = not in_str
            if not in_str and line[i : i + 2] == "//":
                break
            kept += c
        out.append(kept.rstrip())
    return "\n".join(out)


def load_jsonc(path: pathlib.Path) -> Any:
    return json.loads(strip_comments(path.read_text()))


def build_dataset(req: dict) -> Dataset:
    """Build the dataset the service would build: config clone plus request vocabularies."""
    cfg = get_config(req.get("config", "base")).clone()
    for name, definition in req.get("vocabularies", {}).items():
        if "vocabulary_ids" in definition:
            raise SystemExit(
                f"vocabulary {name!r} uses vocabulary_ids (external service); inline terms required for verification"
            )
        cfg.add_vocabulary(Vocabulary(name, terms=definition["terms"]))
    ds = Dataset(config=cfg)
    for ex in req["examples"]:
        ds.add(ex["reference"], ex["hypothesis"])
    return ds


def stage_kwargs(params: dict) -> dict:
    """Pick the stage params; values (including the reserved `none`) pass through as BeWER kwargs."""
    return {stage: params[stage] for stage in STAGES if stage in params}


def registry_call(spec: dict) -> tuple[str, dict]:
    """Return the BeWER registry name and kwargs for an API metric spec."""
    params = spec.get("params", {})
    kw = {k: v for k, v in params.items() if k not in ENVELOPE}
    kw.update(stage_kwargs(params))
    if VOCABULARY_PARAM in kw:
        kw["vocab"] = kw.pop(VOCABULARY_PARAM)
    return spec["type"], kw


def reachable_alignments(registry_name: str) -> set[str]:
    """Return the alignment metrics BeWER's static dependency graph reaches from a metric type."""
    found: set[str] = set()
    seen = {registry_name}
    stack = [registry_name]
    while stack:
        for edge in METRIC_REGISTRY.metric_classes[stack.pop()].dependencies().values():
            for target in edge.targets or ():
                if edge.type is MetricPropertyType.ALIGNMENT:
                    found.add(target)
                elif target not in seen:
                    seen.add(target)
                    stack.append(target)
    return found


def api_value(api_type: str, metric: Any, src: Any, kw: dict) -> float | None:
    """Return the value the API reports: null where BeWER returns a number for a zero denominator."""
    if api_type in ("wer", "cer", "insertion_rate"):
        undefined = metric.ref_length == 0
    elif api_type == "key_term_recall":
        undefined = metric.num_ref_terms == 0
    elif api_type == "key_term_precision":
        undefined = metric.num_matches + metric.num_fp == 0
    elif api_type == "key_term_fscore":  # denominator is zero iff TP = FN = FP = 0
        kw = {k: v for k, v in kw.items() if k != "beta"}
        recall, precision = src.metrics.get("key_term_recall")(**kw), src.metrics.get("key_term_precision")(**kw)
        undefined = recall.num_ref_terms == 0 and precision.num_matches + precision.num_fp == 0
    else:
        undefined = False
    return None if undefined else metric.value


class Checker:
    """Counts checks and collects the labels of failed ones."""

    def __init__(self) -> None:
        self.count = 0
        self.failed: list[str] = []

    def check(self, ok: bool, label: str) -> None:
        self.count += 1
        if not ok:
            self.failed.append(label)


def check_result(c: Checker, label: str, spec: dict, row: dict, src: Any) -> Any:
    """Check one result row's value and named values against BeWER; return the BeWER metric."""
    name, kw = registry_call(spec)
    metric = src.metrics.get(name)(**kw)
    c.check(api_value(spec["type"], metric, src, kw) == row["value"], f"{label} value")
    for key, value in row.get("values", {}).items():
        c.check(getattr(metric, VALUE_NAMES.get(key, key)) == value, f"{label}.{key}")
    return metric


def live_ops(alignment: Any) -> list[dict]:
    """Render BeWER alignment ops in the API's shape (lowercase types, spans as lists)."""
    ops = [dict(op) for op in alignment.to_dicts()]
    for op in ops:
        op["type"] = op["type"].lower()
        op["ref_span"] = list(op["ref_span"]) if op["ref_span"] else None
        op["hyp_span"] = list(op["hyp_span"]) if op["hyp_span"] else None
    return ops


def check_alignment_configs(c: Checker, resp: dict) -> None:
    """Check top-level alignment configs are distinct and match each listed metric's resolved config."""
    configs = {
        key: (a["algorithm"], a["standardizer"], a["tokenizer"], a["normalizer"])
        for key, a in resp["alignments"].items()
    }
    c.check(len(set(configs.values())) == len(configs), "alignments not deduplicated")
    resolved = {m["metric_id"]: m["params"] for m in resp["metrics"]}
    listed = [mid for a in resp["alignments"].values() for mid in a["metric_ids"]]
    for m in resp["metrics"]:
        uses_alignment = bool(reachable_alignments(m["type"]))
        c.check(("alignment" in m["params"]) == uses_alignment, f"{m['metric_id']} alignment echo")
        c.check(listed.count(m["metric_id"]) == int(uses_alignment), f"{m['metric_id']} alignment listing")
    for key, a in resp["alignments"].items():
        for mid in a["metric_ids"]:
            rp = resolved.get(mid)
            ok = rp is not None and configs[key] == (
                rp.get("alignment", {}).get("algorithm"),
                rp["standardizer"],
                rp["tokenizer"],
                rp["normalizer"],
            )
            c.check(ok, f"alignment {key} lists {mid} with a different config")


def check_per_example(c: Checker, req: dict, resp: dict, ds: Dataset) -> None:
    """Check per_example ids, per-example metric results, and per-example alignments."""
    ids = [m["metric_id"] for m in req["metrics"]]
    specs = dict(zip(ids, req["metrics"]))
    ex_ids = [e.get("example_id", str(i)) for i, e in enumerate(req["examples"])]
    per_example = resp.get("per_example", [])
    c.check([e["example_id"] for e in per_example] == ex_ids, "per_example example_id echo")
    for e in per_example:
        ex = ds[ex_ids.index(e["example_id"])]
        if req.get("return_metrics_per_example"):
            c.check([m["metric_id"] for m in e["metrics"]] == ids, f"per_example {e['example_id']} metric_id echo")
            for row in e["metrics"]:
                check_result(c, f"per_example {e['example_id']}/{row['metric_id']}", specs[row["metric_id"]], row, ex)
        if req.get("return_alignments"):
            c.check(set(e["alignments"]) == set(resp["alignments"]), f"alignment ids mismatch {e['example_id']}")
            for key, a in e["alignments"].items():
                config = resp["alignments"][key]
                alignment = ex.metrics.get(config["algorithm"])(**stage_kwargs(config)).alignment
                label = f"alignments {e['example_id']}/{key}"
                c.check(live_ops(alignment) == a["ops"], f"{label} ops")
                for count in ALIGNMENT_COUNTS:
                    c.check(getattr(alignment, count) == a[count], f"{label}.{count}")


def check_aggregated(c: Checker, req: dict, resp: dict, ds: Dataset) -> None:
    """Check micro-aggregated values and confidence intervals."""
    micro = {r["metric_id"]: r for r in resp["aggregated"]["micro"]}
    for spec in req["metrics"]:
        result = micro[spec["metric_id"]]
        metric = check_result(c, spec["metric_id"], spec, result, ds)
        ci_req = spec.get("params", {}).get("confidence_interval")
        if ci_req:
            ci = metric.compute_confidence_interval(
                level=ci_req.get("level", 0.95),
                n_resamples=ci_req.get("num_samples", 1000),
                seed=ci_req.get("seed"),
            )
            ci_resp = result.get("confidence_interval") or {}
            c.check((ci.low, ci.high) == (ci_resp.get("low"), ci_resp.get("high")), f"{spec['metric_id']} CI")


def check_catalog(c: Checker, catalog: dict) -> None:
    """Check each catalog entry's type and alignments against BeWER's registry and dependency graph."""
    for entry in catalog["metrics"]:
        label = f"catalog {entry['type']}"
        c.check(entry["type"] in METRIC_REGISTRY.metric_classes, f"{label} not a BeWER registry name")
        if entry["type"] not in METRIC_REGISTRY.metric_classes:
            continue
        expected = reachable_alignments(entry["type"])
        c.check(set(entry["supported_alignments"]) == expected, f"{label} supported_alignments")
        alignment = entry["params_schema"]["properties"].get("alignment")
        c.check((alignment is not None) == bool(expected), f"{label} alignment param presence")
        if alignment is not None:
            enum = alignment["properties"]["algorithm"]["enum"]
            c.check(set(enum) == expected, f"{label} alignment enum")


def main(examples_dir: pathlib.Path) -> int:
    req = load_jsonc(examples_dir / "post_evaluations_request.jsonc")
    resp = load_jsonc(examples_dir / "post_evaluations_response.jsonc")
    catalog = load_jsonc(examples_dir / "get_metrics_response.jsonc")

    c = Checker()
    check_catalog(c, catalog)
    ids = [m["metric_id"] for m in req["metrics"]]
    c.check([m["metric_id"] for m in resp["metrics"]] == ids, "metrics[] id echo")
    c.check([m["metric_id"] for m in resp["aggregated"]["micro"]] == ids, "aggregated.micro id echo")

    ds = build_dataset(req)
    if req.get("return_metrics_per_example") or req.get("return_alignments"):
        check_per_example(c, req, resp, ds)
    if req.get("return_alignments"):
        check_alignment_configs(c, resp)
    check_aggregated(c, req, resp, ds)

    print(f"checks: {c.count} run | FAILED: {c.failed or 'none'}")
    return 1 if c.failed else 0


if __name__ == "__main__":
    sys.exit(main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_EXAMPLES_DIR))
