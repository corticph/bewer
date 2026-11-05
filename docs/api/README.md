# BeWER REST API specification

The OpenAPI 3.1 spec for the `/metrics` endpoint lives in `openapi.yaml`; request/response examples with real, registry-verified values live in `examples/`. All tooling is run from the repository root (or `docs/api/` with adjusted paths).

## Contract at a glance

Single compute endpoint, `POST /metrics` (plus `GET /metrics` for the metric-type catalog). Request: `config` (registry preset), `examples` (ref/hyp pairs), `metrics` (each: `metric_id` optional client id, `type`, `params` — the flattened pipeline stages, `alignment`, `confidence_interval`, and type-specific parameters all under `params`), `vocabularies` (inline `terms`, or `vocabulary_ids` referencing the external vocabularies service).

Response: `metrics[]` (fully resolved configurations) and `aggregated.micro[]` (lean results: `metric_id` + `value` + `values` — always present, possibly empty — plus `confidence_interval` when requested). Results carry no config; resolve `metric_id` against `metrics[]`. With `return_metrics_per_example: true`, `per_example[]` adds one element per request example — `example_id` + nested `metrics[]` (lean results, request metric order). With `return_alignments: true` additionally an `alignments` map per example: one entry per *distinct* alignment (keyed `"<algorithm>@<standardization>:<tokenization>:<normalization>"`), referenced from every metric result's `alignment_id` field — N metrics may share 1..N alignments, deduplicated here. Errors are RFC 7807 `application/problem+json` (400 malformed, 422 semantic).

Keyterm metrics are flat first-class types (`keyterm_recall`, `keyterm_precision`, `keyterm_fscore`, `keyterm_error_rate`, `keyterm_relaxed_recall`, `keyterm_false_positive_rate`, `keyterm_cer`) — no composite result objects. Orthographically-complex term metrics are regular keyterm metrics with the `orthographically_complex_terms` vocabulary plus the `orthographically_complex_term` tokenizer and `cased` normalizer overrides.

## Tools

| Tool | Purpose | Install |
|---|---|---|
| [@redocly/cli](https://redocly.com/docs/cli/) | Lint the spec; render browsable HTML docs | `npx` (no install needed) |
| [@stoplight/prism-cli](https://github.com/stoplightio/prism) | Mock server: validates requests, returns schema-valid fake responses | `npx` (no install needed) |
| [Poetry env](../../../Makefile) | Runs BeWER to verify example values against live computation | `make install` |

Both npx tools download on first use. If `npx` feels slow, install once: `npm i -g @redocly/cli @stoplight/prism-cli`.

## Lint the spec

Run after every spec edit:

```bash
npx @redocly/cli lint docs/api/openapi.yaml
```

A clean run ends with `Woohoo! Your API description is valid.` The spec currently carries **1 known warning**: `operation-4xx-response` on `GET /metrics` — a static catalog lookup with no client-controlled input, so no 4xx is honestly reachable. We waive it rather than document a fabricated error. Any *new* warning or error should be fixed or consciously waived before committing.

## Verify the examples

The example files are hand-written but every value in them must equal live BeWER computation. The verification script (kept in this README, not a committed script) re-computes all values and diffs against `examples/post_metrics_response.jsonc`:

```bash
poetry run python - <<'PYEOF'
import json, pathlib, re

def strip_comments(text):
    # jsonc -> json: drop // comments, including trailing ones after JSON
    # content. Our files never contain // inside string values.
    out = []
    for line in text.splitlines():
        in_str = False
        res = ""
        i = 0
        while i < len(line):
            c = line[i]
            if c == '"':
                in_str = not in_str
            if not in_str and c == "/" and i + 1 < len(line) and line[i + 1] == "/":
                break
            res += c
            i += 1
        out.append(res.rstrip())
    return "\n".join(out)

d = pathlib.Path("docs/api/examples")
req = json.loads(strip_comments((d / "post_metrics_request.jsonc").read_text()))
resp = json.loads(strip_comments((d / "post_metrics_response.jsonc").read_text()))

from bewer.core.dataset import Dataset
from bewer.key_term.vocabulary import Vocabulary
from bewer.configs.config import get_config

cfg = get_config(req["config"]).clone()
for name, definition in req.get("vocabularies", {}).items():
    if "vocabulary_ids" in definition:
        raise SystemExit(
            f"vocabulary {name!r} uses vocabulary_ids (external service); "
            "inline terms required for live verification"
        )
    cfg.add_vocabulary(Vocabulary(name, terms=definition["terms"]))
ds = Dataset(config=cfg)
for ex in req["examples"]:
    ds.add(ex["reference"], ex["hypothesis"])

# Envelope keys that are not registry params: split out before calling.
ENVELOPE = ("alignment", "confidence_interval", "standardization", "tokenization", "normalization")

# API type -> (registry metric name, params.vocabulary -> registry vocab kwarg)
REGISTRY = {
    "wer": ("wer", None),
    "cer": ("cer", None),
    "insertion_rate": ("insertion_rate", None),
    "keyterm_recall": ("ktr", "vocabulary"),
    "keyterm_precision": ("ktp", "vocabulary"),
    "keyterm_fscore": ("ktf", "vocabulary"),
}

# API values key -> registry attribute name, where they differ
# API name -> implementation attribute where they differ
VALUE_NAMES = {"num_false_positives": "num_fp"}

checks, failed = 0, []
ids = [m["metric_id"] for m in req["metrics"]]
if [m["metric_id"] for m in resp["metrics"]] != ids:
    failed.append("metrics[] id echo")
if [m["metric_id"] for m in resp["aggregated"]["micro"]] != ids:
    failed.append("aggregated.micro id echo")
if req.get("return_metrics_per_example"):
    ex_ids = [e.get("example_id", str(i)) for i, e in enumerate(req["examples"])]
    per_ex = resp.get("per_example", [])
    if [e["example_id"] for e in per_ex] != ex_ids:
        failed.append("per_example example_id echo")
    for e in per_ex:
        ex_i = ex_ids.index(e["example_id"])
        if [m["metric_id"] for m in e["metrics"]] != ids:
            failed.append(f'per_example {e["example_id"]} metric_id echo')
        for row in e["metrics"]:
            m_i = ids.index(row["metric_id"])
            spec = req["metrics"][m_i]
            name, vocab_key = REGISTRY[spec["type"]]
            registry_params = {k: v for k, v in spec["params"].items() if k not in ENVELOPE}
            if vocab_key:
                registry_params["vocab"] = registry_params.pop(vocab_key)
            em = ds[ex_i].metrics.get(name)(**registry_params)
            checks += 1
            if em.value != row["value"]:
                failed.append(f'per_example {e["example_id"]}/{row["metric_id"]} value')
            for k, v in row.get("values", {}).items():
                checks += 1
                if getattr(em, VALUE_NAMES.get(k, k)) != v:
                    failed.append(f'per_example {e["example_id"]}/{row["metric_id"]}.{k}')
        # alignments: deduplicated map + live op/count verification
        if req.get("return_alignments") and "alignments" in e:
            akey_re = re.compile(r"^(.+)@(.+):(.+):(.+)$")
            for key, a in e["alignments"].items():
                checks += 1
                m = akey_re.match(key)
                alg, std, tok, norm = m.groups()
                if not (alg == a["algorithm"] and std == a["standardization"]
                        and tok == a["tokenization"] and norm == a["normalization"]):
                    failed.append(f'alignments key mismatch {e["example_id"]}/{key}')
                ex_i = ex_ids.index(e["example_id"])
                align = ds[ex_i].metrics.get(alg)(tokenizer=tok).alignment
                ops_live = [dict(op) for op in align.to_dicts()]
                for op in ops_live:
                    op["ref_span"] = list(op["ref_span"]) if op["ref_span"] else None
                    op["hyp_span"] = list(op["hyp_span"]) if op["hyp_span"] else None
                if ops_live != a["ops"]:
                    failed.append(f'alignments ops mismatch {e["example_id"]}/{key}')
                checks += 1
                for ck in ["num_matches", "num_substitutions", "num_insertions", "num_deletions", "num_edits"]:
                    checks += 1
                    if getattr(align, ck) != a[ck]:
                        failed.append(f'alignments count mismatch {e["example_id"]}/{key}.{ck}')
            # metric->key references resolve and are consistent
            for row in e["metrics"]:
                if "alignment_id" in row:
                    checks += 1
                    if row["alignment_id"] not in e["alignments"]:
                        failed.append(f'dangling alignment_id ref {e["example_id"]}/{row["metric_id"]}')
for spec in req["metrics"]:
    p = spec["params"]
    name, vocab_key = REGISTRY[spec["type"]]
    registry_params = {k: v for k, v in p.items() if k not in ENVELOPE}
    if vocab_key:
        registry_params["vocab"] = registry_params.pop(vocab_key)
    m = ds.metrics.get(name)(**registry_params)
    result = resp["aggregated"]["micro"][ids.index(spec["metric_id"])]
    checks += 1
    if m.value != result["value"]:
        failed.append(f'{spec["metric_id"]} value')
    ci_req = p.get("confidence_interval")
    if ci_req:
        checks += 1
        ci = m.compute_confidence_interval(
            n_resamples=ci_req.get("num_samples", 1000),
            seed=ci_req.get("seed"),
        )
        ci_resp = result.get("confidence_interval")
        if not (ci.low == ci_resp["low"] and ci.high == ci_resp["high"]):
            failed.append(f'{spec["metric_id"]} CI')
    for k, v in result.get("values", {}).items():
        checks += 1
        if getattr(m, VALUE_NAMES.get(k, k)) != v:
            failed.append(f'{spec["metric_id"]}.{k}')
print(f"checks: {checks} run | FAILED: {failed if failed else 'none'}")
PYEOF
```

Expected: `FAILED: none`. The count varies with the request; a failure names the exact field that drifted. Fix the *example* (or the spec) — never the check.

### Bundle freshness guard

The rendered bundle (`docs/api/api-docs.html`, gitignored) must not be older than the spec:

```bash
[ docs/api/openapi.yaml -nt docs/api/api-docs.html ] \
  || { echo "STALE BUNDLE: run make docs"; exit 1; }
```

Run it alongside lint in step 2; a failure means the bundle doesn't reflect the committed spec.

When the verification environment breaks (fresh venvs without `bewer`), run from the **main checkout**, not a worktree: `poetry run` resolves the project and its installed package there.

## Render the docs

```bash
make docs                                  # static bundle to docs/api/api-docs.html
make run_docs                             # build + open + prism mock (foreground)
npx @redocly/cli preview-docs docs/api/openapi.yaml   # hot-reload dev server
```

Rebuild after spec edits; Redoc renders all paths, schemas, and the RFC 7807 error model. `preview-docs` is the best fit while iterating (rebuilds on save); `make docs`/`run_docs` match the repo's other Make targets. (Wire `components.examples` into the spec if you want the example payloads rendered inside the docs page.)

## Mock the API

```bash
npx @stoplight/prism-cli mock -p 4013 docs/api/openapi.yaml
```

Then exercise it (Prism mounts paths at root, ignoring the `servers` URL — hit `/metrics`, not `/v1/metrics`):

```bash
curl -X POST localhost:4013/metrics \
  -H 'Content-Type: application/json' \
  -d '{"examples":[{"reference":"a","hypothesis":"b"}],"metrics":[{"type":"wer","params":{}}]}'

# force a specific response code (validation shapes):
curl -X POST localhost:4013/metrics -H 'Prefer: code=422' ...
```

What Prism is for: request validation against the schema (live 422 with a JSON pointer when something's off) and response *shape* inspection. What it is not for: value realism — mocked values are schema-shaped fakes (`"config": "string"`, `value: 0`). Real values live in the `examples/` files and are guaranteed by the verification step above. Note: the curl above sends no `metric_id` — that's valid; the server generates one (a UUID) and echoes it on every result element, so `aggregated.micro[].metric_id` and `metrics[].metric_id` come back populated.

## Workflow

1. Edit `openapi.yaml` (and the example files if the contract changed). Schemas are declared abstract-to-detailed: documents first, then their parts in nesting order, so a reader meets each definition before its first use; preserve that order when adding schemas.
2. `npx @redocly/cli lint docs/api/openapi.yaml` — must pass with only the known waiver.
3. Run the verification script — must print `FAILED: none`.
4. `make docs` to refresh `docs/api/api-docs.html` — the rendered bundle must track the spec. The bundle is gitignored, so staleness is invisible to git; this step is guarded by the freshness check below.
5. `prism mock` for interactive shape checks if wanted.
6. Commit spec and examples together; the examples are part of the contract.

## TODO

1. [x] Add `return_metrics_per_example` flag to control whether per-example metrics are included in the response for POST /metrics.
2. [x] Add `return_alignments` flag to control whether per-metric, per-example alignment details are included in the response for POST /metrics.
3. Add POST /alignment endpoint to compute alignments between reference and hypothesis examples.
4. Add GET /alignment endpoint to retrieve metadata on available alignments algorithms.
