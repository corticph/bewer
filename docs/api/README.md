# BeWER REST API specification

The OpenAPI 3.1 spec for the `/metrics` endpoint lives in `openapi.yaml`; request/response examples with real, registry-verified values live in `examples/`. All tooling is run from the repository root (or `docs/api/` with adjusted paths).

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

The example files are hand-written but every value in them must equal live BeWER computation. The verification script (kept in this README, not a committed script) re-computes all values and diffs against `examples/metrics_response.jsonc`:

```bash
poetry run python - <<'PYEOF'
import json, pathlib, re

def strip_comments(text):
    # jsonc -> json: drop // comments (our files never use // inside strings)
    return re.sub(r"^\s*//.*$", "", text, flags=re.M)

d = pathlib.Path("docs/api/examples")
req = json.loads(strip_comments((d / "metrics_request.jsonc").read_text()))
resp = json.loads(strip_comments((d / "metrics_response.jsonc").read_text()))

from bewer.core.dataset import Dataset
from bewer.key_term.vocabulary import Vocabulary
from bewer.configs.config import get_config

cfg = get_config(req["config"]).clone()
for name, definition in req.get("vocabularies", {}).items():
    cfg.add_vocabulary(Vocabulary(name, terms=definition["terms"]))
ds = Dataset(config=cfg)
for ex in req["examples"]:
    ds.add(ex["reference"], ex["hypothesis"])

# Registry metric for each API type (keyterm family mapping)
REGISTRY = {
    "wer": lambda p: ds.metrics.get("wer")(**p),
    "cer": lambda p: ds.metrics.get("cer")(**p),
    "insertion_rate": lambda p: ds.metrics.get("insertion_rate")(alignment=p["alignment"], **{k: v for k, v in p.items() if k != "alignment"}),
    "keyterm_recall": lambda p: ds.metrics.get("ktr")(vocab=p["vocabulary"], **{k: v for k, v in p.items() if k not in ("vocabulary", "alignment", "standardization", "tokenization", "normalization", "confidence_interval")}),
    "keyterm_precision": lambda p: ds.metrics.get("ktp")(vocab=p["vocabulary"], **{k: v for k, v in p.items() if k not in ("vocabulary", "alignment", "standardization", "tokenization", "normalization", "confidence_interval")}),
    "keyterm_fscore": lambda p: ds.metrics.get("ktf")(vocab=p["vocabulary"], **{k: v for k, v in p.items() if k not in ("vocabulary", "alignment", "standardization", "tokenization", "normalization", "confidence_interval")}),
}

checks, failed = 0, []
ids = [m["metric_id"] for m in req["metrics"]]
if [m["metric_id"] for m in resp["metrics"]] != ids:
    failed.append("metrics[] id echo")
if [m["metric_id"] for m in resp["aggregated"]["micro"]] != ids:
    failed.append("aggregated.micro id echo")
for spec in req["metrics"]:
    p = spec["params"]
    m = REGISTRY[spec["type"]](p)
    result = resp["aggregated"]["micro"][ids.index(spec["metric_id"])]
    if m.value != result["value"]:
        failed.append(f'{spec["metric_id"]} value')
    if "ci" in p and p["ci"]:
        pass
    ci_req = p.get("confidence_interval")
    if ci_req:
        ci = m.compute_confidence_interval(
            n_resamples=ci_req.get("num_samples", 1000),
            seed=ci_req.get("seed"),
        )
        ci_resp = result.get("confidence_interval")
        if not (ci.low == ci_resp["low"] and ci.high == ci_resp["high"]):
            failed.append(f'{spec["metric_id"]} CI')
    for k, v in result.get("values", {}).items():
        if getattr(m, k) != v:
            failed.append(f'{spec["metric_id"]}.{k}')
    checks += 3
print(f"checks: {len(ids) * 3 + 2} run | FAILED: {failed if failed else 'none'}")
PYEOF
```

Expected: `FAILED: none`. The count varies with the request; a failure names the exact field that drifted. Fix the *example* (or the spec) — never the check.

When the verification environment breaks (fresh venvs without `bewer`), run from the **main checkout**, not a worktree: `poetry run` resolves the project and its installed package there.

## Render the docs

```bash
npx @redocly/cli build-docs docs/api/openapi.yaml -o /tmp/bewer-api-docs.html && open /tmp/bewer-api-docs.html
```

Rebuild after spec edits; Redoc renders all paths, schemas, and the RFC 7807 error model. (Wire `components.examples` into the spec if you want the example payloads rendered inside the docs page.)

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

What Prism is for: request validation against the schema (live 422 with a JSON pointer when something's off) and response *shape* inspection. What it is not for: value realism — mocked values are schema-shaped fakes (`"config": "string"`, `value: 0`). Real values live in the `examples/` files and are guaranteed by the verification step above.

## Workflow

1. Edit `openapi.yaml` (and the example files if the contract changed).
2. `npx @redocly/cli lint docs/api/openapi.yaml` — must pass with only the known waiver.
3. Run the verification script — must print `FAILED: none`.
4. `build-docs` if you want to eyeball the rendered result; `prism mock` for interactive shape checks.
5. Commit spec and examples together; the examples are part of the contract.

## File map

```
docs/api/
├── README.md                              # this file
├── openapi.yaml                           # canonical spec (POST /metrics + GET catalog)
└── examples/
    ├── metrics_request.jsonc              # maximal request (vocab, keyterm family, CI)
    ├── metrics_response.jsonc             # real values, registry-verified
    ├── evaluate-metrics-shape.md         # design notes (not API documentation)
    └── inactive/                          # examples for endpoints pending reintroduction
        ├── alignment_levenshtein_request.jsonc
        ├── alignment_levenshtein_response.jsonc
        └── alignment_error_align_response.jsonc
```
