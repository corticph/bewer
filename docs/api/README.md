# BeWER REST API specification

The OpenAPI 3.1 spec lives in `openapi.yaml`; request/response examples with real, registry-verified values live in `examples/`. All tooling is run from the repository root (or `docs/api/` with adjusted paths).

## Contract at a glance

Base URL: `http://localhost:8000/v1` (local development server; no deployed host exists yet). All paths are relative to it.

| Method | Path | Purpose |
|---|---|---|
| GET | `/v1/configs` | List config presets. |
| GET | `/v1/configs/{config_name}` | Get one config: stage names and built-in vocabularies. |
| GET | `/v1/metrics` | List metric types, resolved against `?config=`. Each entry carries a JSON Schema for its `params`. |
| GET | `/v1/metrics/{metric_type}` | Get one metric type, resolved against `?config=`. |
| POST | `/v1/evaluations` | Compute metrics for a set of examples. |

Request: `config` (registry preset), `examples` (ref/hyp pairs; `example_id` on all or none), `metrics` (each: `metric_id` optional client id, `type`, `params` — the flattened pipeline stages, `alignment`, `confidence_interval`, and type-specific parameters all under `params`; unknown fields rejected), `vocabularies` (inline `terms`, or `vocabulary_ids` referencing the external vocabularies service).

Response: `metrics[]` (fully resolved configurations) and `aggregated.micro[]` (lean results: `metric_id` + `value` — null without a main value or when undefined — + `values` — always present, possibly empty — plus `confidence_interval` when requested). Resolve `metric_id` against `metrics[]`. Setting `return_metrics_per_example` or `return_alignments` (independent flags) adds `per_example[]`, one element per request example with `example_id`. `return_metrics_per_example` adds the example's `metrics[]` (request metric order). `return_alignments` adds the example's `alignments` map plus a top-level `alignments` map: one entry per *distinct* alignment config (algorithm and three stages) under an opaque id, listing the `metric_ids` that use it. Per-example alignments are keyed by the same ids. A metric type's `supported_alignments` are the alignment metrics that BeWER's dependency graph reaches from it (`Metric.dependencies()`); types without any (`wer`, `cer`, `dataset_summary`) reject `params.alignment` and appear in no alignment entry. The reserved stage name `none` skips standardization or normalization; it maps one-to-one to BeWER's reserved `none` stages. Errors are RFC 9457 `application/problem+json` with a `code` field (400 malformed, 413 too large, 422 semantic, 429, 500, 502/503 vocabularies service).

Metric types are BeWER registry names, so the service passes them through unmapped (e.g. `wer`, `punctuation_error_rate`, `dataset_summary`). Two API names differ from BeWER: the param `vocabulary` (BeWER `vocab`) and the value `num_false_positives` (BeWER `num_fp`). Key-term metrics are flat first-class types (`key_term_recall`, `key_term_precision`, `key_term_fscore`, `key_term_error_rate`, `relaxed_key_term_recall`, `key_term_fpr`, `key_term_cer`). Orthographically-complex term metrics are regular key-term metrics with the `orthographically_complex_terms` vocabulary plus the `orthographically_complex_term` tokenizer and `cased` normalizer overrides.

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

A clean run ends with `Woohoo! Your API description is valid.` The spec currently carries **2 known warnings**, both waived:

- `operation-4xx-response` on `GET /configs`: a static listing with no client-controlled input, so no 4xx is honestly reachable. We waive it rather than document a fabricated error.
- `no-server-example.com` on `servers`: the `localhost` URL is intentional. It is the local development server until a deployed host exists.

Any *new* warning or error should be fixed or consciously waived before committing.

## Verify the examples

The example files are hand-written but every value in them must equal live BeWER computation. `verify_examples.py` recomputes all values, intervals, and alignments from `examples/post_evaluations_request.jsonc` and diffs them against `examples/post_evaluations_response.jsonc`. It also checks each catalog entry in `examples/get_metrics_response.jsonc`: the type is a BeWER registry name, and `supported_alignments` and the `alignment` param match BeWER's dependency graph:

```bash
poetry run python docs/api/verify_examples.py
```

Expected: `FAILED: none` (exit 0). The count varies with the request; a failure names the exact field that drifted. Fix the *example* (or the spec) — never the check.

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

Rebuild after spec edits; Redoc renders all paths, schemas, and the RFC 9457 error model. `preview-docs` is the best fit while iterating (rebuilds on save); `make docs`/`run_docs` match the repo's other Make targets. (Wire `components.examples` into the spec if you want the example payloads rendered inside the docs page.)

## Mock the API

```bash
npx @stoplight/prism-cli mock -p 4013 docs/api/openapi.yaml
```

Then exercise it (Prism mounts paths at root, ignoring the `servers` URL — hit `/evaluations`, not `/v1/evaluations`):

```bash
curl -X POST localhost:4013/evaluations \
  -H 'Content-Type: application/json' \
  -d '{"examples":[{"reference":"a","hypothesis":"b"}],"metrics":[{"type":"wer","params":{}}]}'

# force a specific response code (validation shapes):
curl -X POST localhost:4013/evaluations -H 'Prefer: code=422' ...
```

What Prism is for: request validation against the schema (live 422 with a JSON pointer when something's off) and response *shape* inspection. What it is not for: value realism — mocked values are schema-shaped fakes (`"config": "string"`, `value: 0`). Real values live in the `examples/` files and are guaranteed by the verification step above. Note: the curl above sends no `metric_id` — that's valid; the server generates one (a UUID) and echoes it on every result element, so `aggregated.micro[].metric_id` and `metrics[].metric_id` come back populated.

## Workflow

1. Edit `openapi.yaml` (and the example files if the contract changed). Schemas are declared abstract-to-detailed: documents first, then their parts in nesting order, so a reader meets each definition before its first use; preserve that order when adding schemas.
2. `npx @redocly/cli lint docs/api/openapi.yaml` — must pass with only the known waiver.
3. `poetry run python docs/api/verify_examples.py` — must print `FAILED: none`.
4. `make docs` to refresh `docs/api/api-docs.html` — the rendered bundle must track the spec. The bundle is gitignored, so staleness is invisible to git; this step is guarded by the freshness check below.
5. `prism mock` for interactive shape checks if wanted.
6. Commit spec and examples together; the examples are part of the contract.

## TODO

1. [x] Add `return_metrics_per_example` flag to control whether per-example metrics are included in the response for POST /evaluations.
2. [x] Add `return_alignments` flag to control whether per-metric, per-example alignment details are included in the response for POST /evaluations.
3. Add POST /alignment endpoint to compute alignments between reference and hypothesis examples.
4. Add GET /alignment endpoint to retrieve metadata on available alignments algorithms.
5. Async evaluation jobs for requests beyond the synchronous size caps; the 413 `request_too_large` problem would point there. `POST /evaluations` stays synchronous.
   - `POST /evaluations/jobs`: submit an `EvaluationRequest`; returns 202 with `Location: /v1/evaluations/jobs/{job_id}`.
   - `GET /evaluations/jobs/{job_id}`: job status (queued, running, succeeded, failed; failure as a problem object).
   - `GET /evaluations/jobs/{job_id}/result`: the same `EvaluationResponse` as `POST /evaluations`.

   Requires server-side persistence of request and result, which the API currently disclaims; define retention and deletion for patient text first.
6. [x] BeWER ([corticph/bewer#113](https://github.com/corticph/bewer/pull/113)): reserved `none` standardizer and normalizer replace the metric param `normalized`, matching the API's `none` stages.
7. [x] BeWER ([corticph/bewer#112](https://github.com/corticph/bewer/pull/112)): `RegexExtractor` vocabularies (e.g. `orthographically_complex_terms`) are extracted from references *and* hypotheses, so a hallucinated class term (hyp `HbA1c`, absent from every reference) counts as a false positive. `source: extracted` vocabularies are documented accordingly.
8. BeWER: per-metric alignment selection. The catalog derives `supported_alignments` from BeWER's dependency graph ([corticph/bewer#127](https://github.com/corticph/bewer/pull/127)), so each BeWER change below widens the API with no spec change. Today:

   | Types | `supported_alignments` |
   |---|---|
   | `insertion_rate`, `example_insertion_rate` | `levenshtein` (default), `error_align` |
   | `mer`, `wip`, `wil`, `b_wer`, `u_wer`, `key_term_recall`, `key_term_precision`, `key_term_fscore`, `key_term_error_rate`, `key_term_fpr` | `levenshtein` |
   | `relaxed_key_term_recall`, `key_term_cer` | `error_align` |
   | `wer`, `cer`, `punctuation_error_rate`, `dataset_summary` | none |

   Remaining BeWER work:
   - Make the alignment selectable (a `Literal`-typed `alignment` param, as on `insertion_rate`) on the fixed types: `levenshtein` default, `error_align` for the relaxed key-term pair.
   - Give `wer` and `cer` an alignment dependency instead of a direct edit count, so they can share and return the alignment.
9. Plan PER on the shared alignment: today `punctuation_error_rate` uses its own Levenshtein editops over punctuation-masked tokens (corticph/bewer#92) and accepts no `alignment`. Decide how it should consume the shared Levenshtein alignment, and whether `error_align` can support it.
