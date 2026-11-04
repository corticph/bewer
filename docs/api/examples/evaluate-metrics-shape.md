Give me an OpenAPI spec and an example request/response pair for a REST API for BeWER.

It must implement a `/metrics` endpoint that computes and returns a selection of configurable metrics aggregated over a list of reference/hypothesis pairs. 
It must also optionally return the alignment(s) that was(were) used to compute the metrics (each metric is configurable with its own alignment).

I want the API

I want a maximalist API for this that exposes as much of its functionality as is possible.

------

## /metrics

Here is a detailed explanation by example of the request and response structure for the `/metrics` endpoint.

**Request** - 

Minimal - covering the bare minimum configuration for the `/metrics` endpoint
```jsonc
{
  "config": "base",
  "pairs": [  // required, list of at least one reference-hypothesis pair to evaluate
    {
      "id": "<some client-provided unique id>",
      "reference": "...",
      "hypothesis": "..."
    }
  ],
  "metrics": [  // required, list of at least one metric to compute
    {
      "id": "<some client-provided unique id>",
      "type": "wer",
    }
  ]
}
```

Maximal - covering most of the available configuration options for the `/metrics` endpoint
```jsonc
{
  "config": "base",
  "pairs": [  // required, the list of at least one reference-hypothesis pair data to evaluate
    {
      "id": "<some client-provided unique id>",
      "reference": "...",
      "hypothesis": "...",
    },
  ],
  "metrics": [  // required, list of at least one metric to compute
    {
      "id": "<some client-provided unique id>",  // required, unique ID given by the client for referencing in response
      "type": "wer",  // required, specifies that this metric is of type wer
      "params": {
        "confidence_interval": { "seed": 42 },  // optional, returns boostrapped CI for this metric if provided,
        "alignment": "levenshtein",  // optional, for all metrics, specifies which alignment to use for this metric (only "levenshtein" is currently supported)
        "pipeline": {  // optional, specifies the text processing pipeline for this metric
          "tokenization": "default",  // optional, specifies how text should be tokenized before computing this metric, defaults according to the metric type
          "normalization": "cased"  // optional, specifies how text should be normalized before computing this metric, defaults according to the metric type
        },
      },
    },
    {
      "id": "<some client-provided unique id>",
      "type": "cer",
    },
    {
      "id": "<some client-provided unique id>",
      "type": "keyterm_recall",
      "params": {
        "vocabulary": "orthographically_complex",  // required for keyterm type metrics, specifies the vocabulary to use for this keyterms metric
        "pipeline": {
          "tokenization": "keyterm"
        },
      },
    },
    {
      "id": "<some client-provided unique id>",
      "type": "keyterm_precision",
      "params": {
        "vocabulary": "orthographically_complex",  // required for keyterm type metrics, specifies the vocabulary to use for this keyterms metric, this vocabulary is built-in.
        "pipeline": {
          "tokenization": "keyterm"
        },
      },
    },
    {
      "id": "<some client-provided unique id>",
      "type": "keyterm_f1",
      "params": {
        "vocabulary": "drugs",  // this vocabulary is defined by a list of terms in the "vocabularies" section.
        "pipeline": {
          "tokenization": "keyterm"
        },
      },
    },
    {
      "id": "<some client-provided unique id>",
      "type": "keyterm_f1",
      "params": {
        "vocabulary": "procedures",  // this vocabulary is defined by a reference to a reference to a /vocabulary in the "vocabularies" section.
        "pipeline": {
          "tokenization": "keyterm"
        },
      },
    },

    {
      "id": "<some client-provided unique id>",
      "type": "insertion_rate",
    }
  ],
  "vocabularies": {  // optional, global vocabularies for keyterms
    "drugs": { "terms": ["aspirin", "ibuprofen"] },
    "procedures": { "vocabulary_id": "<some vocabulary id from /vocabularies endpoint>" }
  },
  "return_pairs": true,  // optional, default false, include per-example metrics in the response (the `pairs.metrics` array). Large, therefore optional
  "return_alignments": true,  // optional, default false, include per-pair alignment in the response (the pairs.alignment array). Large, therefore optional
}
```


**Response**

Minimal - covering the bare minimum configuration for the `/metrics` endpoint

```jsonc
{
  "config": "base",
  "aggregate": [
    {
      "micro": { /* AggregateResult — same shape as "pairs.metrics"[i] below but micro-aggregated across all pairs i */ },
      "macro": { /* AggregateResult — same shape as "pairs.metrics"[i] below but macro-aggregated across all pairs i */ }
    }
  ],
  "metrics": [
    {
      "type": "wer",
      "name": "wer",
      "params": {
        "alignment": "levenshtein",
        "confidence_interval": { "seed": 42, "num_samples": 1000 },
        "pipeline": {
          "standardization": "default",  // Would this resolve to a name different from 'default' for a given metric like WER
          "tokenization": "default",
          "normalization": "default"
        },
      },
    },
  ]
}
```

Maximal - covering most of the available configuration options for the `/metrics` endpoint

```jsonc
{
  "config": "base",
  "aggregate": {
    "micro": { /* AggregateResult — same shape as "pairs.metrics"[i] below but micro-aggregated across all pairs i */ },
    "macro": { /* AggregateResult — same shape as "pairs.metrics"[i] below but macro-aggregated across all pairs i */ }
  },
  "metrics": [  // list of fully resolved metrics configuration objects (same shape as the request "metrics" array but with all defaults applied)
    {
      "name": "wer",
      "type": "wer",
      "params": {
        "alignment": "levenshtein",
        "pipeline": {
          "standardization": "default",
          "tokenization": "default",
          "normalization": "cased"
        }
      }
    },
    ...
  ],
  "pairs": [  // list of individual prediction-reference pairs with their computed metrics and alignments (returned only if return_pairs is true)
    {
      "metrics": [  // list of fully resolved metrics for this pair
        {
          "name": "wer",
          "value": 0.25,
          "num_edits": 3,
          "ref_length": 12
        },
        {
          "name": "cer",
          "value": 0.1,
          "values": {
            "num_edits": 2,
            "ref_length": 20,
          },
        },
        {
          "name": "keyterms:orthographically_complex",
          "values": {
            "recall": 0.5,
            "precision": 0.4,
            "f1": 0.4444,
            "num_matches": 2,
            "num_false_positives": 3,
            "num_ref_terms": 4
          },
        },
        {
          "name": "keyterms:punctuation_symbols",
          "recall": {"value": 0.7, "num_matches": 3, "num_ref_terms": 4},
          "precision": {"value": 0.5, "num_matches": 2, "num_false_positives": 2},
          "f1": {"value": 0.5833}
        },
        {
          "name": "keyterms:symptoms",
          "recall": {"value": 0.6, "num_matches": 3, "num_ref_terms": 5},
          "precision": {"value": 0.5, "num_matches": 3, "num_false_positives": 3},
          "f1": {"value": 0.5455}
        },
        {
          "name": "keyterms:symptoms:relaxed",
          "recall": {"value": 0.7, "num_matches": 4, "num_ref_terms": 5},
          "precision": {"value": 0.6, "num_matches": 3, "num_false_positives": 2},
          "f1": {"value": 0.6364}
        },
        {
          "name": "keyterms:drugs",
          "recall": {"value": 0.8, "num_matches": 4, "num_ref_terms": 5},
          "precision": {"value": 0.6667, "num_matches": 4, "num_false_positives": 2},
          "f1": {"value": 0.7273}
        },
        {
          "name": "insertion_rate",
          "value": 0.5,
          "num_insertions": 2,
          "ref_length": 4
        }
      ],
      "alignments": {  // alignment information for this pair (returned only if return_alignments is true)
        "levenshtein": [ /* list of alignment operations for Levenshtein distance, same shape as returned by the /alignment endpoint */ ]
      }
    },
    ...
  ],
}
```

Here are my thoughts on this structure so far:

1. We will allow optionally returning per-pair metrics and alignments in the response, controlled by the `return_pairs` and `return_alignments` flags in the request.
2. The `type` field for each metric is required and specifies the type of metric to compute, such as "wer", "cer", or "keyterms".
3. Metrics may include (optional) parameters specific to the metric type, such as `alignment` for edit distance metrics (wer, cer, keyterms) or `cer_threshold` for relaxed variations of keyterms metrics.
4. The `alignment` field for each metric is optional and specifies which alignment to use for this metric. Currently, only "levenshtein" is supported. Other alignment methods may be added in the future.
5. The `name` field for each metric is optional and allows the client to provide a unique identifier for the metric in the response. If not provided, it defaults to a string constructed from the metric type and its parameters, in the format "<type>:<parameter1>:<parameter2>:...". It is always included in the response for easy reference.
6. The `vocabularies` object in the request allows defining custom vocabularies for keyterms metrics, which can then be referenced in the `metrics` array using the `vocabulary` field. Built-in vocabularies like `symbolic_punctuation` and `orthographically_complex` can be used without defining them in the `vocabularies` object.
7. The `standardization` field for each metric is optional and specifies how text should be standardized before computing this metric. If not provided, it defaults according to the metric `type`.
8. The `tokenization` field for each metric is optional and specifies how text should be tokenized before computing this metric. If not provided, it defaults according to the metric `type`.
9. The `normalization` field for each metric is optional and specifies how text should be normalized before computing this metric. If not provided, it defaults according to the metric `type`.


## /alignment

 Example: POST /v1/alignment

 **Request** (token-level Levenshtein on one pair):

 ```json
{
  "config": "base",
  "alignment": "levenshtein",
  "pairs": [
    { "id": "D3", "reference": "it is a dry cough today", "hypothesis": "its a dry cough to day" }
  ]
}
 ```

 **Response** — 7 ops, 3 matches / 2 substitutions / 1 insertion / 1 deletion / 4 edits (all values from the live probe):

 ```json
{
  "config": "base",
  "alignment": "levenshtein",
  "pipeline": { "standardization": "default", "tokenization": "default", "normalization": "default" },
  "pairs": [
    {
      "id": "D3",
      "num_matches": 3,
      "num_substitutions": 2,
      "num_insertions": 1,
      "num_deletions": 1,
      "num_edits": 4,
      "ops": [
        { "type": "SUBSTITUTE", "ref": "it", "hyp": "its", "ref_token_idx": 0, "hyp_token_idx": 0, "ref_span": [0, 2], "hyp_span": [0, 3], "hyp_left_partial": false, "hyp_right_partial": false, "ref_left_partial": false, "ref_right_partial": false },
        { "type": "DELETE", "ref": "is", "hyp": null, "ref_token_idx": 1, "hyp_token_idx": null, "ref_span": [3, 5], "hyp_span": null, "hyp_left_partial": false, "hyp_right_partial": false, "ref_left_partial": false, "ref_right_partial": false },
        { "type": "MATCH", "ref": "a", "hyp": "a", "ref_token_idx": 2, "hyp_token_idx": 1, "ref_span": [6, 7], "hyp_span": [4, 5], "hyp_left_partial": false, "hyp_right_partial": false, "ref_left_partial": false, "ref_right_partial": false },
        { "type": "MATCH", "ref": "dry", "hyp": "dry", "ref_token_idx": 3, "hyp_token_idx": 2, "ref_span": [8, 11], "hyp_span": [6, 9], "hyp_left_partial": false, "hyp_right_partial": false, "ref_left_partial": false, "ref_right_partial": false },
        { "type": "MATCH", "ref": "cough", "hyp": "cough", "ref_token_idx": 4, "hyp_token_idx": 3, "ref_span": [12, 17], "hyp_span": [10, 15], "hyp_left_partial": false, "hyp_right_partial": false, "ref_left_partial": false, "ref_right_partial": false },
        { "type": "INSERT", "ref": null, "hyp": "to", "ref_token_idx": null, "hyp_token_idx": 4, "ref_span": null, "hyp_span": [16, 18], "hyp_left_partial": false, "hyp_right_partial": false, "ref_left_partial": false, "ref_right_partial": false },
        { "type": "SUBSTITUTE", "ref": "today", "hyp": "day", "ref_token_idx": 5, "hyp_token_idx": 5, "ref_span": [18, 23], "hyp_span": [19, 22], "hyp_left_partial": false, "hyp_right_partial": false, "ref_left_partial": false, "ref_right_partial": false }
      ]
    }
  ]
}
 ```

**Response** — Same pair with "alignment": "error_align" — partial-word alignment, 6 ops, 3 matches / 3 substitutions / 0 insertions / 0 deletions / 3 edits; note the hyp_token_idx: null throughout and the partial-crop flags:

 ```json
{
  "config": "base",
  "alignment": "error_align",
  "pipeline": { "standardization": "default", "tokenization": "default", "normalization": "default" },
  "pairs": [
    {
      "id": "D3",
      "num_matches": 3,
      "num_substitutions": 3,
      "num_insertions": 0,
      "num_deletions": 0,
      "num_edits": 3,
      "ops": [
        { "type": "SUBSTITUTE", "ref": "it", "hyp": "it", "ref_token_idx": 0, "hyp_token_idx": null, "ref_span": [0, 2], "hyp_span": [0, 2], "hyp_left_partial": false, "hyp_right_partial": true, "ref_left_partial": false, "ref_right_partial": false },
        { "type": "SUBSTITUTE", "ref": "is", "hyp": "s", "ref_token_idx": 1, "hyp_token_idx": null, "ref_span": [3, 5], "hyp_span": [2, 3], "hyp_left_partial": true, "hyp_right_partial": false, "ref_left_partial": false, "ref_right_partial": false },
        { "type": "MATCH", "ref": "a", "hyp": "a", "ref_token_idx": 2, "hyp_token_idx": null, "ref_span": [6, 7], "hyp_span": [4, 5], "hyp_left_partial": false, "hyp_right_partial": false, "ref_left_partial": false, "ref_right_partial": false },
        { "type": "MATCH", "ref": "dry", "hyp": "dry", "ref_token_idx": 3, "hyp_token_idx": null, "ref_span": [8, 11], "hyp_span": [6, 9], "hyp_left_partial": false, "hyp_right_partial": false, "ref_left_partial": false, "ref_right_partial": false },
        { "type": "MATCH", "ref": "cough", "hyp": "cough", "ref_token_idx": 4, "hyp_token_idx": null, "ref_span": [12, 17], "hyp_span": [10, 15], "hyp_left_partial": false, "hyp_right_partial": false, "ref_left_partial": false, "ref_right_partial": false },
        { "type": "SUBSTITUTE", "ref": "today", "hyp": "to day", "ref_token_idx": 5, "hyp_token_idx": null, "ref_span": [18, 23], "hyp_span": [16, 22], "hyp_left_partial": false, "hyp_right_partial": false, "ref_left_partial": false, "ref_right_partial": false }
      ]
    }
  ]
}
 ```
