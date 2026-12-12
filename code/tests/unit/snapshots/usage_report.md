# Token usage and cost

- Requests in the run: 2.
- Providers: Anthropic, unknown. Models: claude-haiku-5-5, claude-sonnet-5-5, mystery-model.
- Source: the usage ledger written by the run (one record per model call); evaluation calls are the `judge` category.

## Overall

|  | Calls | Input | Output | Cache read | Cache write | Total tokens | Est. cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Run + evaluation | 6 | 4,320 | 660 | 500 | 100 | 5,580 | $0.5129 |

Average per request, run that generated the CSV: 2,340 tokens, $0.2564.
Average per request, evaluation calls: 450 tokens, $0.0001.

## Run that generated the CSV

### Run (agent and creative calls)

Per model:

| Model | Calls | Input | Output | Cache read | Cache write | Total tokens | Est. cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| claude-sonnet-5-5 | 3 | 3,500 | 550 | 500 | 100 | 4,650 | $0.0128 |
| mystery-model | 2 | 20 | 10 | 0 | 0 | 30 | $0.5000 |

Per model and category:

| Model / category | Calls | Input | Output | Cache read | Cache write | Total tokens | Est. cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| claude-sonnet-5-5 / agent | 2 | 3,000 | 500 | 500 | 100 | 4,100 | $0.0113 |
| claude-sonnet-5-5 / creative_vision | 1 | 500 | 50 | 0 | 0 | 550 | $0.0015 |
| mystery-model / agent | 2 | 20 | 10 | 0 | 0 | 30 | $0.5000 |

|  | Calls | Input | Output | Cache read | Cache write | Total tokens | Est. cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Total | 5 | 3,520 | 560 | 500 | 100 | 4,680 | $0.5128 |

## Evaluation calls

### Evaluation (judge)

Per model:

| Model | Calls | Input | Output | Cache read | Cache write | Total tokens | Est. cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| claude-haiku-5-5 | 1 | 800 | 100 | 0 | 0 | 900 | $0.0001 |

Per model and category:

| Model / category | Calls | Input | Output | Cache read | Cache write | Total tokens | Est. cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| claude-haiku-5-5 / judge | 1 | 800 | 100 | 0 | 0 | 900 | $0.0001 |

|  | Calls | Input | Output | Cache read | Cache write | Total tokens | Est. cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Total | 1 | 800 | 100 | 0 | 0 | 900 | $0.0001 |

## Price table

USD per million tokens, as set in `campaign_agent/config.py` (plus any `ORCH_PRICES` override) on 2026-12-13. Cost is the ledger's explicit cost when a record has one, else tokens times these prices.

| Model | Input | Output | Cache read | Cache write |
| --- | --- | --- | --- | --- |
| claude-haiku-5-5 | 0.1 | 0.5 | 0.01 | 0.125 |
| claude-sonnet-5-5 | 2.0 | 10.0 | 0.1 | 2.5 |

## Unpriced calls

These calls have no price-table entry and no explicit cost; they add tokens but $0 to the totals above.

| Model | Category | Calls |
| --- | --- | --- |
| mystery-model | agent | 1 |
