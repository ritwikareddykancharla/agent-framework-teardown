# HTTP API

`uv run uvicorn teardown.api:app --port 8012` (or `make serve`). The UI is served at `/`.

The core operation is `POST /api/run`: run one task through one arm, with every request to the
model captured by the recording proxy, and return the wire log, the tool ledger and the metrics.
By default it uses the scripted model, so it shows framework mechanics without credentials or
cost. Live Bedrock runs need `TEARDOWN_ALLOW_BEDROCK=1` in the server's environment and AWS
credentials (the proxy signs with the server's own credentials; the arm process never sees them).

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | `{"ok": true, "arms_installed": {"control": true, ...}}`; an arm is installed when its virtual environment exists (`make setup`). |
| GET | `/api/tasks` | The six tasks: id, probe, question, number of turns, configurations per arm. |
| GET | `/api/summary` | `bench/results/summary.json`: every table in the README. 404 before `make report`. |
| GET | `/api/runs?task_id=&arm=&config=` | Per-run metrics from `bench/results/runs.json`, filtered. |
| POST | `/api/run` | Run one task through one arm (below). |
| GET | `/`, `/app.js`, `/styles.css`, `/data/*` | The static UI and its data. |

## POST /api/run

Request body:

```json
{"task_id": "refund_timeout", "arm": "openai_agents", "config": "default", "model": "scripted"}
```

- `arm`: `control`, `langgraph`, `openai_agents` or `crewai`.
- `config`: `default`, or the extra configuration the task defines for that arm (`careful`, or
  `bounded` for `long_session`). `GET /api/tasks` lists them.
- `model`: `scripted` (default) or `bedrock`.

Response (abridged):

```json
{
  "model": "scripted",
  "note": "scripted model: shows framework mechanics only",
  "metrics": {"model_saw": "An error occurred while running the tool.", "refund_commits": 1, "...": "..."},
  "result": {"status": "ok", "outputs": ["..."], "versions": {"openai-agents": "0.27.0", "...": "..."}},
  "ledger": [{"t": 0.41, "event": "start", "tool": "issue_refund", "thread": 1234}, "..."],
  "calls": [{"seq": 0, "op": "converse", "lines": [{"label": "system[0]", "text": "..."}],
             "response_text": "...", "response_tool_uses": [{"name": "issue_refund", "input": {}}]}],
  "first_request_vs_control": [{"label": "option inferenceConfig", "text": "{}", "tag": "changed",
                                "control_text": "{\"maxTokens\": 2048}"}]
}
```

`first_request_vs_control` compares the first request with the control's first request for the
same task as stored with the published results (`ui/data/control_first_requests.json`).

Errors: 404 unknown task, 422 configuration not defined for that arm and task, 403 Bedrock runs
not enabled, 503 the arm's environment is not installed.

A scripted run takes 2 to 20 seconds, mostly framework import time in the arm's subprocess.
