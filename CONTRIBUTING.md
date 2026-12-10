# Contributing

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-torch.txt --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-dev.txt
(cd sih-dashboard && npm ci)
```

## Before opening a pull request

```bash
ruff check .
pytest -q
(cd sih-dashboard && npm run lint && npm run build)
```

CI runs the same checks and must pass.

## Ground rules

- **Report what was measured.** API responses and dashboard figures come
  from running the pipeline. If something was not measured, return `null`
  and show `—`; never fill in a plausible-looking constant.
- **Validate input at the edge.** Path parameters use the `PairId` type from
  `api/security.py`; anything that writes server state needs
  `require_api_key`.
- **Keep reviewed config intact.** `configs/matchers.yaml` holds reviewed
  defaults; runtime edits go to `configs/matchers.local.yaml`.
- **Blocking work runs in plain `def` handlers**, not `async def`, so it
  runs in the threadpool instead of stalling the event loop.
- **Large data stays out of git.** Rasters, weights other than the shipped
  models, and `data/processed/` are ignored.
