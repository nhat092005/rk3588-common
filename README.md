# rk3588-common

Contracts shared by `rk3588-ai` (PC) and `rk3588-deploy` (board): package `rk3588_common`. The C++ port is checked against it.

Only numpy, OpenCV and psutil, no torch. Python 3.10 compatible, so the board can import it.

## Modules

| Module | Content |
|---|---|
| `model_io` | Model I/O constants, preprocess, NMS, postprocess, split-head decode |
| `board_env` | Board telemetry: frequency, temperature, resource monitor, latency summary |
| `provenance` | One provenance schema for every result file |

## How it is used

Only the meta-repo `rk3588` pins this repo. `ai` and `deploy` hold no copy.

| Where | How |
|---|---|
| PC | Editable install by `make sync`, with `opencv-python` (one cv2 with ultralytics) |
| Board | `make sync-board` copies `python/`; the board `.venv` has numpy and `opencv-python-headless` |

## Provenance schema

```json
{"repos": {"ai": {"commit": "<sha>", "dirty": false}, "common": {"commit": "<sha>", "dirty": false}},
 "created_at": "2026-11-13T10:00:00", "run_id": "...", "tier": 2, "protocol_version": "v2",
 "model_file": "...", "model_sha256": "..."}
```

- `repos` lists every repo whose code ran.
- The board has no git checkout: board scripts take `--repo NAME:COMMIT:true|false`, one per repo.

## Tests

```bash
../.venv/bin/python -m pytest tests
```

`test_model_io.py` and `test_board_env.py` check against outputs of the legacy code, at the square input. The expected values in `tests/fixtures/` were written once by `tests/make_fixtures.py` at tag `legacy-final`. The tests of the rectangular (H, W) input check shapes, the box round trip and the anchor order, since the legacy code had no such input.
