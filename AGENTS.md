# AGENTS.md

Instructions for AI coding agents and contributors. Details: `README.md`, `CONTRIBUTING.md`.

## Purpose

Open-source framework that connects an AI brain (Raspberry Pi 5 / any computer) to a robot body
(SunFounder PiDog etc.) over HTTP. Brain (`brain/`) and body (`body/`) talk only via HTTP; the robot
is also exposed as an MCP server (`brain/nox_mcp_server.py`).

## Setup

```bash
./install.sh --mock      # pretend dog on 127.0.0.1:8888, no hardware, no sudo
pip install -r body/requirements.txt   # optional; brain is stdlib-only
```

## Test and lint

```bash
PYTHONPATH=. python3 -m pytest tests/ -q     # full suite, runs without robot/network
ruff check . --select F,E9                   # blocks CI
ruff check .                                 # full style, advisory
mypy body --ignore-missing-imports           # advisory
```

CI (`.github/workflows/ci.yml`) runs on Python 3.9–3.12.

## Rules

- Python 3.9+ compatible code.
- Body adapters in `body/adapters/` are the only hardware-specific code.
- `tests/test_no_private_data.py` fails on hardcoded IPs, credentials, personal names or home paths —
  keep configuration in env files (`body/nox.env.example`).
- Always validate input and require auth on bridge endpoints.

## Pull requests

- Work on a feature branch (`feat/...`, `fix/...`), never push directly to `main`.
- Open a pull request, fill in `.github/PULL_REQUEST_TEMPLATE.md`, CI must be green before merge.

## Never

- Commit secrets, API keys, private IPs, personal names or home paths.
- Start robot movement/behaviors on real hardware without the owner present.
