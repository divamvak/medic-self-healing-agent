# Medic: a self-healing bug-fix agent

Medic watches one signal: **a failing test**. It asks Claude for a small fix, applies it
under strict guards, re-runs the **real** tests in an isolated sandbox, and repeats until
the suite is green or its budget runs out. When it succeeds it can open a pull request.
**It never merges.** A human always makes that call.

This is a learning project in *Automated Program Repair*, built to practise the patterns
real coding agents rely on: grounded self-correction, a hand-built LangGraph loop, and
sandboxed execution of LLM-written code.

```
status: fixed  |  fixes tried: 1/3  |  last pytest exit: 0
  #1  kept     exit=  0  Off-by-one in the loop range dropped the last full window ...

-    for i in range(len(values) - window):
+    for i in range(len(values) - window + 1):
```

## How it works

```mermaid
flowchart LR
    A[checkout<br/>copy target, pick sandbox] --> B[run_tests<br/>pytest in sandbox]
    B -- green --> F[finish]
    B -- red, budget left --> C[propose_fix<br/>Claude: search/replace only]
    C --> D[apply_patch<br/>guards + rollback, on the host]
    D --> B
    B -- red, budget spent --> F
    F -- fixed + repo given --> G[open_pr<br/>branch + PR, never merge]
```

**The LLM proposes; code decides.** Claude only returns a search/replace proposal. Plain
Python decides everything else:

- **Grounded feedback.** Success means pytest exit code 0 in the sandbox. The model never
  grades its own work.
- **Patch guard.** The edit must stay inside the workdir (symlinks are not followed),
  never touch test files (`test_*`, `*_test.py`, `conftest.py`, `tests/`), only change
  `.py` files that already exist, and match exactly once. A refused patch is fed back to
  the model and still counts against the budget.
- **Rollback.** A fix is kept only if the number of failing tests goes **down**. Otherwise
  the file is restored, so wrong fixes do not pile up.
- **Bounded loop.** `max_iterations`, LangGraph `recursion_limit`, a 60 s test timeout and
  memory caps. The run ends as `healthy`, `fixed`, `gave_up` or `error`.

## Sandboxes and trust-based routing

The test command executes code an LLM just edited, so it never runs on the host by default.

| backend | used for | isolation |
|---|---|---|
| **Docker** | targets you list in `MEDIC_TRUSTED_TARGETS` | `--network none`, read-only mount, non-root, `cap-drop ALL`, mem/pids/CPU caps |
| **E2B** microVM | **every other target** | own kernel (Firecracker), no internet, no secrets, 15 min lifetime |
| local | `MEDIC_RUNNER=local`, debugging only | memory/time limits, no API keys in env |

With `MEDIC_RUNNER=auto` (the default) the backend is chosen **once, at checkout, before any
of the target's code runs**, because even an untrusted repo's `conftest.py` is code.
The trust list comes only from the operator's environment, never from the model or from a
file inside the target. **Fail-closed:** if E2B is unavailable, an untrusted target ends
with `status: error`. It never falls back to Docker.

The host workdir is the single source of truth. Guards and rollback run on the host; the
sandbox only executes. E2B has no bind mount, so the workdir is re-uploaded fresh before
every test pass.

## Quick start

```bash
uv sync
cp .env.example .env            # ANTHROPIC_API_KEY (+ optional LangSmith, E2B, GitHub)
docker build -t medic-sandbox:py3.12-pytest9.1.1 sandbox/    # Docker backend
.venv/bin/python sandbox/e2b_template.py                       # E2B backend (once)

.venv/bin/python -m medic.run targets/toy_calc                 # untrusted -> E2B
MEDIC_TRUSTED_TARGETS=$PWD/targets/toy_calc \
  .venv/bin/python -m medic.run targets/toy_calc               # trusted -> Docker
.venv/bin/python -m medic.run path/to/repo --github OWNER/REPO --base main   # + PR
```

`targets/toy_calc` is the "patient": a moving-average function with a planted off-by-one
bug (2 of 4 tests fail).

## Tests

```bash
.venv/bin/python -m pytest -q tests                                  # offline
MEDIC_E2B_TESTS=1 .venv/bin/python -m pytest -q tests/test_runners_e2b.py   # live E2B
```

The isolation properties are **tested, not assumed**: no network, no secrets in the
environment, read-only workdir (Docker), a fresh copy on every pass (E2B), `/tmp` wiped
between passes, timeouts that kill inside the sandbox, and no Docker call ever for an
untrusted target. CI runs the offline suite plus the Docker isolation tests.

## Measured

| | |
|---|---|
| toy_calc, Claude Opus 5.5 (effort medium) | fixed on the 1st try, about 1.8k tokens, **about $0.009** per run |
| Docker sandbox | about 0.25 s to start, about 0.4 s per test pass |
| E2B microVM | about 0.7 to 0.9 s to create, about 0.8 s per pytest pass |

Every run is traced in LangSmith (checkout, run_tests, propose_fix, apply_patch, finish).

## Limitations (honest list)

- **Toy-sized.** Tested on a small planted-bug target only, not on real repositories.
- **Root inside E2B.** E2B's template build gives the sandbox user passwordless `sudo`, and
  this cannot be removed from the template. The isolation boundary is the microVM itself:
  it is offline, holds no secrets, and is killed after the run.
- **Docker shares the host kernel.** That is weaker than a microVM, which is why only
  trusted targets go there.
- **A malicious target can lie.** Code under test runs inside pytest, so it could fake a
  green result inside the sandbox. Nothing it does reaches the host files, and the PR
  still needs human review, but "green" is not proof of a correct fix.
- **The PR step has only been tested against a mocked GitHub API**, not a live repository.
- **Same Python for every target.** Tests run with the sandbox's Python 3.12 + pytest, not
  the target's own dependencies.
- A run killed with `kill -9` cannot clean up. An E2B VM then lives until its 15 min
  lifetime ends.

## Stack

LangGraph 1.2 (hand-built loop with conditional edges, `error_handler` nodes) ·
langchain-anthropic (Claude, structured output) · LangSmith tracing · Docker · E2B ·
GitHub REST API (stdlib `urllib`, no SDK) · pytest · uv.

MIT licensed.
