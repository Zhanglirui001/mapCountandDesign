# AGENTS.md

Guidance for automated agents (and humans editing alongside them) working in this
repository. Read this before running tests.

## Configuration policy

- Keep the existing boundary: `application/env.py` owns environment/file and
  preference-store I/O; `application/config.py` constructs typed configuration;
  application and GUI code consume those objects. Do not add another config
  framework, loader, registry, or business-local settings file.
- Public deployment defaults live only in
  `src/count_and_design/resources/defaults.env`. Config dataclass fields are
  required. Use `from_env()` at construction, or pass a complete config explicitly.
  Do not add field defaults, `env_int("KEY", fallback)`, `getattr(config, ..., 30)`,
  `config.timeout or 30`, or literal timeout/concurrency/model/threshold/render
  defaults in business code. `None` may mean “resolve through the config entry”.
- `.env.example` lists deployment override keys; blank entries do not duplicate
  shipped default values. Add each new key there and add its typed reader and
  validation to `config.py`. Never put credentials or private service addresses
  in the public defaults file. Missing required values and malformed values must
  raise `ConfigError`; validate feature credentials when that feature is enabled.
- Preserve precedence: `ENV_FILE` selects an explicit file; otherwise discovery
  and file order remain defined by `resolve_env_paths()`. Later nonempty file
  entries override earlier entries and the process environment. Empty entries
  do not overwrite an existing value. Public defaults are the lowest-priority
  source and are never copied into `os.environ`. `.env.example` is not a runtime
  fallback. `ENV_FILE` cannot be changed by file contents.
- Bootstrap through `config.load_configuration()` at each process entry (GUI,
  MCP and model self-test). `from_env()` reads the effective environment plus
  shipped defaults without reloading files; `from_env(env_path)` explicitly
  selects and loads a file. Do not hide discovery in helpers or alias the loader
  to an environment reader. Take one typed snapshot for each operation.
- Each recognition step owns one `*_TIMEOUT_SECONDS` setting. Admission,
  requests, model fallback and validation retries consume that same budget.
  Do not add provider-wide, page-wide, connect/read or queue caps on top of it,
  reset the budget on retries, or clamp one configured timeout with another.
  Independent steps start independent scopes. Threaded calls must propagate the
  owning context (or start their own step in that thread). Prompts use the same
  snapshot as the actual deadline. See [configuration guide](docs/CONFIGURATION.md).
- Persist updater preferences through the functions in `config.py`; their
  existing QSettings storage and preference precedence remain unchanged. New
  persistent configuration writes must validate at this boundary and explicitly
  define when they take effect. Do not mutate process environment to pass runtime
  state or worker budgets; use explicit arguments. Child-process environment
  construction belongs at the same boundary.
- Mathematical/protocol constants, packaged resource identifiers, task input,
  result data, and deterministic test fixtures are not deployment defaults.
  Review each new operational limit or tuning parameter for configuration needs;
  static analysis cannot infer the meaning of every literal.
- `tests/test_config_boundary.py` is a mandatory fast unit check. It scans all
  production sources, checks aliases and config field/reader defaults, checks
  key documentation/packaging, and verifies precedence and override propagation.
  There is no historical baseline, per-file exemption, or inline ignore switch.
  Changes must also preserve the checker’s negative examples. The affected
  runner always includes this check; broad affected changes run the fast tier,
  leaving the single final process-level run to `-Tier full`.
- The GitLab `config-boundary` job is blocking independently of the existing
  advisory full-suite job. Keep it enabled for branches, merge requests and tags.
  Repository administrators must require successful pipelines and protect the
  main branch to prevent bypassing merge checks; local hooks alone do not do this.

## Test policy - read this first

The suite is split into two tiers. The default is the fast one on purpose: the
slow tier spawns real Qt windows, real interpreters and multiprocessing trees,
and it is only worth running when the change can actually reach it.

| Command | What runs | Approx. time |
| --- | --- | --- |
| `pytest` | fast tier, 8 workers | ~12 s |
| `scripts\test.ps1` | fast tier (same) | ~12 s |
| `scripts\test.ps1 -Tier affected` | modules importing your changes + config guard | 5-15 s |
| `scripts\test.ps1 -Tier heavy` | the slow tier only | ~28 s |
| `scripts\test.ps1 -Tier full` | everything, once | ~29 s |

Rules:

1. **While editing, use the fast tier.** Run it after a meaningful change, not
   after every keystroke.
2. **Before handing work back, run `-Tier affected`** with the files you touched.
   It maps changed sources to the test modules that import them and skips the
   rest.
3. **Run `-Tier full` at most once per task**, at the end. Never run it in a
   loop, and never serially.
4. **Never run the suite serially** (`-n` is baked into the scripts). A serial
   full run takes ~92 s and tells you nothing extra.
5. **Do not retry a timing-based failure blindly.** If a test asserts an upper
   bound such as "cancelled in under N s", it can fail on a loaded machine.
   Re-run it alone (`pytest tests/test_x.py::test_y`) before concluding.
6. **Heavy and full runs are gated.** If the working tree is unchanged since the
   last run of that tier, the script replays that result instead of re-running.
   Do not work around the gate with `-NoCache` unless you actually changed
   something.

## Tiers

- `slow` - the ~28 s process-level tier: real `QApplication` windows, spawned
  interpreters, multiprocessing, cross-process file locks. Bare `pytest`
  deselects it; `-m slow` selects it. These tests exist because byte-range lock
  release, FIFO admission across independent GUI processes and orphan reaping
  cannot be observed inside one process - do not replace them with mocks.
- `integration` - needs real Qt widgets or processes, but is cheap. Stays in the
  fast tier.
- `unit` - pure logic.
- `e2e` - drives a full user flow, or needs a real drawing PDF via
  `COUNT_AND_DESIGN_E2E_PDF`. Not deselected by default: the PDF ones skip
  themselves when the variable is unset.

`pytest --run-heavy` and naming a file explicitly both bypass the default
deselection.

## Adding a test

The suite polices itself. Two checks run automatically and will fail a change
that makes the fast tier slower:

- [tests/test_suite_structure.py](tests/test_suite_structure.py) runs inside the
  fast tier and rejects (a) a new test module that does not declare a tier, and
  (b) `time.sleep(>= 50ms)`, `QTest.qWait(>= 50ms)`, `subprocess` or
  `multiprocessing` in a module that is not marked `slow`.
- [scripts/test_budget.py](scripts/test_budget.py) runs after every fast-tier
  run and reports tests over 5 s and totals over 45 s (see
  [scripts/test_budget_baseline.json](scripts/test_budget_baseline.json)).

The structure rules are blocking. The duration budget is **advisory**: the same
fast tier measured 15.5 s on an idle machine and 41.9 s on the CI agent, so
failing on absolute seconds would be noise. It still prints the three ways out -
make it fast, mark the module `slow`, or add the node id to `allowed` with a
reason - and `-StrictBudget` enforces it for your own run.

Practical rules:

- A test that needs a real process, a real window or a real socket belongs in a
  `slow` module. Do not add `time.sleep` to a fast test to "wait for" a thread;
  use a `threading.Event`.
- Put expensive fixtures at module scope, but never share a fixture the test
  mutates.
- The baseline files are ratchets. Shrinking them is welcome; growing them needs
  a justification in the commit message.
- An interrupted run can leave `python -m count_and_design` children behind.
  `scripts/test.ps1` warns about them, because they distort the next timing.
- Qt objects may only be destroyed on the GUI thread. `tests/conftest.py`
  disables the cyclic collector for the session and sweeps generation 0 at
  module teardown: a worker thread that collected a dropped `AppViewModel`
  graph could not unregister its running `QTimer`, and the next
  `processEvents()` dispatched a timer event to freed memory (the access
  violation that used to kill xdist workers). Do not enable the collector or
  call `gc.collect()` from a worker thread; `tests/test_qt_object_lifetime.py`
  pins the invariant.

## Test environment

- Python: 3.12.13, pinned in `.python-version`. `uv sync` (and `start.bat`)
  create the checkout `.venv` from that pin, and `count_and_design.spec`
  rejects any other interpreter, so a source run and a packaged build share one
  standard library, TLS stack and set of binary wheels. Worktrees under
  `.agents/worktrees/` reuse the main checkout venv; `scripts/test.ps1` walks up
  to find it.
- `QT_QPA_PLATFORM=offscreen` is set by `tests/conftest.py` and by the scripts.
- Offline tests clear application environment keys and select an empty temporary
  deployment through the autouse fixture in `tests/conftest.py`. They do not need
  a developer/runner `.env`, credentials or real endpoints. Inject providers or
  explicit deterministic config fixtures. Discovery tests construct their own
  files and deliberately remove `ENV_FILE`; real E2E tests opt in with
  `live_configuration`. Do not remove this isolation to make a test pass.

## Packaging and live sessions

- Rebuilding or replacing an EXE does not authorize terminating existing MCP or
  GUI processes. A client's Windows job cleanup can also terminate GUI children
  when its MCP connection closes. Preserve active connections in other chats;
  stage a verified bundle and let the user reconnect when their work is idle.
- Do not recursively move an occupied `_internal` directory: a failed move can
  leave only some files moved. Keep the running bundle intact. Replace only a
  verified compatible EXE, or prepare a separate complete bundle for later use.
- Recovery must preserve committed history and unsubmitted drafts separately.
  Never replay draft corrections merely to restore a disconnected session.

## Repository layout

- `src/count_and_design` - application code.
- The window owns one process-local session. Keep session lists, operation
  activity and client status in the local tools. The product GUI uses one
  transient status-bar message for external changes. See
  [session architecture](docs/SESSION_ARCHITECTURE.md).
- `tests/` - the suite; `tests/conftest.py` holds shared fixtures and the tier
  selection hook.
- `scripts/test.ps1` - tiered runner; `scripts/affected_tests.py` - changed-file
  to test-module mapping.
- `test_scripts/` - manual benchmarks and diagnostics, not part of the suite.
