# Repository Guidelines

## Project Structure & Module Organization

Core Python code lives in `robo_orchard_sim/`:

- `orchard_env/`: scene, embodiment, asset, layout, and task-template
  abstractions, composed into Isaac environment configurations.
- `benchmark/`: registered task definitions, default YAML configurations, and
  task-specific synthesis action plans.
- `asset_manager/`: asset metadata, indexing, filtering, sampling, resolution,
  snapshots, and dataset splits.
- `task_components/`: reusable instructions, role binding/selection, atomic
  action executors, trajectory generation, and task validators.
- `pipeline/`: data-synthesis runners and policy-evaluation workflows,
  including distributed evaluation, recording orchestration, and results.
- `policy/`: model adapters, remote policy clients, observation
  canonicalization, and action-layout handling.
- `contracts/`: shared joint-command, policy-binding, and articulated-operation
  data contracts used across modules.
- `controllers/`: differential IK control and cuRobo motion planning.
- `ext/`: Isaac-facing configuration wrappers, environment/runtime managers,
  asset and sensor implementations, and simulation extensions.
- `launcher.py`: Isaac application startup and lifecycle helpers.
- `utils/` and `viz/`: shared configuration/USD/environment utilities and
  Jupyter viewport/virtual-display helpers.

Other repository entry points:

- `examples/manipulation-app/`: environment, synthesis, and evaluation scripts
  and example configurations; `scripts/scm/` contains batch-synthesis tooling.
  `examples/isaac/` contains launcher examples.
- `robo_orchard_sim_supervisor/`: model connection, readiness checks,
  evaluation supervision, recovery, and score reporting.
- `tests/python/`: simulation, pipeline, and policy tests; Isaac-dependent
  tests live under `robo_orchard_sim_ut/`. `tests/agent/` tests agent tooling.
  The supervisor package has its own `tests/` directory.
- `tools/`: asset labelling and recording conversion/visualization tools.
  `scm/`: environment preparation, dependency constraints, and quality checks.
- `docker/`: simulation container build and launch configuration.
- `docs/`: tutorials and release notes; `.agents/references/` contains module
  guides, `.agents/skills/` contains reusable agent workflows, and `agent_docs/`
  holds local design notes.

## Module Guides

- Before reading or modifying `robo_orchard_sim/benchmark/`, read the
  [Benchmark module guide](.agents/references/benchmark.md) for its purpose,
  development workflow, dependencies, and validation entry points.
- Before reading or modifying `robo_orchard_sim/orchard_env/`, read the
  [Orchard environment guide](.agents/references/orchard_env.md) for its
  architecture, reuse paths, extension workflows, and validation entry points.
- Before reading or modifying `robo_orchard_sim/task_components/`, read the
  [Task components guide](.agents/references/task_components.md) for shared
  instruction, action, and validation mechanisms and their extension paths.
- Before reading or modifying `robo_orchard_sim/asset_manager/`, read the
  [Asset manager guide](.agents/references/asset_manager.md) for indexing,
  resolution, splits/snapshots, and extension workflows.
- Before reading or modifying `robo_orchard_sim/contracts/`, read the
  [Contracts guide](.agents/references/contracts.md) for shared payloads,
  producer/consumer boundaries, and compatibility requirements.
- Before reading or modifying `robo_orchard_sim/controllers/`, read the
  [Controllers guide](.agents/references/controllers.md) for IK/planning
  interfaces, frame conventions, and robot integration.
- Before reading or modifying `robo_orchard_sim/ext/`, read the
  [Isaac runtime extensions guide](.agents/references/ext.md) for runtime
  terms, assets, recording, and lifecycle requirements.
- Before reading or modifying `robo_orchard_sim/pipeline/`, read the
  [Pipeline guide](.agents/references/pipeline.md) for episode orchestration,
  batch/shard execution, results, and runtime ownership.

## Build, Test, and Development Commands

Use the top-level `Makefile` by default: `make install-editable` installs the
package, `make dev-env` installs dev tools and `pre-commit`,
`make auto-format` runs Ruff fix + format, `make check-lint` runs Ruff,
`make type-check` runs `pyright`, `make test` runs the serial pytest suite,
and `make test-cluster` runs the `xdist` suite. For quick sanity checks, run
`python3 examples/manipulation-app/scripts/simple_orchard_env_example.py`.

## Coding Style & Naming Conventions

Target Python 3.10 with 4-space indentation and a 79-character line limit.
Ruff enforces import sorting, quote style, and Google-style docstrings; use
absolute imports because relative imports are banned. Follow existing naming
patterns: `snake_case.py` modules, `test_*.py` test files, and descriptive
config wrapper names such as `*_cfg.py`. In Python development, avoid
`getattr` where practical; prefer explicit attribute access or structured
mappings, and only use dynamic attribute lookup when there is a clear need.
Keep the repository copyright header on Python files.

## Testing Guidelines

Pytest is the test runner; common plugins include `pytest-xdist`,
`pytest-asyncio`, and `pytest-cov`. Put new tests near the affected code path
under `tests/python/`, and name files `test_<feature>.py`. Run focused tests
with `pytest -c tests/pytest.ini tests/python/...`. The full suite expects
Isaac-related assets and environment variables such as `ORCHARD_CI` and
`NV_ASSET_ROOT_DIR`, which are set in `tests/Makefile`.

For tests that start an Isaac app, make sure
`tests/python/robo_orchard_sim_ut/conftest.py` is in scope, because it creates
the session-level `SimpleIsaacAppLauncher(enable_cameras=True,
virtual_display=True)` fixture used by the Isaac test suite.

When running example scripts that start Isaac with
`launcher = SimpleIsaacAppLauncher(enable_cameras=True, virtual_display=True)`,
prefer the built-in virtual display path. If you must run with
`virtual_display=False`, start the script with an explicit X display, for
example `DISPLAY=:<id> python3 examples/...`, where `<id>` is the active Xvfb
display number discovered from the running Xvfb process.

## Test Quality Standards

These rules apply to every test added or modified in this repository. They
exist so that tests survive internal refactors and give clear failure messages.

### Behavioral correctness

- Assert only public API and observable output, never private attributes or
  internal state.
- A test must still be valid after an internal refactor that preserves
  externally visible behavior.
- Do not assert call counts or call order of internal helpers.

### Structural soundness

- One test covers one behavior. Use parameterization for multiple inputs that
  exercise the same behavior, not separate test functions.
- Each test is fully self-contained. Setup must not rely on another test
  having run first.
- Mock at the integration boundary (filesystem, network, simulation engine,
  GPU). Do not mock the module under test.

### Naming

Every test function must follow this pattern:

```
test_<feature_or_function>_<scenario>_<expected_result>
```

Examples:

```python
def test_reward_calculator_empty_env_returns_zero():
def test_robot_arm_joint_limit_exceeded_raises_value_error():
def test_task_registry_duplicate_name_logs_warning():
```

Names like `test_1`, `test_it`, or `test_<feature>` alone are not acceptable.

### Red flags

Any of the following requires an immediate fix before merging:

- The test body reads an attribute that starts with `_`
- The test has three or more `assert` statements on unrelated values
- The test passes without any production code written yet
- The test fails when run in isolation but passes when run with the full suite

## Commit & Pull Request Guidelines

Before committing, run `pre-commit run --files <changed-files>` and review any
automatic fixes. The [pre-commit configuration](.pre-commit-config.yaml) checks
trailing whitespace, added files over 1024 KB, merge-conflict markers, Python
Ruff lint/format, notebook outputs, and Python license headers, with configured
file-type filters and exclusions. Resolve failures before committing.

Commit titles and PR/MR titles must follow the same requirements:

- Follow `type(scope): Description`, with parentheses around the scope and
  a description starting with an uppercase ASCII letter (`A-Z`).
- Use one of `feat`, `fix`, `bugfix`, `docs`, `style`, `refactor`, `perf`,
  `test`, `chore`, or `scm` as the type.
- Be at most 180 characters long.

Example: `feat(sim): Add remote Jenkins MR validation`.

Remote PR/MR lint installs the development tools with `make dev-env` and runs
`make check-lint`. On GitLab `MERGE` events targeting `master`, CI validates
the MR title against the requirements above. Pre-commit does not enforce
commit titles; ensure they comply before committing.

PR/MR descriptions should explain user-visible impact, list validation commands
and results, and link related issues or design notes. Include screenshots only
for visualization-facing changes.
