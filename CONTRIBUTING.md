# Contributing to dmx-learn

Thank you for your interest in contributing to dmx-learn! This document provides guidelines and instructions for contributing to the project.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [Code Style Guidelines](#code-style-guidelines)
- [Running Quality Checks](#running-quality-checks)
- [Testing](#testing)
- [Pre-commit Hooks](#pre-commit-hooks)
- [Pull Request Process](#pull-request-process)
- [Documentation](#documentation)
- [Releasing](#releasing)

## Code of Conduct

By participating in this project, you agree to maintain a respectful and inclusive environment for all contributors.

## Getting Started

1. Fork the repository on GitHub
2. Clone your fork locally:
   ```bash
   git clone https://github.com/YOUR_USERNAME/dmx-learn.git
   cd dmx-learn
   ```
3. Add the upstream repository:
   ```bash
   git remote add upstream https://github.com/llnl/dmx-learn.git
   ```

## Development Setup

### Prerequisites

- Python 3.10 or later (CI tests 3.10 and 3.13)
- Poetry (for dependency management)

### Installation

1. Install Poetry if you haven't already:
   ```bash
   curl -sSL https://install.python-poetry.org | python3 -
   ```

2. Install project dependencies:
   ```bash
   poetry install --with dev
   ```

3. Install pre-commit hooks:
   ```bash
   poetry run pre-commit install
   ```

### Optional Dependencies

For PyTorch support:
```bash
poetry install --extras torch
```

For MPI support:
```bash
poetry install --extras optional
```

For all optional dependencies:
```bash
poetry install --extras all
```

## Code Style Guidelines

We follow strict code quality standards to maintain consistency and readability.

### Code Formatting

- **Line Length:** 88 characters (Black default)
- **Code Formatter:** Black (automatic)
- **Import Sorting:** isort (automatic, Black-compatible)
- **Style Guide:** PEP 8

### Naming Conventions

- **Functions and variables:** `snake_case`
- **Classes:** `PascalCase`
- **Constants:** `UPPER_CASE`
- **Private methods/attributes:** `_leading_underscore`

### Type Hints

- All functions must have type hints for parameters and return values
- Use `Optional[Type]` for optional parameters
- Use `Union[Type1, Type2]` for multiple possible types
- For scientific computing, mathematical variable names (x, y, mu, sigma) are acceptable

### Docstrings

We use **Google-style docstrings** throughout the codebase. See the
[docstring style guide](docs/docstring_style.rst) for the repository's section
order, API policies, examples, and validation commands.

For example:

```python
def example_function(param1: int, param2: str) -> bool:
    """Brief one-line summary.

    More detailed description of what the function does,
    including any important algorithmic details.

    Args:
        param1: Description of param1.
        param2: Description of param2.

    Returns:
        Description of return value.

    Raises:
        ValueError: When param1 is negative.
    """
    pass
```

Pydocstyle enforces this standard across all of `src/dmx` in CI and
pre-commit. Follow the guide for all new or updated public APIs.

## Running Quality Checks

We use several tools to maintain code quality. All can be run manually:

### Format Code

```bash
# Format with Black
poetry run black .

# Sort imports with isort
poetry run isort .
```

### Type Checking

```bash
# Run mypy on the same targets as CI
poetry run mypy --explicit-package-bases \
  src/dmx/arithmetic.py src/dmx/utils src/dmx/stats src/dmx/bstats \
  src/dmx/torch_utils src/dmx/torch_stats src/dmx/mpi4py examples tests
```

### Linting

```bash
# CI requires a 10/10 score on each of these targets
for target in src/dmx/stats src/dmx/bstats src/dmx/torch_stats src/dmx/mpi4py \
    src/dmx/utils src/dmx/torch_utils examples tests; do
  poetry run pylint "$target" --jobs=1 --fail-under=10
done
```

### Docstring Checking

```bash
# Run the repository-wide check enforced by CI and pre-commit
poetry run pydocstyle src/dmx
```

### Run All Checks

```bash
# Run all quality checks (the commands above, as CI runs them)
poetry run black --check .
poetry run isort --check .
poetry run mypy --explicit-package-bases \
  src/dmx/arithmetic.py src/dmx/utils src/dmx/stats src/dmx/bstats \
  src/dmx/torch_utils src/dmx/torch_stats src/dmx/mpi4py examples tests
for target in src/dmx/stats src/dmx/bstats src/dmx/torch_stats src/dmx/mpi4py \
    src/dmx/utils src/dmx/torch_utils examples tests; do
  poetry run pylint "$target" --jobs=1 --fail-under=10
done
poetry run pydocstyle src/dmx
# Plans, debt tracker, and links under harness/
poetry run python harness/lint_plans.py
poetry run python harness/check_links.py
# Imports point down the layers (see ARCHITECTURE.md)
poetry run python harness/check_imports.py
# Modeling rules still match the references they quote
poetry run python harness/check_knowledge.py
```

## Testing

We use pytest for testing.

### Run All Tests

```bash
# The set CI runs (needs the `ci` and `agent` extras)
TEST_TORCH_DEVICE=cpu poetry run pytest \
  tests/bstats tests/stats tests/torch_stats tests/utils tests/harness tests/agent tests/tabular
```

### Run Tests with Coverage

```bash
poetry run pytest tests/ --cov=src/dmx --cov-report=term
```

### Run Specific Test Files

```bash
poetry run pytest tests/stats/gaussian_test.py
```

### Run Tests with PyTorch

```bash
# Install torch extras first
poetry install --extras torch

# Run torch-specific tests
poetry run pytest -m torch
```

### Run MPI Tests

```bash
# Install optional extras first
poetry install --extras optional

# Tests that use size-1 stand-ins run under plain pytest
poetry run pytest tests/mpi4py/

# Answer-key tests need real ranks. CI does not run them (see TD-17 in
# harness/exec-plans/tech-debt-tracker.md), so run them before changing MPI code
NUMBA_DISABLE_JIT=1 mpiexec -n 4 poetry run python -m pytest tests/mpi4py/test_estimation.py
```

## Pre-commit Hooks

Pre-commit hooks run automatically before each commit to ensure code quality.

### What Runs Automatically

- **Trailing whitespace removal**
- **End-of-file fixer**
- **YAML validation**
- **TOML validation**
- **Large file check**
- **Merge conflict check**
- **Black formatting**
- **isort import sorting**
- **Pydocstyle checks for all of `src/dmx` using `pyproject.toml`**

### Skipping Hooks (Not Recommended)

Only skip hooks if absolutely necessary:

```bash
git commit --no-verify -m "commit message"
```

### Updating Hooks

```bash
poetry run pre-commit autoupdate
```

## Pull Request Process

1. **Create a feature branch:**
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make your changes:**
   - Write clear, concise code
   - Add tests for new functionality
   - Update documentation as needed
   - Follow the code style guidelines

3. **Run quality checks:**
   ```bash
    poetry run black .
    poetry run isort .
    # then the mypy, pylint, and pydocstyle commands in "Run All Checks"
    poetry run pydocstyle src/dmx
    TEST_TORCH_DEVICE=cpu poetry run pytest tests/bstats tests/stats tests/torch_stats tests/utils tests/harness tests/agent tests/tabular
   ```

4. **Commit your changes:**
   ```bash
   git add .
   git commit -m "Add feature: brief description"
   ```

   Pre-commit hooks will run automatically.

5. **Push to your fork:**
   ```bash
   git push origin feature/your-feature-name
   ```

6. **Create a Pull Request:**
   - Go to the GitHub repository
   - Click "New Pull Request"
   - Select your branch
   - Fill out the PR template with:
     - Description of changes
     - Related issue numbers
     - Testing performed
     - Breaking changes (if any)

7. **Address review feedback:**
   - Make requested changes
   - Push updates to the same branch
   - PR will update automatically

### PR Requirements

- All tests must pass
- Code coverage should not decrease
- Code must pass Black and isort checks
- Mypy type checking should pass
- The four CI-scoped pylint files must pass at `10.00/10`
- Pydocstyle must pass for all of `src/dmx`
- Documentation should be updated if needed

## Documentation

### Building Documentation Locally

```bash
# Install docs dependencies
poetry install --with docs

# Build documentation with warnings treated as errors
poetry run sphinx-build -W -b html docs/ docs/_build/html

# View documentation
open docs/_build/html/index.html  # macOS
xdg-open docs/_build/html/index.html  # Linux
```

### Documentation Style

- Use **reStructuredText** (.rst) for Sphinx documentation
- Follow existing documentation structure
- Include code examples where appropriate
- Use proper cross-references (`:class:`, `:func:`, `:meth:`)

### Agent Skills

The skills for coding agents have one source, `skills/src/`. Never edit the
copies in `.codex/skills/`, `.claude/skills/`, or `skills/dist/AGENTS.md`. After
you edit a skill, its references, or `skills/manifest.json`, regenerate them and
commit the result:

```bash
python harness/gen_skills.py          # write the copies
python harness/gen_skills.py --check  # what CI runs
poetry run pytest tests/harness/test_skills.py
```

The test fails if a skill names a tool, a tool argument, or a `dmx` API that does
not exist, so write tools as calls, for example `fit_model(structure="dpm")`.

## Releasing

There is no release automation. A release is done by hand, in this order:

1. **Prepare in a PR into `main`.** Bump the version in `pyproject.toml`, in
   `docs/conf.py` (`version` and `release`), and in the wheel name in the
   README Spark example. Rename the CHANGELOG `Unreleased` section to
   `## X.Y.Z (date)` and add a new empty `Unreleased`. Update
   `docs/whats_new.rst` and the README "What's new" block. Move finished plans
   to `harness/exec-plans/completed/` and run the `harness/` checks.
2. **Wait for every CI job to pass**, including Python 3.10 and 3.13 with and
   without spark. Don't skip a red job.
3. **Merge, then pull `main`.** Make sure local `main` equals `origin/main`.
4. **Build the docs PDF.** Where LaTeX is installed, run
   `poetry run sphinx-build -b latexpdf docs docs/_build/latex`, then
   `mkdir -p docs/_pdf && cp docs/_build/latex/*.pdf docs/_pdf/dmx-learn-X.Y.Z.pdf`.
   Keep exactly one PDF in `docs/_pdf/` (it is gitignored, so it is never
   committed). `[tool.poetry] include` in `pyproject.toml` puts it in the sdist
   only. A build with no PDF there succeeds without one, so check the next step.
5. **Smoke-test the build.** Run `poetry build`, confirm the sdist holds the PDF
   (`tar tzf dist/dmx_learn-X.Y.Z.tar.gz | grep pdf`), install the wheel into a
   clean venv (Python 3.10 or newer) with `[agent]`, and run `dmx --help`,
   `dmx-mcp --help`, and `import dmx.agent`.
6. **Tag** the merge commit with `git tag -a vX.Y.Z <commit>`, then push the tag.
7. **Create the GitHub release** with `gh release create vX.Y.Z`, using the
   highlights as the notes and attaching the wheel, the sdist, and
   the docs PDF from `docs/_pdf/`.
8. **Publish** with `poetry publish --dry-run`, then `poetry publish`. A PyPI
   version can't be replaced, so check the build first. Keep only the wheel and
   sdist in `dist/`.
9. **Verify from PyPI** by installing `dmx-learn[agent]==X.Y.Z` into a clean
   venv and running `dmx --help`.

## IDE Configuration

### VS Code

Recommended VS Code settings are available in `.vscode-recommended/`. To use them:

```bash
cp .vscode-recommended/* .vscode/
```

Or merge with your existing `.vscode/settings.json` if you have personal customizations.

The recommended settings include:
- Black formatter with format-on-save
- isort import organization
- Pylint, mypy, and pydocstyle integration
- pytest configuration
- Recommended extensions

### PyCharm / IntelliJ IDEA

See `.pycharm-config.md` for detailed PyCharm configuration instructions including:
- Poetry environment setup
- Black and isort integration
- Linting and type checking configuration
- Testing setup
- File watchers

## Questions or Issues?

- **Bug Reports:** Open an issue on GitHub with a clear description and reproduction steps
- **Feature Requests:** Open an issue describing the feature and use case
- **Questions:** Open a discussion or issue on GitHub

## License

By contributing to dmx-learn, you agree that your contributions will be licensed under the -3-Clause License.

---

Thank you for contributing to dmx-learn! 🎉
