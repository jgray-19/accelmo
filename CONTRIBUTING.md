# Contributing

1. Clone the repository and install: `uv sync --extra dev --extra test --extra tracking --extra monitor`.
2. Install the hooks once: `uv run pre-commit install`.
3. Run the fast tests with `uv run pytest -m "not slow"` and the convergence and end-to-end tests with `uv run pytest -m slow`. Markers and layout are in [tests/README.md](tests/README.md).
4. Format and lint with a line length of 100: `uv run ruff format src tests` and `uv run ruff check src tests`.
5. Build the docs with `uv sync --extra docs`, then `cd docs && uv run make html`.

Changes to public behaviour need a test of the physical result and a line in `CHANGELOG.md`. The API is not kept backwards compatible while the package is alpha.

## Releases

1. Set the version in `pyproject.toml` and `CITATION.cff`, then run `uv lock`.
2. Date the version's section in `CHANGELOG.md` and merge.
3. Publish a GitHub release tagged `v<version>`. This uploads the package to PyPI.
