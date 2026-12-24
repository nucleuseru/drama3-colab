# Contributing to drama3-colab

Contributions are welcome!

## Local Development Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v
```

## Guidelines

- Keep local dependencies minimal (`typer` and `rich` only for runtime).
- Add or update unit tests in `tests/test_drama3_colab.py` for any new CLI commands, config options, or remote script changes.
- Never commit generated `.wav` files, personal voice profiles, or credentials.
