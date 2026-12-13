# Contributing

## Setup

```bash
uv sync --extra dev
uv run pytest -m cpu
```

Tests marked `gpu` need a CUDA GPU and model weights and skip themselves otherwise. CI runs the commands below on every pull request:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -m cpu
```

## Adding a model

1. Add `configs/model/<name>.yaml` with a commit hash for the model and tokenizer, the expected geometry, RoPE settings, QK-norm
   and BOS behavior.
2. If the family is new, add its RoPE check in `src/kvport/rope/` and its BOS check in `src/kvport/model_io/`, and call them from
   `_assert_rope_scaling` and `_assert_family_conventions` in `src/kvport/model_io/base.py`.
3. Extend `tests/unit/test_model_pins.py`, `test_rope_scaling.py` and `test_model_family_conventions.py`.
4. On a GPU, run `uv run pytest -m gpu`.

Take cos/sin tables from the checkpoint's own rotary module. Do not compute frequencies by hand.

## Adding a mapper

1. Implement it in `src/kvport/mappers/` and export it from the package.
2. Add its name to `MapperConfig.kind` in `src/kvport/config.py` and a file in `configs/mapper/`.
3. Compare it with the ridge map on the dev split. Do not use the test split to choose or tune a mapper.
4. Test it on a small case with a known answer, as `tests/unit/test_ridge.py` does.

## Pull requests

- Keep each pull request to one change and explain why it is needed.
- Add or update tests, and update the docs when behavior changes.
- Do not edit stored results in `artifacts/manifests/` by hand. Regenerate them and state the command.
- Do not relax a tolerance in `specs/numerics.yaml` in the same change that needs it.
- Do not commit model weights, captured caches or `.env` files.
