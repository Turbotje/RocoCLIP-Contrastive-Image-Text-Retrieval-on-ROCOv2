.PHONY: install lint test train eval demo

install:
	uv sync

lint:
	uv run ruff check . && uv run ruff format --check .

test:
	uv run pytest -m "not slow"

train:
	uv run rocov2clip-train --config configs/baseline.yaml

eval:
	uv run rocov2clip-eval --ckpt runs/baseline/best.pt --split test

