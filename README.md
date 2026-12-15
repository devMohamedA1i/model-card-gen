# ml-model-card-gen

Generates structured Markdown/JSON Model Cards from a spec plus computed dataset statistics (label distribution, missingness, column summaries). A Python package for classical ML, feature engineering, and model evaluation that runs locally, with a test suite designed to pass completely offline.

## Problem

Model documentation written from memory drifts. This generator builds cards from a declarative spec and computes training-data stats directly from the dataset.

## Quickstart

1. Install:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

2. Generate a Markdown card:

```bash
ml-model-card-gen --input spec.json --dataset data.jsonl --output MODEL_CARD.md
```

3. Or JSON for registries:

```bash
ml-model-card-gen --input spec.json --format json
```

## Architecture

Specs carry name/version, intended/out-of-scope uses, metrics, limitations, and bias risks. Dataset stats compute numeric min/max/mean, categorical distinct counts, missing rates, and label distribution from JSONL rows.

## Usage

```python
from ml_model_card_gen import build_model_card, render_markdown

card = build_model_card(spec, dataset_rows=rows)
print(render_markdown(card))
```

CLI flags: required `--input PATH`, optional `--dataset PATH`, `--format {markdown,json}`, and `--output/-o`.

## License

Apache-2.0. See [LICENSE](LICENSE).
