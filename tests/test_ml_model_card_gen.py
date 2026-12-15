import json

from ml_model_card_gen import build_model_card, dataset_stats, render_markdown
from ml_model_card_gen.cli import main

SPEC = {
    "model_name": "ChurnNet",
    "version": "1.2.0",
    "description": "Predicts churn",
    "intended_use": ["retention campaigns"],
    "out_of_scope": ["pricing"],
    "metrics": {"roc_auc": 0.91, "accuracy": 0.88},
    "limitations": ["Trained on EU data only"],
}
ROWS = [
    {"label": "churn", "age": 30},
    {"label": "stay", "age": None},
    {"label": "churn", "age": 50},
]


def test_card_and_stats():
    stats = dataset_stats(ROWS)
    assert stats["rows"] == 3
    assert stats["label_distribution"]["churn"] == round(2 / 3, 6)
    assert stats["columns"]["age"]["missing_rate"] == round(1 / 3, 6)
    card = build_model_card(SPEC, dataset_rows=ROWS)
    md = render_markdown(card)
    assert "# Model Card: ChurnNet (v1.2.0)" in md
    assert "| roc_auc | 0.91 |" in md
    assert "Trained on EU data only" in md


def test_cli(tmp_path, capsys):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(SPEC))
    data = tmp_path / "d.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in ROWS))
    assert main(["--input", str(spec), "--dataset", str(data), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["training_data"]["rows"] == 3
