"""Structured model card generation (Markdown/JSON) from specs and data."""

from __future__ import annotations

import json
from collections import Counter


def dataset_stats(rows):
    rows = list(rows or [])
    if not rows:
        return {"rows": 0, "columns": {}, "label_distribution": {}}
    columns = {}
    keys = sorted({k for r in rows for k in r})
    for key in keys:
        values = [r.get(key) for r in rows]
        missing = sum(1 for v in values if v is None or v == "")
        numeric = [float(v) for v in values if isinstance(v, (int, float))]
        entry = {"missing_rate": round(missing / len(rows), 6)}
        if numeric:
            entry.update(
                {
                    "type": "numeric",
                    "min": min(numeric),
                    "max": max(numeric),
                    "mean": round(sum(numeric) / len(numeric), 6),
                }
            )
        else:
            entry.update({"type": "categorical", "distinct": len({str(v) for v in values})})
        columns[key] = entry
    distribution = {}
    if any("label" in r for r in rows):
        counts = Counter(str(r.get("label")) for r in rows)
        distribution = {k: round(v / len(rows), 6) for k, v in sorted(counts.items())}
    return {"rows": len(rows), "columns": columns, "label_distribution": distribution}


def build_model_card(spec, dataset_rows=None):
    spec = spec or {}
    card = {
        "model_name": spec.get("model_name", "Untitled Model"),
        "version": spec.get("version", "0.1.0"),
        "description": spec.get("description", ""),
        "intended_use": spec.get("intended_use", []),
        "out_of_scope": spec.get("out_of_scope", []),
        "metrics": spec.get("metrics", {}),
        "limitations": spec.get("limitations", []),
        "bias_risks": spec.get("bias_risks", []),
        "training_data": dataset_stats(dataset_rows) if dataset_rows is not None else {},
        "owners": spec.get("owners", []),
    }
    return card


def render_markdown(card):
    lines = [f"# Model Card: {card['model_name']} (v{card['version']})", ""]
    if card.get("description"):
        lines += [card["description"], ""]
    lines += ["## Intended Use", ""]
    lines += [f"- {item}" for item in card.get("intended_use") or []] or ["- Not specified."]
    lines += ["", "## Out of Scope", ""]
    lines += [f"- {item}" for item in card.get("out_of_scope") or []] or ["- Not specified."]
    lines += ["", "## Metrics", ""]
    metrics = card.get("metrics") or {}
    if metrics:
        lines += ["| Metric | Value |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in sorted(metrics.items())]
    else:
        lines.append("No metrics recorded.")
    stats = card.get("training_data") or {}
    if stats:
        lines += ["", "## Training Data", ""]
        lines.append(f"- Rows: {stats.get('rows', 0)}")
        dist = stats.get("label_distribution") or {}
        if dist:
            lines.append(
                "- Label distribution: "
                + ", ".join(f"{k}={v:.2%}" for k, v in sorted(dist.items()))
            )
    for title, key in (("Limitations", "limitations"), ("Bias Risks", "bias_risks")):
        items = card.get(key) or []
        if items:
            lines += ["", f"## {title}", ""]
            lines += [f"- {item}" for item in items]
    lines.append("")
    return "\n".join(lines)


def render_json(card):
    return json.dumps(card, indent=2, sort_keys=True)
