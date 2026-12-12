"""A malformed historical config must be flagged without losing valid metrics."""
import importlib.util
import json
from pathlib import Path


def test_malformed_historical_config_is_reported(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("audit", Path("scripts/audit_journal_results.py"))
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    legacy = tmp_path / "legacy"
    metrics = legacy / "results" / "eval" / "run1" / "metrics.json"
    metrics.parent.mkdir(parents=True)
    metrics.write_text(json.dumps({"run_id": "run1", "values": [0.1, 0.2]}))
    config = legacy / "results" / "hydra" / "run1" / ".hydra" / "config.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("seed: 0\n  invalid: :\n")
    source = tmp_path / "significance.json"
    source.write_text(json.dumps({"comparisons": [{"name": "test", "a": [0.1, 0.2], "b": [0.3, 0.4]}]}))
    output = tmp_path / "audit.json"
    monkeypatch.setattr("sys.argv", ["audit", "--legacy-root", str(legacy), "--spec", str(source), "--output", str(output)])
    audit.main()
    data = json.loads(output.read_text())
    assert data["metrics_files"] == 1
    assert len(data["config_read_failures"]) == 1
    assert data["significance_comparison_arms"][0]["matches"][0]["json_path"] == "/values"
