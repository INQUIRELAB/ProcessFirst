import json

from synthesis_planner.evaluation.pinn_verification import family_verdicts


def _write(d, name, status):
    (d / f"pinn_verification_{name}.json").write_text(json.dumps({"verdict": {"status": status}}), encoding="utf-8")


def test_variant_needs_every_seed_to_pass(tmp_path):
    _write(tmp_path, "v1", "VALIDATED")
    _write(tmp_path, "v3", "VALIDATED")
    _write(tmp_path, "v3_seed2", "FAILED_VALIDATION")
    v = family_verdicts(tmp_path)
    assert v["v1"]["status"] == "NOT_REPLICATED"
    assert v["v2"]["runs"] == {"v2": "NOT_RUN"}
    assert v["v3"]["status"] == "FAILED_VALIDATION"
    _write(tmp_path, "v3_seed2", "VALIDATED")
    assert family_verdicts(tmp_path)["v3"]["status"] == "VALIDATED"


def test_missing_replicate_is_not_validated(tmp_path):
    _write(tmp_path, "v3", "VALIDATED")
    assert family_verdicts(tmp_path)["v3"]["status"] == "FAILED_VALIDATION"
