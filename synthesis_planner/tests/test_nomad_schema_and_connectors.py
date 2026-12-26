"""Unit and integration tests for NOMAD unified process schema and multi-source connectors."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from synthesis_planner.data.connectors.ald_connector import map_ald_to_nomad
from synthesis_planner.data.connectors.htem_connector import map_htem_to_nomad
from synthesis_planner.data.connectors.list_2dcc_connector import ingest_2dcc_list_export
from synthesis_planner.data.connectors.paradim_connector import map_paradim_to_nomad
from synthesis_planner.data.connectors.pld_bert_connector import (
    extract_pld_from_literature_text,
    parse_pld_conll_file,
)
from synthesis_planner.data.nomad_process_schema import (
    NOMADChamberEnvironment,
    NOMADMethodFamily,
    NOMADOutcomeSpec,
    NOMADPrecursorSpec,
    NOMADProcessStep,
    NOMADSubstrateSpec,
    NOMADSynthesisOutcome,
    NOMADSynthesisProcess,
)
from synthesis_planner.paths import DATA_DIR, PROCESSED_DIR


def test_nomad_process_schema_and_flat_record():
    proc = NOMADSynthesisProcess(
        process_id="TEST_001",
        source_database="TestDB",
        source_identifier="T1",
        method_family=NOMADMethodFamily.PULSED_LASER_DEPOSITION,
        target_material="SrTiO3",
        target_elements=["Sr", "Ti", "O"],
        product_form="thin_film",
        precursors=[NOMADPrecursorSpec(formula_or_name="SrTiO3 target", role="target")],
        substrate=NOMADSubstrateSpec(material="LaAlO3", substrate_temperature_C=750.0),
        environment=NOMADChamberEnvironment(growth_pressure_mtorr=100.0, gases=["O2"], atmosphere_kind="oxygen", containment_kind="pld_chamber"),
        steps=[NOMADProcessStep(step_index=0, step_name="pld_growth", step_kind="deposition", temperature_C=750.0, duration_min=30.0)],
        outcome=NOMADOutcomeSpec(synthesis_outcome=NOMADSynthesisOutcome.SUCCESS, has_xrd=True, has_rheed=True),
    )
    flat = proc.to_flat_record()
    assert flat["process_id"] == "TEST_001"
    assert flat["method_family"] == "pulsed_laser_deposition"
    assert flat["primary_temperature_C"] == 750.0
    assert flat["has_xrd"] is True
    assert flat["has_rheed"] is True
    parsed_steps = json.loads(flat["steps_json"])
    assert len(parsed_steps) == 1
    assert parsed_steps[0]["step_kind"] == "deposition"


def test_htem_connector_mapping():
    sample_libs = [
        {
            "id": 99901,
            "num": 44,
            "elements": ["Zn", "Mg", "O"],
            "quality": 3,
            "has_xrd": 44,
            "has_xrf": 44,
            "has_opt": 0,
            "has_ele": 0,
            "deposition_compounds": ["ZnO", "MgO"],
            "deposition_power": [60, 40],
            "deposition_gases": ["Ar", "O2"],
            "deposition_sample_time_min": 45.0,
            "deposition_substrate_material": "Glass",
            "deposition_base_pressure_mtorr": 1e-4,
            "deposition_initial_temp_c": 250.0,
        },
        {
            "id": 99902,
            "num": 44,
            "elements": ["Ba", "Ti", "O"],
            "quality": 2,
            "has_xrd": 10,
            "has_xrf": 44,
            "has_opt": 0,
            "has_ele": 0,
            "deposition_compounds": ["BaTiO3"],
            "deposition_cycles": 500,
            "deposition_energy": 350.0,
            "deposition_rep_rate": 10.0,
            "deposition_ts_distance": 5.0,
            "deposition_growth_pressure_mtorr": 100.0,
            "deposition_initial_temp_c": 700.0,
        },
    ]
    procs = map_htem_to_nomad(sample_libs)
    assert len(procs) == 2
    assert procs[0].method_family == NOMADMethodFamily.SPUTTER_DEPOSITION
    assert procs[0].outcome.has_xrd is True
    assert procs[0].is_combinatorial_library is True
    assert procs[1].method_family == NOMADMethodFamily.PULSED_LASER_DEPOSITION
    assert procs[1].steps[0].laser_energy_mJ == 350.0
    assert procs[1].environment.growth_pressure_mtorr == 100.0


def test_paradim_connector_mapping():
    payload = {
        "mbe_collections": [
            {
                "collection_id": "abc123",
                "collection_name": "test-mbe-01",
                "description": "Epitaxial LaNiO3 grown on LSAT",
                "folders": ["Growth Logs", "RHEED", "XRD"],
                "has_rheed": True,
                "has_xrd": True,
                "has_electrical": False,
                "has_microscopy": True,
                "has_spectroscopy": False,
                "growth_items": [{"_id": "item1", "name": "log1.txt"}],
            }
        ],
        "parsed_molly_recipes": [
            {
                "filename": "test/NdNiO3.cmd",
                "target_hint": "NdNiO3",
                "cpoints": ["Nd_cell", "Ni_cell", "O3_valve"],
                "std_flux": 5.0e13,
                "std_grow": 1.0,
                "creation_date": "2020-01-01",
                "raw_preview": "CPOINT Nd_cell",
            }
        ],
    }
    procs = map_paradim_to_nomad(payload)
    assert len(procs) == 2
    methods = {p.method_family for p in procs}
    assert methods == {NOMADMethodFamily.MOLECULAR_BEAM_EPITAXY}
    recipe_proc = [p for p in procs if p.target_material == "NdNiO3"][0]
    assert recipe_proc.outcome.has_rheed is True
    assert len(recipe_proc.precursors) >= 2


def test_ald_connector_on_downloaded_data():
    ald_dir = DATA_DIR / "external" / "ald"
    if not (ald_dir / "filtered_ald_processes.csv").exists():
        pytest.skip("AtomicLimits ALD external CSV not downloaded")
    procs, prec_props = map_ald_to_nomad(ald_dir)
    assert len(procs) >= 100
    assert len(prec_props) >= 10
    assert all(p.method_family == NOMADMethodFamily.ATOMIC_LAYER_DEPOSITION for p in procs)
    assert any(p.outcome.growth_per_cycle_A is not None for p in procs)


def test_pld_bert_conll_and_regex_extraction(tmp_path: Path):
    conll = tmp_path / "sample.txt"
    conll.write_text(
        "\n".join([
            "SrTiO3 B-MAT",
            "thin O",
            "films O",
            "grown O",
            "at O",
            "750 B-TEMP",
            "C I-TEMP",
            "using O",
            "KrF B-LASER",
            "laser O",
            "at O",
            "100 B-PRES",
            "mTorr I-PRES",
            "",
        ]),
        encoding="utf-8",
    )
    conll_procs = parse_pld_conll_file(conll)
    assert len(conll_procs) == 1
    assert conll_procs[0].method_family == NOMADMethodFamily.PULSED_LASER_DEPOSITION
    assert "SrTiO3" in conll_procs[0].target_material

    lit_proc = extract_pld_from_literature_text(
        "Epitaxial BaTiO3 films were deposited on SrTiO3 substrates at 780 °C in 120 mTorr oxygen using a 248 nm KrF excimer laser at 10 Hz.",
        doc_id="LIT_TEST_1",
        doi="10.0000/test",
    )
    assert lit_proc is not None
    assert lit_proc.method_family == NOMADMethodFamily.PULSED_LASER_DEPOSITION
    assert lit_proc.steps[0].temperature_C == pytest.approx(780.0)


def test_2dcc_list_failed_growth_ingestion(tmp_path: Path):
    export_csv = tmp_path / "list_sample.csv"
    export_csv.write_text(
        "sample_id,target_material,method,substrate,temperature_C,outcome,precursors\n"
        "LIST_01,MoS2,MOCVD,Sapphire,750,failed,Mo(CO)6;H2S\n"
        "LIST_02,WSe2,MBE,Al2O3,600,success,W;Se\n",
        encoding="utf-8",
    )
    procs = ingest_2dcc_list_export(export_csv)
    assert len(procs) == 2
    assert procs[0].outcome.synthesis_outcome == NOMADSynthesisOutcome.FAILED
    assert procs[1].outcome.synthesis_outcome == NOMADSynthesisOutcome.SUCCESS


def test_unified_nomad_parquet_integrity():
    parquet_path = PROCESSED_DIR / "nomad_unified_processes.parquet"
    assert parquet_path.exists(), f"Missing unified parquet at {parquet_path}"
    df = pd.read_parquet(parquet_path, columns=["process_id", "source_database", "method_family", "product_form", "steps_json"])
    assert len(df) > 90000
    sources = set(df["source_database"].unique())
    assert {"HTEM", "PARADIM", "AtomicLimits_ALD", "PLD_BERT_Extractor"}.issubset(sources)
    methods = set(df["method_family"].unique())
    assert {
        "bulk_solid_state",
        "sputter_deposition",
        "pulsed_laser_deposition",
        "molecular_beam_epitaxy",
        "atomic_layer_deposition",
    }.issubset(methods)
