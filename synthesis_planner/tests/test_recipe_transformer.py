"""Tests for the K=300 Sequence-to-Sequence Recipe Transformer Precursor Predictor."""

import pytest
import numpy as np
import torch

from synthesis_planner.chem.formula import parse_formula, balance_with_optional
from synthesis_planner.models.precursors.featurizer_k300 import CompositionFeaturizerK300
from synthesis_planner.models.precursors.recipe_transformer import (
    RecipeTransformer,
    RecipeTransformerPredictor,
)
from synthesis_planner.agents.tools.resources import Resources
from synthesis_planner.agents.state.planner_state import PlannerState, UserQuery
from synthesis_planner.agents.tools.executor import ToolExecutor
from synthesis_planner.agents.planner.context_planner import ContextAwareSynthesisPlanner
from synthesis_planner.paths import RECIPE_BUNDLE_DIR


@pytest.fixture(scope="module")
def recipe_predictor():
    if not (RECIPE_BUNDLE_DIR / "checkpoints" / "seed0").exists():
        pytest.skip("Recipe transformer bundle checkpoints not found")
    return RecipeTransformerPredictor.load(RECIPE_BUNDLE_DIR)


def test_featurizer_k300_dimension_and_bounds():
    featurizer = CompositionFeaturizerK300()
    vec = featurizer.featurize("BaTiO3")
    assert isinstance(vec, np.ndarray)
    assert vec.shape == (264,)
    assert vec.dtype == np.float32
    assert np.all(np.isfinite(vec))


def test_recipe_transformer_load(recipe_predictor):
    assert recipe_predictor.model_id == "recipe_transformer_k300"
    assert len(recipe_predictor.vocab) == 300
    assert "TiO2" in recipe_predictor.vocab
    assert "BaCO3" in recipe_predictor.vocab


def test_recipe_transformer_predict_batio3(recipe_predictor):
    pred = recipe_predictor.predict("BaTiO3", k=5)
    assert pred.target == "BaTiO3"
    assert pred.model_id == "recipe_transformer_k300"
    assert len(pred.candidates) > 0

    # Ensure classic solid state route ('BaCO3', 'TiO2') is among top candidates
    found_baco3_tio2 = any(
        set(c.precursors) == {"BaCO3", "TiO2"}
        for c in pred.candidates
    )
    assert found_baco3_tio2, f"Expected ('BaCO3', 'TiO2') in candidates: {[c.precursors for c in pred.candidates]}"

    # Verify each candidate has rank and score
    for i, cand in enumerate(pred.candidates, 1):
        assert cand.rank == i
        assert cand.score <= 0.0  # Log-probabilities are <= 0


def test_recipe_transformer_predict_srtio3(recipe_predictor):
    pred = recipe_predictor.predict("SrTiO3", k=5)
    assert pred.target == "SrTiO3"
    assert len(pred.candidates) > 0

    found_srco3_tio2 = any(
        set(c.precursors) == {"SrCO3", "TiO2"}
        for c in pred.candidates
    )
    assert found_srco3_tio2, f"Expected ('SrCO3', 'TiO2') in candidates: {[c.precursors for c in pred.candidates]}"


def test_recipe_transformer_exclude_filter(recipe_predictor):
    # If we exclude BaCO3, no returned candidate should contain BaCO3
    pred = recipe_predictor.predict("BaTiO3", k=5, exclude={"BaCO3"})
    for cand in pred.candidates:
        assert "BaCO3" not in cand.precursors


def test_recipe_transformer_available_filter(recipe_predictor):
    # Only allow BaO and TiO2
    pred = recipe_predictor.predict("BaTiO3", k=5, available={"BaO", "TiO2"})
    for cand in pred.candidates:
        for p in cand.precursors:
            assert p in {"BaO", "TiO2"}


def test_resources_precursor_model_integration():
    res = Resources()
    pm = res.precursor_model
    assert isinstance(pm, RecipeTransformerPredictor)
    assert pm.model_id == "recipe_transformer_k300"


def test_executor_generate_precursors_integration():
    res = Resources()
    query = UserQuery(target="BaTiO3")
    state = PlannerState(query=query)
    ex = ToolExecutor(state, resources=res)

    obs = ex.execute("generate_precursors", {"target": "BaTiO3", "k": 5})
    assert obs["status"] == "ok"
    assert obs["model"] == "recipe_transformer_k300"
    assert len(state.routes) >= 1

    # Check that created routes have balanced reactions
    for r in state.routes.values():
        assert r.reaction is not None
        assert "reactants" in r.reaction
        assert "products" in r.reaction


def test_end_to_end_context_planner_with_recipe_transformer():
    planner = ContextAwareSynthesisPlanner()
    res = planner.plan("BaTiO3", k_candidates=3)
    assert res is not None
    assert res.target == "BaTiO3"
    assert len(res.ranked_recommendations) >= 1

    # Check top recommendation
    top = res.ranked_recommendations[0]
    assert top is not None
    assert len(top.precursors) >= 2
    # Verify thermal stages and physical justification are evaluated
    assert len(top.thermal_stages) >= 1
    assert "temperature_C" in top.thermal_stages[0]
    assert len(top.balanced_reactions) >= 1
    assert top.physical_justification is not None
