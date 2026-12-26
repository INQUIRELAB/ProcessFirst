"""Lazily loaded learned experts used by the tools (deployment = chrono-split checkpoints).

Every loader raises ``ExpertUnavailable`` with the exact missing artifact rather than
substituting anything.
"""

from __future__ import annotations

import json
import pickle
from functools import cached_property

from synthesis_planner.paths import CHECKPOINT_DIR, PROCESSED_DIR, RECIPE_BUNDLE_DIR, REPORTS_DIR

DEPLOY_SPLIT = "chrono"
# Chosen by reports/ml/retrieval_eval.json: hybrid BM25 + MiniLM beats BM25 alone and hybrid with
# mean-pooled MatBERT on every ranking metric (MatBERT embeddings pass the self-retrieval sanity check,
# so the gap is a property of the untuned encoder, not a loading fault).
DEPLOY_DENSE_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
# Condition experts are trained on Dataset A only, whose chronological split has its own cutoffs.
CONDITIONS_SPLIT_FOR = {"chrono": "chrono_A"}


class ExpertUnavailable(RuntimeError):
    pass


class Resources:
    def __init__(self, deploy_split: str = DEPLOY_SPLIT, dense_encoder: str | None = DEPLOY_DENSE_ENCODER):
        self.split = deploy_split
        self.dense_encoder = dense_encoder

    @cached_property
    def precursor_model(self):
        # Primary: Sequence-to-sequence recipe predictor (K=300 vocabulary)
        if (RECIPE_BUNDLE_DIR / "checkpoints" / "seed0").exists():
            from synthesis_planner.models.precursors.recipe_transformer import RecipeTransformerPredictor
            return RecipeTransformerPredictor.load(RECIPE_BUNDLE_DIR)

        # Fallback baseline
        from synthesis_planner.models.precursors.element_selector import ElementSelectorModel
        d = CHECKPOINT_DIR / "precursors" / f"element_selector_{self.split}"
        if not (d / "element_selector.pt").exists():
            raise ExpertUnavailable(f"precursor checkpoint missing: {d}; run training/precursor_pipeline.py")
        return ElementSelectorModel.load(d)

    @cached_property
    def conditions(self) -> dict:
        from synthesis_planner.models.conditions.models import QuantileXGB
        import xgboost as xgb
        d = CHECKPOINT_DIR / "conditions" / CONDITIONS_SPLIT_FOR.get(self.split, self.split)
        out = {}
        for name in ("max_heating_T_C", "log10_max_heating_time_h"):
            p = d / f"xgb_{name}.json"
            if not p.exists():
                raise ExpertUnavailable(f"conditions checkpoint missing: {p}")
            out[name] = QuantileXGB.load(p)
        p = d / "xgb_atmosphere.json"
        if p.exists():
            clf = xgb.XGBClassifier()
            clf.load_model(p)
            clf.set_params(device="cuda")
            out["atmosphere"] = (clf, json.loads((d / "atmosphere_classes.json").read_text(encoding="utf-8")))
        return out

    @cached_property
    def stage_aware_conditions(self):
        from synthesis_planner.models.conditions.stage_aware import StageAwareTemperatureExpert
        d = CHECKPOINT_DIR / "conditions" / "stage_aware_chrono_A"
        if not d.exists():
            raise ExpertUnavailable(f"stage-aware conditions checkpoint missing: {d}")
        return StageAwareTemperatureExpert(d)

    @cached_property
    def impurity(self):
        import xgboost as xgb
        d = CHECKPOINT_DIR / "impurity" / self.split
        p = d / "xgb_impurity.json"
        if not p.exists():
            raise ExpertUnavailable(f"impurity checkpoint missing: {p}")
        clf = xgb.XGBClassifier()
        clf.load_model(p)
        clf.set_params(device="cuda")
        with open(d / "isotonic.pkl", "rb") as fh:
            iso = pickle.load(fh)
        rep = json.loads((REPORTS_DIR / "ml" / f"impurity_{self.split}.json").read_text(encoding="utf-8"))
        return clf, iso, rep

    @cached_property
    def retriever(self):
        import pandas as pd
        from synthesis_planner.models.retrieval.hybrid import DenseEncoder, HybridRetriever, documents_from_records
        from synthesis_planner.training.precursor_pipeline import usable
        df = pd.read_parquet(PROCESSED_DIR / "records.parquet")
        df = usable(df[df["is_canonical"]])
        docs = documents_from_records(df)
        if not self.dense_encoder:
            return HybridRetriever(docs, None)
        cache = CHECKPOINT_DIR / "retrieval" / f"emb_all_{self.dense_encoder.replace('/', '__')}.npy"
        return HybridRetriever.with_cached_embeddings(docs, DenseEncoder(self.dense_encoder), cache)

    @cached_property
    def pinn_status(self) -> dict:
        """Seed-robust verdicts of PINN variants (only VALIDATED variants may be used by tools)."""
        from synthesis_planner.evaluation.pinn_verification import family_verdicts
        return family_verdicts(REPORTS_DIR / "validation")
