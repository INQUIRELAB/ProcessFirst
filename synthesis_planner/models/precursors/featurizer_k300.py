"""Target composition featurizer for the K=300 Recipe Transformer.

Produces the 264-dimensional standardized composition feature vector matching
artifacts/feature_manifest.json:
- 0..132:   MagpieData ElementProperty (22 features x 6 statistics)
- 132..138: Stoichiometry Lp norms (p in [0, 2, 3, 5, 7, 10])
- 138..256: ElementFraction over 118 elements
- 256..264: ValenceOrbital (s, p, d, f; avg, frac)
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Union

import numpy as np
from pymatgen.core import Composition

from synthesis_planner.chem.formula import parse_formula
from synthesis_planner.paths import RECIPE_BUNDLE_DIR


class CompositionFeaturizerK300:
    """Computes standardized 264-dim composition features for the recipe transformer."""

    def __init__(self, manifest_path: Union[str, Path] | None = None):
        if manifest_path is None:
            manifest_path = RECIPE_BUNDLE_DIR / "artifacts" / "feature_manifest.json"
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Feature manifest not found: {self.manifest_path}")

        with open(self.manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        scaler = manifest.get("scaler", {})
        if "mean" not in scaler or "scale" not in scaler:
            raise ValueError(f"Scaler mean/scale missing in manifest {self.manifest_path}")

        self.mean = np.array(scaler["mean"], dtype=np.float32)
        self.scale = np.array(scaler["scale"], dtype=np.float32)
        if len(self.mean) != 264 or len(self.scale) != 264:
            raise ValueError(f"Expected 264-dim scaler parameters, got {len(self.mean)}")

        # Initialize matminer featurizers
        from matminer.featurizers.composition import (
            ElementProperty,
            Stoichiometry,
            ElementFraction,
            ValenceOrbital,
        )

        self._ep = ElementProperty(
            data_source="magpie",
            features=[
                "Number", "MendeleevNumber", "AtomicWeight", "MeltingT",
                "Column", "Row", "CovalentRadius", "Electronegativity",
                "NsValence", "NpValence", "NdValence", "NfValence", "NValence",
                "NsUnfilled", "NpUnfilled", "NdUnfilled", "NfUnfilled", "NUnfilled",
                "GSvolume_pa", "GSbandgap", "GSmagmom", "SpaceGroupNumber",
            ],
            stats=["minimum", "maximum", "range", "mean", "avg_dev", "mode"],
        )
        self._st = Stoichiometry(p_list=[0, 2, 3, 5, 7, 10], num_atoms=False)
        self._ef = ElementFraction()
        self._vo = ValenceOrbital(props=["avg", "frac"], orbitals=["s", "p", "d", "f"])

    @lru_cache(maxsize=10000)
    def featurize(self, formula_or_comp: str) -> np.ndarray:
        """Compute standardized 264-dim float32 feature vector for a composition."""
        clean = formula_or_comp.replace("(cr)", "").replace("(s)", "").strip()
        try:
            parsed = parse_formula(clean)
            comp = Composition(parsed.reduced)
        except Exception:
            comp = Composition(clean)

        v_ep = self._ep.featurize(comp)
        v_st = self._st.featurize(comp)
        v_ef = self._ef.featurize(comp)
        v_vo = self._vo.featurize(comp)

        raw = np.concatenate([v_ep, v_st, v_ef, v_vo]).astype(np.float32)
        standardized = (raw - self.mean) / self.scale
        return standardized.astype(np.float32)
