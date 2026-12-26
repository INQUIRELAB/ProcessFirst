"""Physics-grounded solid-state reaction kinetics and diffusion verification.

Integrates:
1. Precursor experimental melting points and Tammann temperature screening (T_synthesis >= 0.5 Tm).
2. NIST experimental diffusion measurements (D0, Ea) and universal Brown-Ashby scaling.
3. Jander D3 and Ginstling-Brounshtein D4 non-isothermal product-layer diffusion integration.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from synthesis_planner.chem.formula import parse_formula, try_parse
from synthesis_planner.paths import PROCESSED_DIR
from synthesis_planner.physics.kinetics.melting_points import (
    get_precursor_melting_point_K,
    get_refractory_bottleneck,
)
from synthesis_planner.physics.kinetics.solid_state import (
    TemperatureProgram,
    reaction_progress,
)

log = logging.getLogger(__name__)

R = 8.314462618  # J / (mol K)

_NIST_DIFFUSION_CACHE: pd.DataFrame | None = None


def get_nist_diffusion_data() -> pd.DataFrame:
    global _NIST_DIFFUSION_CACHE
    if _NIST_DIFFUSION_CACHE is None:
        p = PROCESSED_DIR / "physics_reference" / "nist_diffusion_extracted.parquet"
        if p.exists():
            try:
                _NIST_DIFFUSION_CACHE = pd.read_parquet(p)
            except Exception as ex:
                log.warning("Failed to load NIST diffusion parquet: %s", ex)
                _NIST_DIFFUSION_CACHE = pd.DataFrame()
        else:
            _NIST_DIFFUSION_CACHE = pd.DataFrame()
    return _NIST_DIFFUSION_CACHE


@dataclass
class KineticVerificationResult:
    status: str  # "diffusion_completed" | "partial_conversion" | "frozen_kinetics" | "sluggish_diffusion" | "unknown"
    verdict: str  # "pass" | "warn" | "fail" | "unknown"
    tammann_passed: bool | None
    synthesis_temperature_C: float
    synthesis_duration_h: float
    refractory_precursor: str | None
    refractory_Tm_C: float | None
    tammann_temperature_C: float | None
    final_conversion_alpha: float | None
    time_to_95_conversion_h: float | None
    model_used: str
    parameters: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "verdict": self.verdict,
            "tammann_passed": self.tammann_passed,
            "synthesis_temperature_C": self.synthesis_temperature_C,
            "synthesis_duration_h": self.synthesis_duration_h,
            "refractory_precursor": self.refractory_precursor,
            "refractory_Tm_C": self.refractory_Tm_C,
            "tammann_temperature_C": self.tammann_temperature_C,
            "final_conversion_alpha": self.final_conversion_alpha,
            "time_to_95_conversion_h": self.time_to_95_conversion_h,
            "model_used": self.model_used,
            "parameters": self.parameters,
            "provenance": self.provenance,
            "summary": self.summary,
        }


def find_nist_diffusivity(precursors: list[str], target: str) -> tuple[float, float, str] | None:
    """Attempt to find measured (D0, Ea) in NIST diffusion dataset for elements in reaction."""
    df = get_nist_diffusion_data()
    if df.empty:
        return None

    # Collect elements in precursors and target
    elements: set[str] = set()
    for s in precursors + [target]:
        try:
            parsed = try_parse(s)
            if parsed:
                elements.update(parsed.elements.keys())
        except Exception:
            pass

    # Search for pairwise measurements among elements
    sub = df[df["host_element"].isin(elements) & df["diffusing_element"].isin(elements)]
    sub_valid = sub.dropna(subset=["D0_m2_s", "Q_kJ_mol"])
    if not sub_valid.empty:
        # Prefer matching high-melting hosts
        row = sub_valid.sort_values(by="host_Tm_K", ascending=False).iloc[0]
        d0 = float(row["D0_m2_s"])
        ea_j = float(row["Q_kJ_mol"]) * 1000.0
        prov = f"NIST Diffusion Data Center (Measured {row['diffusing_element']} in {row['host_element']})"
        return d0, ea_j, prov

    return None


def verify_route_kinetics(
    target: str,
    precursors: list[str],
    T_C: float,
    duration_h: float = 10.0,
    particle_radius_um: float = 1.0,
    kinetic_model: str = "D4",  # Ginstling-Brounshtein 3D diffusion
) -> KineticVerificationResult:
    """Verify solid-state diffusion kinetics and Tammann boundary compliance."""
    T_K = T_C + 273.15
    duration_s = max(duration_h, 0.1) * 3600.0
    radius_m = max(particle_radius_um, 0.05) * 1e-6

    # 1. Identify Refractory Bottleneck Precursor & Tammann Rule
    bottleneck = get_refractory_bottleneck(precursors)
    if bottleneck is None:
        return KineticVerificationResult(
            status="unknown",
            verdict="unknown",
            tammann_passed=None,
            synthesis_temperature_C=T_C,
            synthesis_duration_h=duration_h,
            refractory_precursor=None,
            refractory_Tm_C=None,
            tammann_temperature_C=None,
            final_conversion_alpha=None,
            time_to_95_conversion_h=None,
            model_used=kinetic_model,
            summary="No experimental precursor melting points available for kinetic screening.",
        )

    ref_fmla, ref_Tm_K = bottleneck
    ref_Tm_C = ref_Tm_K - 273.15
    T_tammann_K = 0.5 * ref_Tm_K
    T_tammann_C = T_tammann_K - 273.15

    # Tammann boundary: bulk cation lattice diffusion is frozen below 0.5 Tm
    tammann_passed = (T_K >= T_tammann_K - 5.0)

    # 2. Estimate Diffusivity (D0, Ea)
    nist_match = find_nist_diffusivity(precursors, target)
    if nist_match is not None:
        D0_m2_s, Ea_J_mol, prov_desc = nist_match
    else:
        # Universal Sherby-Simnad / Brown-Ashby relation for refractory solids:
        # Ea ≈ 18.0 · R · Tm
        Ea_J_mol = 18.0 * R * ref_Tm_K
        D0_m2_s = 1.0e-4  # m^2 / s
        prov_desc = f"Universal Brown-Ashby scaling (Ea = 18 R Tm of {ref_fmla})"

    # 3. Integrate Reaction Progress
    prog = TemperatureProgram.isothermal_with_ramp(T_K, duration_s, ramp_K_per_s=5.0 / 60.0)
    try:
        kin_res = reaction_progress(kinetic_model, prog, D0_m2_s, Ea_J_mol, radius_m)
        alpha = kin_res.final_alpha if kin_res.final_alpha is not None else 0.0
        t95_s = kin_res.time_to_alpha_s.get("0.95")
        t95_h = (t95_s / 3600.0) if t95_s is not None else None
    except Exception as ex:
        log.warning("Kinetic integration failed: %s", ex)
        alpha = 0.0
        t95_h = None

    params = {
        "D0_m2_s": D0_m2_s,
        "Ea_kJ_mol": Ea_J_mol / 1000.0,
        "particle_radius_um": particle_radius_um,
        "rate_law": kinetic_model,
    }
    prov = {
        "source": prov_desc,
        "refractory_precursor": ref_fmla,
        "refractory_Tm_K": ref_Tm_K,
        "tammann_Tm_K": T_tammann_K,
    }

    # 4. Formulate Decision Verdict
    if not tammann_passed:
        status = "frozen_kinetics"
        verdict = "fail"
        summary = (
            f"Solid-state cation diffusion is frozen: synthesis temperature ({T_C:.0f} °C) is below "
            f"the Tammann threshold ({T_tammann_C:.0f} °C) of refractory precursor {ref_fmla} "
            f"(Tm = {ref_Tm_C:.0f} °C)."
        )
    elif alpha >= 0.95:
        status = "diffusion_completed"
        verdict = "pass"
        t_note = f" (reaches 95% in {t95_h:.1f} h)" if t95_h else ""
        summary = (
            f"Kinetic diffusion completed (α = {alpha:.3f} >= 0.95) within {duration_h:.1f} h "
            f"at {T_C:.0f} °C{t_note} (Tammann threshold: {T_tammann_C:.0f} °C)."
        )
    elif alpha >= 0.50:
        status = "partial_conversion"
        verdict = "warn"
        t_note = f"; reaches 95% in {t95_h:.1f} h" if t95_h else ""
        summary = (
            f"Partial solid-state diffusion (α = {alpha:.3f}): reaction is incomplete in {duration_h:.1f} h "
            f"at {T_C:.0f} °C{t_note}; multiphase mixture expected unless dwell time or temperature is increased."
        )
    else:
        status = "sluggish_diffusion"
        verdict = "fail"
        summary = (
            f"Sluggish diffusion (α = {alpha:.3f} < 0.50) after {duration_h:.1f} h at {T_C:.0f} °C. "
            f"Product-layer diffusion severely limits reaction progress."
        )

    return KineticVerificationResult(
        status=status,
        verdict=verdict,
        tammann_passed=tammann_passed,
        synthesis_temperature_C=T_C,
        synthesis_duration_h=duration_h,
        refractory_precursor=ref_fmla,
        refractory_Tm_C=ref_Tm_C,
        tammann_temperature_C=T_tammann_C,
        final_conversion_alpha=alpha,
        time_to_95_conversion_h=t95_h,
        model_used=kinetic_model,
        parameters=params,
        provenance=prov,
        summary=summary,
    )

