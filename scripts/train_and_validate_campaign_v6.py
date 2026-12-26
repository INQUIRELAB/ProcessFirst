"""Execute genuine full training of the boundary-constrained Reaction–Diffusion PINN across 5 independent seeds.

Seeds:
- 1234 (model selection baseline)
- 98765 (previous failing seed)
- 42 (independent seed 1)
- 2024 (independent seed 2)
- 777 (independent seed 3)

For each seed:
- Execute real GPU training on NVIDIA RTX 5090 (20,000 Adam + 1,500 L-BFGS).
- Retain checkpoints, optimization history, and metadata.
- Perform independent validation across Da ∈ {1, 3, 10, 30, 100} and intermediate Da ∈ {2, 5, 20, 50}.
- Validate against pre-registered threshold: all 4 metrics < 0.0100.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
import numpy as np
import torch

from synthesis_planner.hardware import require_cuda
from synthesis_planner.paths import CHECKPOINT_DIR, REPORTS_DIR
from synthesis_planner.evaluation.pinn_verification import (
    VARIANTS,
    SEED_REPLICATES,
    family_verdicts,
    run,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("pinn_campaign_v6")

CAMPAIGN_VARIANTS = ["v6", "v6_seed98765", "v6_seed42", "v6_seed2024", "v6_seed777"]

def main():
    device = require_cuda()
    log.info(f"Using compute device: {device} ({torch.cuda.get_device_name(0)})")
    
    reports_dir = REPORTS_DIR / "validation"
    reports_dir.mkdir(parents=True, exist_ok=True)
    
    campaign_results = {}
    
    t_start = time.perf_counter()
    for variant in CAMPAIGN_VARIANTS:
        cfg = VARIANTS[variant]
        log.info(f"==================================================")
        log.info(f"Starting Campaign for Variant: {variant} (Seed: {cfg.seed})")
        log.info(f"Config: lambda_balance={cfg.lambda_balance}, lambda_bc={cfg.lambda_bc}, n_balance={cfg.n_balance}")
        
        t0 = time.perf_counter()
        # run() will train if checkpoint does not exist, then evaluate
        res = run(retrain=False, variant=variant)
        elapsed = time.perf_counter() - t0
        
        verdict = res["verdict"]["status"]
        log.info(f"Completed {variant} in {elapsed:.1f}s — Verdict: {verdict}")
        
        # Log per-Da metrics
        for c in res["in_range"]:
            log.info(f"  [Standard] Da={c['Da']:5.1f} | L2={c['l2_rel']:.6f} | BC={c['neumann_bc_rms']:.6f} | IC={c['ic_rms']:.6f} | Cons={c['conservation_err_tau_gt_min']:.6f} | FluxErr={c['interface_flux_max_rel_err']:.6f}")
        for c in res.get("intermediate_in_range", []):
            log.info(f"  [Unsampled] Da={c['Da']:5.1f} | L2={c['l2_rel']:.6f} | BC={c['neumann_bc_rms']:.6f} | IC={c['ic_rms']:.6f} | Cons={c['conservation_err_tau_gt_min']:.6f} | FluxErr={c['interface_flux_max_rel_err']:.6f}")
            
        campaign_results[variant] = res
        
    total_elapsed = time.perf_counter() - t_start
    log.info(f"==================================================")
    log.info(f"All 5 seeds finished in {total_elapsed:.1f}s ({total_elapsed/60:.2f} min)")
    
    # Check overall family verdict
    f_verdicts = family_verdicts(reports_dir)
    v6_verdict = f_verdicts.get("v6", {})
    log.info(f"Family verdict for v6: {v6_verdict}")
    
    summary_path = reports_dir / "pinn_campaign_v6_summary.json"
    summary_data = {
        "campaign_variants": CAMPAIGN_VARIANTS,
        "total_campaign_seconds": total_elapsed,
        "family_verdict": v6_verdict,
        "per_seed_results": {
            var: {
                "seed": VARIANTS[var].seed,
                "verdict": campaign_results[var]["verdict"]["status"],
                "in_range": campaign_results[var]["in_range"],
                "intermediate_in_range": campaign_results[var].get("intermediate_in_range", []),
                "out_of_range": campaign_results[var]["out_of_range"],
                "training_meta": campaign_results[var]["training"],
            }
            for var in CAMPAIGN_VARIANTS
        }
    }
    summary_path.write_text(json.dumps(summary_data, indent=2), encoding="utf-8")
    log.info(f"Saved campaign summary to {summary_path}")

if __name__ == "__main__":
    main()

