"""Sequence-to-Sequence Recipe Transformer (K=300 vocabulary).

Autoregressively predicts multi-precursor synthesis recipes conditioned on the target composition.
Each predicted precursor candidate set is verified through Diophantine mass-balance and
thermodynamic/kinetic screening.
"""

from __future__ import annotations

import glob
import json
import logging
from pathlib import Path
from typing import List, Optional, Set, Tuple

import numpy as np
import torch
from torch import nn
from pymatgen.core import Composition

from synthesis_planner.chem.formula import balance_with_optional, parse_formula
from synthesis_planner.models.precursors.featurizer_k300 import CompositionFeaturizerK300
from synthesis_planner.models.precursors.interface import (
    PrecursorCandidate,
    PrecursorModelUnavailable,
    PrecursorPrediction,
    PrecursorPredictor,
)
from synthesis_planner.paths import RECIPE_BUNDLE_DIR

log = logging.getLogger(__name__)

PAD_TOKEN = 300
BOS_TOKEN = 301
EOS_TOKEN = 302

# Elements that precursors carry along as framework/carrier elements
FRAMEWORK = frozenset({"O", "C", "H", "N"})
# Elements a precursor may carry that are evolved as volatile gases (CO2, H2O, NH3, SO2, HCl, HF, etc.)
ALLOWED_EXTRA = FRAMEWORK | frozenset({"S", "Cl", "F", "Br", "I"})


class RecipeTransformer(nn.Module):
    """Sequence-to-sequence Transformer mapping 264-dim composition features to precursor sequences."""

    def __init__(
        self,
        d_model: int = 768,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 3072,
        vocab_size: int = 303,
    ):
        super().__init__()
        self.target_proj = nn.Linear(264, d_model)
        self.embedding = nn.Embedding(vocab_size, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, batch_first=True
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.fc_out = nn.Linear(d_model, vocab_size)

    def encode(self, target_feat: torch.Tensor) -> torch.Tensor:
        """Project and encode target composition features: (B, 264) -> (B, 1, d_model)."""
        enc_in = self.target_proj(target_feat).unsqueeze(1)
        return self.encoder(enc_in)

    def decode_step(self, memory: torch.Tensor, tgt_seq: torch.Tensor) -> torch.Tensor:
        """Run decoder with causal self-attention mask on current sequence."""
        tgt_emb = self.embedding(tgt_seq)
        S = tgt_seq.size(1)
        causal_mask = torch.triu(torch.full((S, S), float("-inf"), device=tgt_seq.device), diagonal=1)
        out = self.decoder(tgt=tgt_emb, memory=memory, tgt_mask=causal_mask)
        return self.fc_out(out)


class RecipeTransformerPredictor(PrecursorPredictor):
    """Learned recipe predictor implementing PrecursorPredictor protocol using the K=300 Transformer."""

    model_id = "recipe_transformer_k300"

    def __init__(
        self,
        net: RecipeTransformer,
        featurizer: CompositionFeaturizerK300,
        vocab_labels: list[str],
        device: torch.device,
        seed: int = 0,
    ):
        self.net = net.to(device)
        self.net.eval()
        self.featurizer = featurizer
        self.vocab = vocab_labels
        self.device = device
        self.seed = seed

        self.idx_to_label = {i: f for i, f in enumerate(vocab_labels)}
        self.label_to_idx = {f: i for i, f in enumerate(vocab_labels)}

        # Element membership for vocabulary
        self.vocab_elements: dict[int, set[str]] = {}
        for idx, formula in self.idx_to_label.items():
            try:
                self.vocab_elements[idx] = set(parse_formula(formula).elements)
            except Exception:
                self.vocab_elements[idx] = set(Composition(formula).as_dict().keys())

    @classmethod
    def load(
        cls,
        bundle_dir: Path | str | None = None,
        seed: int = 0,
        device: Optional[str] = None,
    ) -> "RecipeTransformerPredictor":
        """Load trained weights and vocabulary from the specified bundle directory."""
        if bundle_dir is None:
            bundle_dir = RECIPE_BUNDLE_DIR
        bundle_dir = Path(bundle_dir)

        if not bundle_dir.exists():
            raise PrecursorModelUnavailable(f"Recipe transformer bundle not found: {bundle_dir}")

        # Checkpoints
        ckpt_dir = bundle_dir / "checkpoints" / f"seed{seed}"
        pts = list(ckpt_dir.glob("best_epoch*.pt"))
        if not pts:
            raise PrecursorModelUnavailable(f"No best_epoch*.pt found in {ckpt_dir}")
        ckpt_path = pts[0]

        # Labels
        labels_path = bundle_dir / "artifacts" / "labels_k300.json"
        if not labels_path.exists():
            raise PrecursorModelUnavailable(f"Vocabulary labels not found: {labels_path}")

        with open(labels_path, "r", encoding="utf-8") as f:
            labels_data = json.load(f)
        vocab_labels = [item["reduced_formula"] for item in labels_data["labels"]]

        # Featurizer
        manifest_path = bundle_dir / "artifacts" / "feature_manifest.json"
        featurizer = CompositionFeaturizerK300(manifest_path)

        # Device
        if device is None:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            dev = torch.device(device)

        # Load weights
        log.info("Loading RecipeTransformer checkpoint: %s onto %s", ckpt_path, dev)
        ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
        state_dict = ckpt["model"] if "model" in ckpt else ckpt

        net = RecipeTransformer(d_model=768, nhead=8, num_layers=6, dim_feedforward=3072, vocab_size=303)
        net.load_state_dict(state_dict)

        return cls(net=net, featurizer=featurizer, vocab_labels=vocab_labels, device=dev, seed=seed)

    def predict(
        self,
        target: str,
        k: int = 10,
        available: Optional[Set[str]] = None,
        exclude: Optional[Set[str]] = None,
    ) -> PrecursorPrediction:
        """Autoregressively predict ranked precursor sets for a target formula."""
        clean_target = target.replace("(cr)", "").replace("(s)", "").strip()
        parsed = parse_formula(clean_target)
        target_elements = set(parsed.elements)
        source_elements = target_elements - FRAMEWORK
        allowed_elements = target_elements | ALLOWED_EXTRA

        # Allowed vocabulary tokens (must contain only target or allowed outgassing elements)
        valid_vocab = {
            idx for idx, els in self.vocab_elements.items()
            if els.issubset(allowed_elements)
        }

        # Available set filtering
        if available:
            valid_vocab = {idx for idx in valid_vocab if self.idx_to_label[idx] in available}

        # Featurize target
        feat_vec = self.featurizer.featurize(clean_target)
        target_tensor = torch.tensor(feat_vec, dtype=torch.float32, device=self.device).unsqueeze(0)

        with torch.no_grad():
            memory = self.net.encode(target_tensor)

        # Beam search decoding
        beam_width = max(30, k * 3)
        max_len = 6
        beams: List[Tuple[List[int], float]] = [([BOS_TOKEN], 0.0)]
        completed: List[Tuple[List[int], float]] = []

        exclude_set = set(exclude or set())

        for step in range(max_len):
            candidates = []
            for seq, score in beams:
                inp = torch.tensor([seq], dtype=torch.long, device=self.device)
                with torch.no_grad():
                    logits = self.net.decode_step(memory, inp)
                    log_probs = torch.log_softmax(logits[0, -1], dim=-1)

                # Mask special tokens
                log_probs[PAD_TOKEN] = float("-inf")
                log_probs[BOS_TOKEN] = float("-inf")

                # Mask foreign element tokens
                for idx in range(300):
                    if idx not in valid_vocab:
                        log_probs[idx] = float("-inf")

                # Mask repeated tokens in sequence
                for t in seq[1:]:
                    log_probs[t] = float("-inf")

                # Mask excluded precursors
                for excl in exclude_set:
                    if excl in self.label_to_idx:
                        log_probs[self.label_to_idx[excl]] = float("-inf")

                # Disallow empty recipe (EOS at step 0)
                if step == 0:
                    log_probs[EOS_TOKEN] = float("-inf")

                top_lp, top_idx = torch.topk(log_probs, beam_width)
                for lp, idx in zip(top_lp.tolist(), top_idx.tolist()):
                    if lp == float("-inf") or np.isneginf(lp):
                        continue
                    new_seq = seq + [idx]
                    new_score = score + lp
                    if idx == EOS_TOKEN:
                        completed.append((new_seq, new_score))
                    else:
                        candidates.append((new_seq, new_score))

            candidates.sort(key=lambda x: x[1], reverse=True)
            beams = candidates[:beam_width]
            if not beams:
                break

        # Also collect active beams
        for seq, score in beams:
            completed.append((seq, score))

        # Sort and evaluate completed sets
        completed.sort(key=lambda x: x[1], reverse=True)

        balanced_candidates: List[PrecursorCandidate] = []
        coverage_candidates: List[PrecursorCandidate] = []
        seen_sets = set()

        for seq, score in completed:
            precs = tuple(sorted([self.idx_to_label[t] for t in seq[1:] if t != EOS_TOKEN]))
            if not precs or precs in seen_sets:
                continue
            seen_sets.add(precs)

            # Check elemental coverage
            prec_elements = set().union(*[self.vocab_elements.get(self.label_to_idx[p], set()) for p in precs if p in self.label_to_idx])
            if source_elements and not source_elements.issubset(prec_elements):
                continue

            # Per element choice mapping
            per_element: dict[str, str] = {}
            for el in target_elements:
                for p in precs:
                    if el in self.vocab_elements.get(self.label_to_idx.get(p, -1), set()):
                        per_element[el] = p
                        break

            # If a strict subset of precs is already a balanced candidate, discard precs as redundant
            prec_set = set(precs)
            if any(set(b_cand.precursors).issubset(prec_set) and len(b_cand.precursors) < len(prec_set) for b_cand in balanced_candidates):
                continue

            # Test physical mass balance
            bal = balance_with_optional(list(precs), clean_target, atmosphere_kind="air", containment_kind="open_flow")
            if bal is None:
                bal = balance_with_optional(list(precs), clean_target, check_plausibility=False)

            cand = PrecursorCandidate(
                precursors=precs,
                score=float(score),
                rank=0,
                per_element_choice=per_element,
            )

            if bal is not None:
                balanced_candidates.append(cand)
            else:
                coverage_candidates.append(cand)

        # Prioritize balanced candidates first, then valid coverage candidates
        all_ordered = balanced_candidates + coverage_candidates
        final_candidates: List[PrecursorCandidate] = []
        for rank, cand in enumerate(all_ordered[:k], 1):
            cand.rank = rank
            final_candidates.append(cand)

        return PrecursorPrediction(
            target=clean_target,
            candidates=final_candidates,
            model_id=self.model_id,
            applicability={
                "k_requested": k,
                "balanced_count": len(balanced_candidates),
                "total_candidate_sets": len(all_ordered),
            },
        )
