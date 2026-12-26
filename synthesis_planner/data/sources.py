"""Registry of authoritative data and model-artifact sources.

Every entry records where an artifact officially lives and the access/licence terms as
published by the provider. Download logic lives in ``acquire.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FileSpec:
    name: str
    url: str
    supplied_md5: str | None = None
    expected_size: int | None = None


@dataclass(frozen=True)
class Source:
    key: str
    title: str
    doi: str | None
    landing_url: str
    license: str
    kind: str  # "figshare" | "zenodo" | "static"
    article_id: str | None = None
    files: tuple[FileSpec, ...] = field(default_factory=tuple)
    expected_records: int | None = None
    notes: str = ""


SOURCES: dict[str, Source] = {
    "A_kononova2019": Source(
        key="A_kononova2019",
        title="Text-mined dataset of inorganic materials synthesis recipes (solid-state)",
        doi="10.6084/m9.figshare.9722159.v3",
        landing_url="https://doi.org/10.6084/m9.figshare.9722159.v3",
        license="CC BY 4.0",
        kind="figshare",
        article_id="9722159",
        expected_records=19488,
        notes="Kononova et al., Sci. Data 6, 203 (2019). Version 3.",
    ),
    "B_lee2025_impurity": Source(
        key="B_lee2025_impurity",
        title="Text-mined dataset of solid-state syntheses with impurity phases using LLM",
        doi="10.6084/m9.figshare.30423274",
        landing_url="https://doi.org/10.6084/m9.figshare.30423274",
        license="CC BY 4.0",
        kind="figshare",
        article_id="30423274",
        expected_records=80806,
        notes="Lee et al., Sci. Data (2025). Extracted with gpt-4o-2024-05-13; labels are LLM-extracted, not curated.",
    ),
    "C_ulsa_actions": Source(
        key="C_ulsa_actions",
        title="synthesis-action-retriever v2.0.0 (ULSA annotated synthesis actions)",
        doi="10.5281/zenodo.6383380",
        landing_url="https://doi.org/10.5281/zenodo.6383380",
        license="other-open (as declared on Zenodo)",
        kind="zenodo",
        article_id="6383380",
        notes="Wang et al., Digital Discovery (2022), doi:10.1039/D1DD00034A.",
    ),
    "F_matbert_cased": Source(
        key="F_matbert_cased",
        title="MatBERT base cased (2M papers)",
        doi=None,
        landing_url="https://github.com/lbnlp/MatBERT",
        license="See repository LICENSE (lbnlp/MatBERT)",
        kind="static",
        files=tuple(
            FileSpec(fn, f"https://cedergroup-share.s3-us-west-2.amazonaws.com/public/MatBERT/model_2Mpapers_cased_30522_wd/{fn}")
            for fn in ("config.json", "vocab.txt", "pytorch_model.bin")
        ),
    ),
    "F_synthesis_classifier": Source(
        key="F_synthesis_classifier",
        title="MatBERT synthesis paragraph classifier (fine-tuned 2020-11-08)",
        doi=None,
        landing_url="https://github.com/CederGroupHub/MatBERT-synthesis-classifier",
        license="See repository LICENSE (CederGroupHub/MatBERT-synthesis-classifier)",
        kind="static",
        files=tuple(
            FileSpec(fn, "https://cedergroup-share.s3-us-west-2.amazonaws.com/public/SynthesisClassifier/"
                         f"fine-tuned-paragraph-classifier-20201108/{fn}")
            for fn in ("config.json", "pytorch_model.bin", "special_tokens_map.json",
                       "tokenizer_config.json", "validation-result.txt", "vocab.txt")
        ),
        notes="training_args.bin is intentionally not downloaded (pickled object, not needed for inference).",
    ),
}

JANAF = {
    "key": "E_nist_janaf",
    "title": "NIST-JANAF Thermochemical Tables (NIST Standard Reference Database 13)",
    "doi": "10.18434/T42S31",
    "landing_url": "https://janaf.nist.gov/",
    "license": ("NIST Standard Reference Data; distributed by NIST. Data content last updated 1998. "
                "Use with citation: Chase, M.W., Jr., NIST-JANAF Thermochemical Tables, 4th ed., "
                "J. Phys. Chem. Ref. Data, Monograph 9 (1998)."),
    "base_url": "https://janaf.nist.gov/tables/",
}
