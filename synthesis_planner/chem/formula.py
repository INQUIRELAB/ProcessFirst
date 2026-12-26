"""Chemical formula parsing, family classification and reaction balancing.

Parsing delegates to pymatgen's ``Composition``. Formulas containing free variables
(e.g. ``Li1+xMn2-xO4``) are *not* silently substituted; they are reported as variable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from pymatgen.core import Composition, Element

_BAD_CHARS = re.compile(r"[^A-Za-z0-9().\[\]·*]")
# Fermium is the heaviest element ever produced in weighable quantities; heavier "elements" in
# text-mined formulas are acronyms (NDs, Mt, SDs ...).
MAX_BULK_Z = 100


class FormulaError(ValueError):
    pass


@dataclass(frozen=True)
class ParsedFormula:
    raw: str
    composition: Composition
    reduced: str
    elements: tuple[str, ...]
    normalizations: tuple[str, ...] = ()

    @property
    def element_set(self) -> frozenset[str]:
        return frozenset(self.elements)


def has_variable(formula: str) -> bool:
    """True if the formula contains a free stoichiometric variable (x, y, z, δ ...)."""
    stripped = re.sub(r"[A-Z][a-z]?", "", formula)  # drop element symbols
    return bool(re.search(r"[a-zδ]", stripped))


# Trailing oxygen non-stoichiometry, e.g. "YBa2Cu3O7-δ", "La0.6Sr0.4CoO3-d": δ is small and unspecified,
# so the nominal oxygen content is used and the normalisation is recorded on the result.
_OXYGEN_DELTA = re.compile(r"(O\d*(?:\.\d+)?)\s*[-+±]\s*(?:δ|Δ|d|σ|λ|ε|x|y|z)$")
_FRACTION = re.compile(r"(?<![\d.])(\d+)/(\d+)")


def _normalise(f: str) -> tuple[str, tuple[str, ...]]:
    notes = []
    g = _OXYGEN_DELTA.sub(r"\1", f)
    if g != f:
        notes.append("oxygen_nonstoichiometry_nominal")
        f = g
    if any(int(m.group(2)) == 0 for m in _FRACTION.finditer(f)):
        raise FormulaError(f"zero denominator in {f!r}")
    g = _FRACTION.sub(lambda m: f"{int(m.group(1)) / int(m.group(2)):.10g}", f)
    if g != f:
        notes.append("fractional_subscripts_converted")
        f = g
    return f, tuple(notes)


def parse_formula(formula: str) -> ParsedFormula:
    """Parse a fixed-stoichiometry formula. Raises ``FormulaError`` with an explicit reason."""
    if formula is None or not str(formula).strip():
        raise FormulaError("empty formula")
    f = str(formula).strip().replace("·", "*").replace("•", "*").replace("−", "-")
    f, notes = _normalise(f)
    if has_variable(f):
        raise FormulaError(f"variable stoichiometry in {formula!r}")
    if _BAD_CHARS.search(f):
        raise FormulaError(f"unsupported characters in {formula!r}")
    try:
        if "*" in f:  # hydrates / adducts, e.g. Fe(NO3)3*9H2O
            comp = Composition()
            for part in f.split("*"):
                m = re.match(r"^(\d*\.?\d*)(.*)$", part)
                mult = float(m.group(1)) if m.group(1) else 1.0
                comp += Composition(m.group(2)) * mult
        else:
            comp = Composition(f)
    except Exception as exc:  # pymatgen raises several exception types
        raise FormulaError(f"pymatgen could not parse {formula!r}: {exc}") from exc
    if comp.num_atoms <= 0:
        raise FormulaError(f"non-positive atom count in {formula!r}")
    for el in comp.elements:
        if not isinstance(el, Element):
            raise FormulaError(f"non-element species {el} in {formula!r}")
        if el.Z > MAX_BULK_Z:
            raise FormulaError(f"element {el} (Z={el.Z}) cannot exist as a bulk reagent; {formula!r} "
                               "is likely an acronym (e.g. 'NDs' for nanodiamonds)")
    els = tuple(sorted(str(e) for e in comp.elements))
    return ParsedFormula(raw=formula, composition=comp, reduced=comp.reduced_formula, elements=els, normalizations=notes)


def try_parse(formula: str) -> tuple[ParsedFormula | None, str | None]:
    try:
        return parse_formula(formula), None
    except FormulaError as exc:
        return None, str(exc)


# Family definitions are explicit classification rules on the target's element set.
FAMILY_RULES = (
    "sulfide: contains S, no O; oxysulfide_or_sulfate: contains S and O; "
    "oxide: contains O, no S (includes carbonates/phosphates/borates/silicates etc.); "
    "selenide/telluride: contains Se/Te and no O/S; halide: contains F/Cl/Br/I and no O/S; "
    "nitride: contains N and no O/S/halogen; other: anything else (intermetallics, carbides, ...)."
)


def chemical_family(elements: frozenset[str] | set[str]) -> str:
    e = set(elements)
    has_o, has_s = "O" in e, "S" in e
    if has_s and not has_o:
        return "sulfide"
    if has_s and has_o:
        return "oxysulfide_or_sulfate"
    if has_o:
        return "oxide"
    if e & {"Se", "Te"}:
        return "selenide_telluride"
    if e & {"F", "Cl", "Br", "I"}:
        return "halide"
    if "N" in e:
        return "nitride"
    return "other"


def chemical_system(elements) -> str:
    return "-".join(sorted(elements))


# ----------------------------------------------------------------------------- balancing

class BalanceError(ValueError):
    pass


@dataclass
class BalancedReaction:
    reactants: dict[str, float]
    products: dict[str, float]
    max_element_residual: float

    def __str__(self) -> str:
        fmt = lambda side: " + ".join(f"{_fmt(c)} {f}" for f, c in side.items())
        return f"{fmt(self.reactants)} -> {fmt(self.products)}"


def _fmt(c: float) -> str:
    fr = Fraction(c).limit_denominator(1000)
    return str(fr.numerator) if fr.denominator == 1 else f"{float(c):.4g}"


def element_matrix(formulas: list[str]) -> tuple[np.ndarray, list[str]]:
    comps = [parse_formula(f).composition for f in formulas]
    els = sorted({str(e) for c in comps for e in c.elements})
    A = np.array([[c[e] for c in comps] for e in els], dtype=float)
    return A, els


def balance_reaction(reactants: list[str], products: list[str], target: str | None = None,
                     tol: float = 1e-8) -> BalancedReaction:
    """Balance by finding a strictly positive vector in the nullspace of the element matrix.

    The target product (default: first product) is normalised to coefficient 1. Raises if the
    nullspace is empty (cannot balance) or if no positive solution exists in a 1-D nullspace.
    For higher-dimensional nullspaces a non-negative least-norm solution is found by LP.
    """
    species = list(reactants) + list(products)
    A, els = element_matrix(species)
    sign = np.array([-1.0] * len(reactants) + [1.0] * len(products))
    M = A * sign  # products positive, reactants negative: M @ nu = 0 with nu > 0
    target = target or products[0]
    t_idx = species.index(target)
    from scipy.optimize import linprog

    n = len(species)
    # minimise sum(nu) s.t. M nu = 0, nu_target = 1, nu_i >= small positive
    lb = 1e-6
    A_eq = np.vstack([M, np.eye(n)[t_idx]])
    b_eq = np.concatenate([np.zeros(M.shape[0]), [1.0]])
    res = linprog(c=np.ones(n), A_eq=A_eq, b_eq=b_eq, bounds=[(lb, None)] * n, method="highs")
    if not res.success:
        raise BalanceError(f"No positive balance for {reactants} -> {products}: {res.message}")
    nu = res.x
    resid = float(np.max(np.abs(M @ nu))) if M.size else 0.0
    if resid > tol * max(1.0, nu.max()):
        raise BalanceError(f"Element residual {resid:.3e} exceeds tolerance")
    return BalancedReaction(
        reactants={f: float(nu[i]) for i, f in enumerate(reactants)},
        products={f: float(nu[len(reactants) + i]) for i, f in enumerate(products)},
        max_element_residual=resid,
    )


COMMON_GASES = ("O2", "CO2", "H2O", "N2", "NH3", "NO2", "SO2", "SO3", "H2S", "H2", "CO", "HCl", "Cl2", "HF")


def check_reaction_pathway_plausibility(
    reactants: dict[str, float],
    products: dict[str, float],
    target: str,
    atmosphere_kind: str = "air",
    containment_kind: str = "open",
) -> tuple[bool, str]:
    """Lightweight deterministic chemical plausibility check.

    Enforces established decomposition, redox, and environmental boundary constraints:
    1. A carbonate cannot serve as a carbon precursor for an oxygen-free carbide without an active reducing agent.
    2. An oxygen-free target cannot be formed from oxygenated precursors via spontaneous O2 evolution without a reductant.
    3. In closed/inert systems, unsupplied gas reactants cannot be consumed.
    4. In open oxidizing atmospheres, CO cannot be emitted as a stable calcination byproduct (oxidizes to CO2).
    """
    try:
        target_comp = parse_formula(target).composition
        target_elements = set(target_comp.get_el_amt_dict().keys())
    except Exception as exc:
        return False, f"unparseable target {target}: {exc}"

    is_target_oxide = ("O" in target_elements)
    is_target_carbide = ("C" in target_elements and not is_target_oxide)
    has_reducing_agent = any(r in ("H2", "CH4", "CO") for r in reactants) or (atmosphere_kind == "reducing_H2")

    # 1. Carbonate to carbide without reductant
    if is_target_carbide:
        carbonate_precs = [r for r in reactants if "CO3" in r or "Carbonate" in r]
        if carbonate_precs and not has_reducing_agent:
            return False, (
                f"unsupported reaction pathway: carbonate ({carbonate_precs[0]}) cannot serve as a carbon "
                f"precursor for an oxygen-free carbide ({target}) without an active reducing agent"
            )

    # 2. Unassisted reduction of oxygenated precursors to oxygen-free target
    if not is_target_oxide:
        has_oxygenated_precursor = any("O" in parse_formula(r).elements for r in reactants if r not in ("O2", "H2O"))
        if has_oxygenated_precursor and ("O2" in products) and not has_reducing_agent:
            return False, (
                f"unphysical unassisted reduction: oxygen-free target ({target}) cannot be formed from "
                f"oxygen-containing precursors by spontaneous O2 evolution without a reductant"
            )

    # 3. Disallowed gas reactants in closed/inert systems
    if atmosphere_kind in ("inert", "vacuum", "sealed_ampoule") or containment_kind == "sealed_ampoule":
        gas_reactants = [r for r in reactants if r in ("O2", "CO", "SO2", "H2S", "Cl2", "NO2") and r != target]
        if gas_reactants:
            return False, f"reaction consumes unsupplied gas reactants {gas_reactants} in {atmosphere_kind} atmosphere"

    # 4. CO emission in open oxidizing atmosphere
    if atmosphere_kind in ("air", "oxygen"):
        if "CO" in products:
            return False, "chemical contradiction: CO cannot be emitted as a stable calcination product in an open oxidizing atmosphere (oxidizes to CO2)"

    # 5. Forbid chemically implausible organic gases (alkanes / alkylamines) unless matching MO reactant exists
    _ORGANIC_GASES = {"CH4", "C2H6", "C3H6", "C3H8", "HNMe2", "NMe2H"}
    prod_org = set(products.keys()) & _ORGANIC_GASES
    if prod_org:
        has_mo_reactant = any(
            any(tok in r for tok in ("Me", "Et", "Pr", "Bu", "Cp", "acac", "thd", "tmhd", "OiPr", "OtBu", "OEt", "OMe", "NMe2", "NEt2", "NiPr2"))
            for r in reactants
        )
        if not has_mo_reactant:
            return False, f"chemically implausible organic gas evolution {sorted(prod_org)} from inorganic reactants"

    # 6. NH3 emission requires an N+H source (ammonium/amide/urea) or reducing H2 atmosphere
    if "NH3" in products:
        has_nh_source = any(("N" in parse_formula(r).elements and "H" in parse_formula(r).elements) for r in reactants if r not in ("H2O",))
        if not has_nh_source and not has_reducing_agent:
            return False, "NH3 byproduct requires an ammonium/amide/N-H source or reducing atmosphere"

    return True, ""


def _has_ammonium_or_nh_source(reactants: list[str]) -> bool:
    for r in reactants:
        try:
            els = set(parse_formula(r).elements)
            if "N" in els and "H" in els and "NO3" not in r and "(NO6)" not in r:
                return True
        except Exception:
            if "NH4" in r or "NH3" in r:
                return True
    return False


def _has_internal_carbon_reductant(reactants: list[str]) -> bool:
    """Detect internal carbonaceous reductants (oxalates/acetates/carbon) capable of CO evolution."""
    for r in reactants:
        if r in ("C", "CO", "CH4"):
            return True
        if any(tok in r for tok in ("C2O4", "H4(CO3)2", "C2O3", "CH3COO", "HCOO", "C2H5", "CH3")):
            return True
    return False


def _has_nitrate_source(reactants: list[str]) -> bool:
    return any("NO3" in r or "(NO6)" in r or "NO2" in r for r in reactants)


def _has_sulfate_or_halide_source(reactants: list[str]) -> list[str]:
    extras: list[str] = []
    for r in reactants:
        try:
            els = set(parse_formula(r).elements)
        except Exception:
            els = set()
        if "S" in els:
            extras.extend(["SO2", "H2S"])
        if "Cl" in els:
            extras.extend(["HCl", "Cl2"])
        if "F" in els:
            extras.append("HF")
    return extras


def balance_with_optional(
    required_reactants: list[str],
    target: str,
    optional_species: tuple[str, ...] = COMMON_GASES,
    atmosphere_kind: str | None = None,
    containment_kind: str | None = None,
    tol: float = 1e-8,
    check_plausibility: bool = True,
    optional_reactants: tuple[str, ...] | None = None,
) -> BalancedReaction | None:
    """Balance ``Σ ν_i R_i (+ optional gases on either side) -> 1 target``.

    Every required reactant must take part (ν ≥ 1e-6, normalised so ν_target = 1); optional gases
    are selected respecting environmental gas availability and reaction pathway plausibility.
    Minimises total coefficient mass while strictly conserving all elements.
    """
    from scipy.optimize import linprog

    try:
        target_parsed = parse_formula(target)
        fam = chemical_family(target_parsed.element_set)
    except Exception:
        fam = "other"

    if atmosphere_kind is None:
        allowed_opt_reactants = list(optional_species)
        allowed_opt_products = list(optional_species)
        effective_atm = "air" if fam in ("oxide", "oxysulfide_or_sulfate") else "inert"
    else:
        effective_atm = atmosphere_kind
        is_oxide = ("O" in parse_formula(target).elements)
        has_reducing_agent = any(r in ("C", "H2", "CH4", "CO") for r in required_reactants) or _has_internal_carbon_reductant(required_reactants)
        has_nh = _has_ammonium_or_nh_source(required_reactants)
        has_nit = _has_nitrate_source(required_reactants)
        extra_anion_gases = _has_sulfate_or_halide_source(required_reactants)

        if optional_reactants is not None:
            allowed_opt_reactants = list(optional_reactants)
            allowed_opt_products = list(optional_species)
        elif optional_species is not COMMON_GASES:
            allowed_opt_reactants = list(optional_species)
            allowed_opt_products = list(optional_species)
        else:
            if effective_atm in ("air", "oxygen") or (is_oxide and effective_atm not in ("reducing_H2", "inert", "vacuum", "sealed_ampoule")):
                allowed_opt_reactants = ["O2"]
                allowed_opt_products = ["CO2", "H2O", "NO2", "N2", "SO2", "SO3", "HF", "HCl", "O2"]
                if has_nh:
                    allowed_opt_products.append("NH3")
            elif effective_atm == "reducing_H2":
                allowed_opt_reactants = ["H2"]
                allowed_opt_products = ["H2O", "CO2", "CO", "N2", "NH3", "H2S"]
            elif effective_atm in ("inert", "vacuum", "sealed_ampoule"):
                allowed_opt_reactants = []
                if is_oxide:
                    allowed_opt_products = ["CO2", "H2O", "N2", "O2"]
                    if has_nh:
                        allowed_opt_products.append("NH3")
                    if has_nit:
                        allowed_opt_products.append("NO2")
                    if has_reducing_agent:
                        allowed_opt_products.append("CO")
                    allowed_opt_products.extend(extra_anion_gases)
                else:
                    allowed_opt_products = ["CO2", "H2O", "N2"]
                    if has_nh:
                        allowed_opt_products.append("NH3")
                    if has_reducing_agent:
                        allowed_opt_products.append("CO")
                    allowed_opt_products.extend(extra_anion_gases)
            else:
                allowed_opt_reactants = []
                allowed_opt_products = ["CO2", "H2O", "N2"]
                if has_nh:
                    allowed_opt_products.append("NH3")
                if has_reducing_agent:
                    allowed_opt_products.append("CO")

    opt_r = [g for g in allowed_opt_reactants if g != target and g not in required_reactants]
    opt_p = [g for g in allowed_opt_products if g != target and g not in required_reactants]
    opt_r = list(dict.fromkeys(opt_r))
    opt_p = list(dict.fromkeys(opt_p))

    species = list(required_reactants) + [target] + opt_r + opt_p
    try:
        A, _ = element_matrix(species)
    except FormulaError:
        return None

    nr = len(required_reactants)
    no_r = len(opt_r)
    no_p = len(opt_p)

    cols = []
    cols.append(-A[:, :nr])
    cols.append(A[:, nr:nr + 1])
    if no_r > 0:
        cols.append(-A[:, nr + 1:nr + 1 + no_r])
    if no_p > 0:
        cols.append(A[:, nr + 1 + no_r:])
    M = np.hstack(cols)
    n = M.shape[1]

    A_eq = np.vstack([M, np.eye(n)[nr]])
    b_eq = np.concatenate([np.zeros(A.shape[0]), [1.0]])
    bounds = [(1e-6, None)] * nr + [(1.0, 1.0)] + [(0, None)] * (no_r + no_p)

    c = np.ones(n)
    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        return None
    x = res.x
    resid = float(np.max(np.abs(M @ x)))
    if resid > tol * max(1.0, x.max()):
        return None

    reac = {f: float(x[i]) for i, f in enumerate(required_reactants)}
    prod = {target: 1.0}

    curr = nr + 1
    for j, g in enumerate(opt_r):
        amt = float(x[curr + j])
        if amt > 1e-9:
            reac[g] = amt
    curr += no_r
    for k, g in enumerate(opt_p):
        amt = float(x[curr + k])
        if amt > 1e-9:
            prod[g] = amt

    # Net gas cleanup for species present on both sides
    common = set(reac.keys()) & set(prod.keys()) - set(required_reactants) - {target}
    for g in common:
        net = prod[g] - reac[g]
        if net > 1e-9:
            del reac[g]
            prod[g] = net
        elif net < -1e-9:
            del prod[g]
            reac[g] = -net
        else:
            del reac[g]
            del prod[g]

    # Ensure all required reactants actually participate with a non-negligible coefficient
    if any(reac.get(r, 0.0) < 1e-4 for r in required_reactants):
        return None

    # Verify pathway plausibility
    if check_plausibility:
        plaus_ok, _ = check_reaction_pathway_plausibility(
            reac, prod, target, atmosphere_kind=effective_atm, containment_kind=containment_kind or "open"
        )
        if not plaus_ok:
            return None

    return BalancedReaction(reac, prod, resid)


def element_conservation_residual(reactants: dict[str, float], products: dict[str, float]) -> dict[str, float]:
    """Per-element (moles in products - moles in reactants). Zero for a conserving reaction."""
    tot: dict[str, float] = {}
    for side, s in ((reactants, -1.0), (products, 1.0)):
        for f, nu in side.items():
            for el, amt in parse_formula(f).composition.get_el_amt_dict().items():
                tot[el] = tot.get(el, 0.0) + s * nu * amt
    return tot


def elements_supplied(target_elements, precursor_elements, atmosphere_elements=("O", "N", "H", "C")) -> dict:
    """Which target elements are not supplied by any listed precursor (optionally by atmosphere)."""
    t, p = set(target_elements), set(precursor_elements)
    missing = t - p
    return {"missing": sorted(missing - set(atmosphere_elements)),
            "possibly_from_atmosphere": sorted(missing & set(atmosphere_elements))}
