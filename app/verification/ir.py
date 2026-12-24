"""Stage B1: Typed Verification IR, verifier-owned VerifiedFact contracts, and DAG validation.

Trust boundary:
- Model-input schemas (`PremiseNode`, `ProposedAssumption`, `VerificationClaim`,
  `VerificationIR`) MUST NEVER carry authoritative verification status or provenance.
- `VerifiedFact` objects are verifier-owned outputs scoped to a single `run_id`
  with explicit `derived_from` dependency provenance. Never deserialize raw LLM
  output directly into `VerifiedFact` or `ClaimOutcome`.
- Note: Pydantic `frozen=True` reduces accidental mutation inside Python but is
  NOT a standalone security boundary.

No runtime orchestration, API, SSE, prompt, or Stage A guardrail changes belong in B1.
"""

from collections import defaultdict
from enum import Enum
import heapq
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Resource and graph complexity bounds
MAX_PREMISES = 12
MAX_ASSUMPTIONS = 12
MAX_CLAIMS = 24
MAX_EDGES = 64
MAX_DAG_DEPTH = 8
MAX_BRANCHES = 16


# ---------------------------------------------------------------------------
# Shared math relation primitives
# ---------------------------------------------------------------------------


class RelationOp(str, Enum):
    """Supported structured mathematical relation operators."""

    EQ = "="
    NEQ = "!="
    LT = "<"
    LE = "<="
    GT = ">"
    GE = ">="


class MathRelation(BaseModel):
    """Structured mathematical relation (never packed into ';'-joined strings)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    lhs: str = Field(..., min_length=1, max_length=256)
    op: RelationOp
    rhs: str = Field(..., min_length=1, max_length=256)


# ---------------------------------------------------------------------------
# Extraction-owned target specification (separate from model & verifier)
# ---------------------------------------------------------------------------


class ExtractedTargetSpec(BaseModel):
    """Extraction-owned anchor describing what the question actually requests.

    Strictly separate from model-proposed answers and verifier-computed results.
    Runtime target verification is deferred to Stage B2/B3.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str = Field(..., pattern=r"^src_[a-z0-9_]{1,32}$")
    description: str = Field(..., min_length=1, max_length=300)
    target_expression: str | None = Field(default=None, max_length=256)
    answer_type: Literal[
        "numeric", "expression", "equation", "tuple", "classification", "text"
    ]
    unit: str | None = Field(default=None, max_length=32)


# ---------------------------------------------------------------------------
# Model-input IR contracts (NO provenance or verification status fields!)
# ---------------------------------------------------------------------------


class PremiseNode(BaseModel):
    """Model-structured premise citing an extraction-owned `source_id`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    premise_id: str = Field(..., pattern=r"^p_[a-z0-9_]{1,24}$")
    relation: MathRelation
    source_id: str = Field(..., pattern=r"^src_[a-z0-9_]{1,32}$")


class AssumptionKind(str, Enum):
    """Supported explicit domain/assumption categories."""

    POSITIVE = "positive"
    NONNEGATIVE = "nonnegative"
    NEGATIVE = "negative"
    NONZERO = "nonzero"
    INTEGER = "integer"
    NATURAL = "natural"
    REAL = "real"
    COMPLEX = "complex"
    INEQUALITY = "inequality"


class ProposedAssumption(BaseModel):
    """Model-proposed assumption. Carries NO provenance authority."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    assumption_id: str = Field(..., pattern=r"^a_[a-z0-9_]{1,24}$")
    kind: AssumptionKind
    symbol: str | None = Field(default=None, max_length=16)
    expression: str | None = Field(default=None, max_length=256)
    source_id: str | None = Field(default=None, pattern=r"^src_[a-z0-9_]{1,32}$")


class BaseClaim(BaseModel):
    """Shared structural contract for all typed claims in the dependency DAG."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    claim_id: str = Field(..., pattern=r"^c_[a-z0-9_]{1,24}$")
    depends_on: list[str] = Field(..., min_length=1, max_length=16)
    assumption_ids: list[str] = Field(default_factory=list, max_length=12)


class EvaluateExpressionClaim(BaseClaim):
    """Claim that `target_expression` evaluates to `proposed_value` under deps."""

    kind: Literal["evaluate_expression"] = "evaluate_expression"
    target_expression: str = Field(..., min_length=1, max_length=256)
    proposed_value: str = Field(..., min_length=1, max_length=256)


class SolveEquationClaim(BaseClaim):
    """Claim specifying solutions for `unknowns` under equation dependencies."""

    kind: Literal["solve_equation"] = "solve_equation"
    unknowns: list[str] = Field(..., min_length=1, max_length=6)
    proposed_solution: dict[str, str] = Field(..., min_length=1, max_length=6)
    require_unique: bool = True


class EquivalenceClaim(BaseClaim):
    """Claim that `lhs_expression` is mathematically equivalent to `rhs_expression`."""

    kind: Literal["equivalence"] = "equivalence"
    lhs_expression: str = Field(..., min_length=1, max_length=256)
    rhs_expression: str = Field(..., min_length=1, max_length=256)


class ProgressionClaim(BaseClaim):
    """Claim classifying ordered `sequence_terms` as AP, GP, HP, or none.

    Distinct mathematical conditions (no blanket positivity requirement):
    - AP (`"ap"`): consecutive differences `T_{i+1} - T_i` are equal (no positivity needed).
    - GP (`"gp"`): consecutive ratios `T_{i+1} / T_i` are equal; requires nonzero denominators
      (not necessarily positive terms).
    - HP (`"hp"`): reciprocals `1 / T_i` form an AP; requires all terms nonzero
      (not necessarily positive terms).
    - None (`"none"`): none of AP/GP/HP hold (only falsifiable if AP/GP/HP is proven).
    """

    kind: Literal["progression"] = "progression"
    sequence_terms: list[str] = Field(..., min_length=3, max_length=12)
    proposed_classification: Literal["ap", "gp", "hp", "none"]


VerificationClaim = Annotated[
    EvaluateExpressionClaim
    | SolveEquationClaim
    | EquivalenceClaim
    | ProgressionClaim,
    Field(discriminator="kind"),
]


class VerificationIR(BaseModel):
    """Complete model-proposed Verification IR for one question (untrusted input)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    premises: list[PremiseNode] = Field(default_factory=list, max_length=MAX_PREMISES)
    assumptions: list[ProposedAssumption] = Field(
        default_factory=list, max_length=MAX_ASSUMPTIONS
    )
    claims: list[VerificationClaim] = Field(..., min_length=1, max_length=MAX_CLAIMS)
    final_claim_id: str = Field(..., pattern=r"^c_[a-z0-9_]{1,24}$")


# ---------------------------------------------------------------------------
# Distinct typed solution representations (finite vs parameterized vs incomplete)
# ---------------------------------------------------------------------------


class FiniteCompleteSolution(BaseModel):
    """Exhaustive finite set of verified solution branches."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["finite_complete"] = "finite_complete"
    branches: list[dict[str, str]] = Field(..., min_length=1, max_length=MAX_BRANCHES)

    @model_validator(mode="after")
    def _validate_branches(self) -> "FiniteCompleteSolution":
        ref_keys: frozenset[str] | None = None
        seen_branches: set[tuple[tuple[str, str], ...]] = set()
        for branch in self.branches:
            if not branch:
                raise ValueError("Solution branch cannot be empty.")
            for k, v in branch.items():
                if not k or not k.strip():
                    raise ValueError("Solution variable name cannot be empty.")
                if not v or not v.strip():
                    raise ValueError(f"Solution value for '{k}' cannot be empty.")
            key_set = frozenset(branch.keys())
            if ref_keys is None:
                ref_keys = key_set
            elif key_set != ref_keys:
                raise ValueError("All solution branches must contain consistent variable keys.")
            canonical = tuple(sorted((k.strip(), v.strip()) for k, v in branch.items()))
            if canonical in seen_branches:
                raise ValueError("Duplicate solution branch detected.")
            seen_branches.add(canonical)
        return self


class ParameterizedSolution(BaseModel):
    """Infinite solution family parameterized by explicit free variables."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["parameterized"] = "parameterized"
    free_parameters: list[str] = Field(..., min_length=1, max_length=6)
    bindings: dict[str, str] = Field(..., min_length=1, max_length=6)

    @model_validator(mode="after")
    def _validate_parameters_and_bindings(self) -> "ParameterizedSolution":
        cleaned_params: list[str] = []
        seen_params: set[str] = set()
        for p in self.free_parameters:
            stripped = p.strip()
            if not stripped:
                raise ValueError("free_parameters entries cannot be empty.")
            if stripped in seen_params:
                raise ValueError(f"Duplicate free parameter '{stripped}'.")
            seen_params.add(stripped)
            cleaned_params.append(stripped)
        for k, v in self.bindings.items():
            ks = k.strip()
            vs = v.strip()
            if not ks or not vs:
                raise ValueError("Binding keys and values cannot be empty.")
            if ks in seen_params:
                raise ValueError(
                    f"Free parameter '{ks}' cannot also appear as a binding key."
                )
        return self


class IncompleteSolution(BaseModel):
    """Solver could not certify completeness (branch cap, timeout, unsupported form)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["incomplete"] = "incomplete"
    reason: str = Field(..., min_length=1, max_length=300)
    partial_branches: list[dict[str, str]] = Field(
        default_factory=list, max_length=MAX_BRANCHES
    )


SolutionSet = Annotated[
    FiniteCompleteSolution | ParameterizedSolution | IncompleteSolution,
    Field(discriminator="kind"),
]


# ---------------------------------------------------------------------------
# Verifier-owned outputs (NEVER deserialize directly from LLM output!)
# ---------------------------------------------------------------------------


class _BaseVerifiedFact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    fact_id: str = Field(..., pattern=r"^f_[a-z0-9_]{1,32}$")
    run_id: str = Field(..., min_length=1, max_length=64)
    derived_from: tuple[str, ...] = Field(default_factory=tuple)


class VerifiedRelationFact(_BaseVerifiedFact):
    kind: Literal["relation"] = "relation"
    relation: MathRelation
    origin: Literal["grounded_premise", "inferred"]

    @model_validator(mode="after")
    def _validate_provenance(self) -> "VerifiedRelationFact":
        if self.origin == "inferred" and not self.derived_from:
            raise ValueError("Inferred VerifiedRelationFact requires non-empty derived_from.")
        if self.origin == "grounded_premise":
            if not self.derived_from or not all(
                ref.startswith(("src_", "p_")) for ref in self.derived_from
            ):
                raise ValueError(
                    "Grounded premise VerifiedRelationFact requires source/premise provenance in derived_from."
                )
        return self


class VerifiedAssignmentFact(_BaseVerifiedFact):
    kind: Literal["assignment"] = "assignment"
    solution: SolutionSet


class VerifiedExpressionValueFact(_BaseVerifiedFact):
    kind: Literal["expression_value"] = "expression_value"
    expression: str = Field(..., min_length=1, max_length=256)
    value: str = Field(..., min_length=1, max_length=256)
    holds_over: Literal["all_solutions", "unique_solution"]


class VerifiedClassificationFact(_BaseVerifiedFact):
    kind: Literal["classification"] = "classification"
    terms: tuple[str, ...] = Field(..., min_length=3)
    classification: Literal["ap", "gp", "hp"]


class VerifiedDomainConditionFact(_BaseVerifiedFact):
    kind: Literal["domain_condition"] = "domain_condition"
    symbol: str | None = Field(default=None, max_length=16)
    expression: str | None = Field(default=None, max_length=256)
    condition: Literal["positive", "nonnegative", "negative", "nonzero", "integer", "real"]
    established_by: Literal["extracted_source", "well_definedness"]

    @model_validator(mode="after")
    def _validate_target_present(self) -> "VerifiedDomainConditionFact":
        has_symbol = bool(self.symbol and self.symbol.strip())
        has_expr = bool(self.expression and self.expression.strip())
        if not has_symbol and not has_expr:
            raise ValueError(
                "VerifiedDomainConditionFact requires at least one of 'symbol' or 'expression'."
            )
        return self


VerifiedFact = Annotated[
    VerifiedRelationFact
    | VerifiedAssignmentFact
    | VerifiedExpressionValueFact
    | VerifiedClassificationFact
    | VerifiedDomainConditionFact,
    Field(discriminator="kind"),
]


class ClaimStatus(str, Enum):
    """Status of an individual claim (never implies question-level INCORRECT)."""

    VERIFIED = "verified"
    REJECTED = "rejected"
    UNVERIFIABLE = "unverifiable"


class TargetStatus(str, Enum):
    """Status of the final requested target check."""

    VERIFIED = "verified"
    INCORRECT = "incorrect"
    UNVERIFIABLE = "unverifiable"


class QuestionVerificationStatus(str, Enum):
    """Overall question-level verification outcome."""

    VERIFIED = "VERIFIED"
    INCORRECT = "INCORRECT"
    UNVERIFIABLE = "UNVERIFIABLE"


class ClaimOutcome(BaseModel):
    """Verifier-computed result for a single DAG claim node."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    claim_id: str = Field(..., pattern=r"^c_[a-z0-9_]{1,24}$")
    run_id: str = Field(..., min_length=1, max_length=64)
    status: ClaimStatus
    emitted_facts: tuple[VerifiedFact, ...] = Field(default_factory=tuple)
    conditions_required: tuple[str, ...] = Field(default_factory=tuple)
    reason: str


# ---------------------------------------------------------------------------
# Deterministic pure-Python DAG validator (no SymPy calls in B1)
# ---------------------------------------------------------------------------


class DAGValidationError(ValueError):
    """Raised when a VerificationIR violates structural DAG constraints."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class ValidatedDAG(BaseModel):
    """Result of deterministic DAG validation with canonical topological order."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    topological_order: tuple[str, ...]
    depths: dict[str, int]
    max_depth: int
    edge_count: int


def validate_verification_dag(
    ir: VerificationIR,
    *,
    max_premises: int = MAX_PREMISES,
    max_assumptions: int = MAX_ASSUMPTIONS,
    max_claims: int = MAX_CLAIMS,
    max_edges: int = MAX_EDGES,
    max_depth: int = MAX_DAG_DEPTH,
) -> ValidatedDAG:
    """Validate ID uniqueness, dependency types, acyclicity, reachability, and bounds.

    Topological ordering is strictly deterministic (lexicographic min-heap tie-breaking).
    """
    if len(ir.premises) > max_premises:
        raise DAGValidationError(
            "graph_limit_exceeded",
            f"Premise count {len(ir.premises)} exceeds limit {max_premises}.",
        )
    if len(ir.assumptions) > max_assumptions:
        raise DAGValidationError(
            "graph_limit_exceeded",
            f"Assumption count {len(ir.assumptions)} exceeds limit {max_assumptions}.",
        )
    if len(ir.claims) > max_claims:
        raise DAGValidationError(
            "graph_limit_exceeded",
            f"Claim count {len(ir.claims)} exceeds limit {max_claims}.",
        )

    premise_ids: set[str] = set()
    assumption_ids: set[str] = set()
    claim_ids: set[str] = set()
    all_ids: set[str] = set()

    for p in ir.premises:
        if p.premise_id in all_ids:
            raise DAGValidationError("duplicate_id", f"Duplicate node ID '{p.premise_id}'.")
        premise_ids.add(p.premise_id)
        all_ids.add(p.premise_id)

    for a in ir.assumptions:
        if a.assumption_id in all_ids:
            raise DAGValidationError("duplicate_id", f"Duplicate node ID '{a.assumption_id}'.")
        assumption_ids.add(a.assumption_id)
        all_ids.add(a.assumption_id)

    for c in ir.claims:
        if c.claim_id in all_ids:
            raise DAGValidationError("duplicate_id", f"Duplicate node ID '{c.claim_id}'.")
        claim_ids.add(c.claim_id)
        all_ids.add(c.claim_id)

    if ir.final_claim_id not in claim_ids:
        raise DAGValidationError(
            "unknown_final_claim",
            f"final_claim_id '{ir.final_claim_id}' does not match any claim.",
        )

    dependents: dict[str, list[str]] = defaultdict(list)
    in_degree: dict[str, int] = {cid: 0 for cid in claim_ids}
    edge_count = 0

    for c in ir.claims:
        for aid in c.assumption_ids:
            if aid not in assumption_ids:
                raise DAGValidationError(
                    "unknown_assumption",
                    f"Claim '{c.claim_id}' references unknown assumption '{aid}'.",
                )

        seen_deps: set[str] = set()
        for dep in c.depends_on:
            if dep == c.claim_id:
                raise DAGValidationError(
                    "self_dependency",
                    f"Claim '{c.claim_id}' cannot depend on itself.",
                )
            if dep in assumption_ids:
                raise DAGValidationError(
                    "invalid_dependency_type",
                    f"Claim '{c.claim_id}' listed assumption '{dep}' in depends_on; "
                    "use assumption_ids instead.",
                )
            if dep not in premise_ids and dep not in claim_ids:
                raise DAGValidationError(
                    "unknown_dependency",
                    f"Claim '{c.claim_id}' depends on unknown node '{dep}'.",
                )
            if dep in seen_deps:
                continue
            seen_deps.add(dep)
            edge_count += 1
            if edge_count > max_edges:
                raise DAGValidationError(
                    "graph_limit_exceeded",
                    f"Dependency edge count exceeds limit {max_edges}.",
                )
            if dep in claim_ids:
                dependents[dep].append(c.claim_id)
                in_degree[c.claim_id] += 1

    # Kahn's topological sort over claim nodes with deterministic min-heap ordering.
    heap: list[str] = [cid for cid, deg in in_degree.items() if deg == 0]
    heapq.heapify(heap)
    topo: list[str] = []

    while heap:
        node = heapq.heappop(heap)
        topo.append(node)
        for nxt in sorted(dependents.get(node, [])):
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                heapq.heappush(heap, nxt)

    if len(topo) != len(claim_ids):
        raise DAGValidationError(
            "cycle_detected",
            "VerificationIR claim dependency graph contains a cycle.",
        )

    # Compute depth and verify every claim transitively depends on at least one premise.
    claim_map = {c.claim_id: c for c in ir.claims}
    depths: dict[str, int] = {pid: 0 for pid in premise_ids}
    has_premise_root: dict[str, bool] = {pid: True for pid in premise_ids}
    observed_max_depth = 0

    for cid in topo:
        claim = claim_map[cid]
        dep_depths = [depths[d] for d in claim.depends_on]
        node_depth = (max(dep_depths) + 1) if dep_depths else 1
        if node_depth > max_depth:
            raise DAGValidationError(
                "graph_limit_exceeded",
                f"Claim '{cid}' depth {node_depth} exceeds limit {max_depth}.",
            )
        depths[cid] = node_depth
        observed_max_depth = max(observed_max_depth, node_depth)

        if not any(has_premise_root.get(d, False) for d in claim.depends_on):
            raise DAGValidationError(
                "orphaned_claim",
                f"Claim '{cid}' does not trace back to any original premise.",
            )
        has_premise_root[cid] = True

    return ValidatedDAG(
        topological_order=tuple(topo),
        depths=depths,
        max_depth=observed_max_depth,
        edge_count=edge_count,
    )
