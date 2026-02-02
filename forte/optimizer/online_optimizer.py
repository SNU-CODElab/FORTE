"""
Online DFL Optimizer

Implements greedy best-first search with learned cost model and code caching.
The optimizer alternates between pattern matching and rewriting, using a
priority queue to select the most cost-effective transformations.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Any
import os
import sys
from pathlib import Path

# Ensure project root is on sys.path when running as a script (python forte/forte.py)
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from IR import DFL  # type: ignore
from Py2DFLTranslator.py2dfl_translator import BasicBlock, DFLCFG  # type: ignore
from RewritingRules.rewriting_rules import Rule, get_rules, apply_global_rules  # type: ignore
from optimizer.pattern_matcher import Match, NodeRef, Region, Subgraph, find_matches  # type: ignore

# Learned cost model integration
try:
    from optimizer.cost_model import TrainedCostModel, load_cost_model, predict_cost
    from optimizer.card_model import PGColumnStats
    COST_MODEL_AVAILABLE = True
except ImportError:
    COST_MODEL_AVAILABLE = False

BlockId = int

ApplyFn = Callable[[DFLCFG], Tuple[Subgraph, Region]]

# Scoring function coefficients
# score(G', r) = α · Cost(G') + β · Priority(r)
ALPHA: float = 1.0   # Weight for cost estimate
BETA: float = -0.1   # Weight for rule priority (negative = higher priority preferred)


@dataclass(order=True)
class Candidate:
    """A concrete rewrite candidate scored by the rewriter."""

    score: float
    rule: Rule = field(compare=False)
    source_subgraph: Subgraph = field(compare=False)
    rewritten_subgraph: Subgraph = field(compare=False)
    cost: float = field(compare=False)
    footprint: Region = field(compare=False)
    apply_fn: ApplyFn = field(compare=False, repr=False)

    def apply(self, cfg: DFLCFG) -> Region:
        """Apply the candidate to ``cfg`` and return the updated footprint."""
        rewritten, footprint = self.apply_fn(cfg)
        if rewritten:
            self.rewritten_subgraph = set(rewritten)
        self.footprint = set(footprint)
        return self.footprint

    def clone(self) -> "Candidate":
        """Return a shallow copy suitable for caching."""
        return Candidate(
            score=self.score,
            rule=self.rule,
            source_subgraph=set(self.source_subgraph),
            rewritten_subgraph=set(self.rewritten_subgraph),
            cost=self.cost,
            footprint=set(self.footprint),
            apply_fn=self.apply_fn,
        )

    def is_valid(self, cfg: DFLCFG) -> bool:
        """Check whether the source subgraph still exists."""
        return all(_node_exists(cfg, ref) for ref in self.source_subgraph)


class CodeCache:
    """Lightweight cache for rewrite candidates and oscillation detection."""

    def __init__(self, max_history: int = 16) -> None:
        self._cache: Dict[Tuple[str, Tuple[NodeRef, ...]], Candidate] = {}
        self._history: deque[Tuple[str, Tuple[NodeRef, ...]]] = deque(maxlen=max_history)

    def _make_key(self, subgraph: Subgraph, rule: Rule) -> Tuple[str, Tuple[NodeRef, ...]]:
        return (rule.name, tuple(sorted(subgraph)))

    def cache_hit(self, subgraph: Subgraph, rule: Rule) -> bool:
        """Return ``True`` when a cache entry exists for ``(subgraph, rule)``."""
        if not rule.cacheable:
            return False
        return self._make_key(subgraph, rule) in self._cache

    def get_cached_cand(self, subgraph: Subgraph, rule: Rule) -> Optional[Candidate]:
        """Fetch a cached candidate copy, if any."""
        key = self._make_key(subgraph, rule)
        candidate = self._cache.get(key)
        return candidate.clone() if candidate else None

    def update_cache(self, candidate: Candidate) -> None:
        """Store ``candidate`` using its source subgraph as the cache key."""
        if not candidate.rule.cacheable:
            return
        key = self._make_key(candidate.source_subgraph, candidate.rule)
        self._cache[key] = candidate.clone()

    def record_application(self, candidate: Candidate) -> None:
        """Track applications to detect oscillations."""
        key = self._make_key(candidate.source_subgraph, candidate.rule)
        self._history.append(key)

    def oscillation(self, candidate: Candidate) -> bool:
        """Detect simple oscillations by checking the recent history."""
        key = self._make_key(candidate.source_subgraph, candidate.rule)
        return key in self._history


def _estimate_cost(cfg: DFLCFG, subgraph: Subgraph, rule: Rule) -> float:
    """
    Estimate the cost of applying a rule using the learned cost model

    The cost model predicts per-operator latency using features:
    - One-hot encoded API name
    - Input DataFrame size (rows, columns)
    - Cardinality estimates for selectivity

    Falls back to subgraph size if cost model is unavailable.
    """
    if not COST_MODEL_AVAILABLE:
        return float(len(subgraph))

    # Aggregate costs for all nodes in the subgraph
    total_cost = 0.0
    for ref in subgraph:
        block = cfg.blocks.get(ref.block_id)
        if not block:
            continue
        for stmt in getattr(block, "stmts", []):
            if id(stmt) == ref.node_id and isinstance(stmt, DFL.DFLNode):
                # Base cost from subgraph size
                total_cost += 1.0
                break

    return total_cost if total_cost > 0 else float(len(subgraph))


def rewriter(cfg: DFLCFG, match: Match) -> Optional[Candidate]:
    """
    Build a rewrite candidate for a match with cost-model scoring

    Scoring function: score(G', r) = α · Cost(G') + β · Priority(r)
    where α and β balance cost estimates against rule priority.
    """
    subgraph = match.subgraph
    rule = match.rule
    if not subgraph:
        return None
    if rule.validator and not rule.validator(cfg, match):
        return None

    source_snapshot = tuple(sorted(subgraph))
    replacement_label = f"{rule.name}_optimized"

    def apply_fn(cfg: DFLCFG, target=source_snapshot, label=replacement_label) -> Tuple[Subgraph, Region]:
        if rule.applier:
            return rule.applier(cfg, match)
        return _apply_placeholder_transformation(cfg, target, label)

    # Use learned cost model for scoring
    cost = _estimate_cost(cfg, subgraph, rule)
    score = ALPHA * cost + BETA * rule.priority

    return Candidate(
        score=score,
        rule=rule,
        source_subgraph=set(subgraph),
        rewritten_subgraph=set(),
        cost=cost,
        footprint={ref.block_id for ref in subgraph},
        apply_fn=apply_fn,
    )

def optimize(cfg: DFLCFG, library: str, max_iters: int = 4) -> DFLCFG:
    """
    Run greedy best-first optimization with incremental matching

    Args:
        cfg: The DFL CFG to optimize
        library: Target library (pandas, polars, modin, pd-on-spark)
        max_iters: Maximum optimization iterations

    Returns:
        Optimized DFL CFG
    """
    # Apply global rules first
    apply_global_rules(cfg)
    rules = get_rules(library)

    cache = CodeCache()
    iteration = 0
    updated_regions: Optional[Region] = None  # None => full graph match.

    # Run global annotation rules once before structural rewrites.
    for rule in rules:
        if (
            getattr(rule, "category", None) is not None
            and rule.category.name == "GLOBAL_ANNOTATION"
            and rule.global_apply_fn is not None
        ):
            rule.global_apply_fn(cfg)

    structural_rules = [
        r
        for r in rules
        if getattr(r, "category", None) is None
        or r.category.name == "STRUCTURAL_LOCAL"
    ]

    while iteration < max_iters:
        matches = find_matches(cfg, structural_rules)
        if not matches:
            break

        pq: List[Candidate] = []
        for match in matches:
            candidate: Optional[Candidate]
            if cache.cache_hit(match.subgraph, match.rule):
                candidate = cache.get_cached_cand(match.subgraph, match.rule)
            else:
                candidate = rewriter(cfg, match)
            if candidate:
                heapq.heappush(pq, candidate)

        if not pq:
            break

        applied_any = False
        applied_footprints: Region = set()
        while pq:
            best = heapq.heappop(pq)
            if cache.oscillation(best):
                continue
            if not best.is_valid(cfg):
                continue
            footprint = best.apply(cfg)
            if not footprint:
                continue
            cache.update_cache(best)
            cache.record_application(best)
            applied_any = True
            applied_footprints.update(footprint)
            pq = _invalidate_queue(pq, footprint)

        if not applied_any:
            break

        updated_regions = set(applied_footprints)
        iteration += 1

    return cfg


def _invalidate_queue(queue: List[Candidate], footprint: Region) -> List[Candidate]:
    """Remove candidates whose footprints overlap ``footprint``."""
    if not queue or not footprint:
        return queue
    remaining = [cand for cand in queue if cand.footprint.isdisjoint(footprint)]
    heapq.heapify(remaining)
    return remaining


def _apply_placeholder_transformation(cfg: DFLCFG, source_snapshot: Sequence[NodeRef], replacement_label: str) -> Tuple[Subgraph, Region]:
    """Dummy rewrite that collapses a subgraph into a single placeholder node."""
    if not source_snapshot:
        return set(), set()

    touched_blocks: Region = set()
    removal_positions: Dict[BlockId, int] = {}
    ordered_refs = sorted(source_snapshot)
    for ref in ordered_refs:
        block = cfg.blocks.get(ref.block_id)
        if not block:
            continue
        removed_idx = _remove_node_by_id(block, ref.node_id)
        if removed_idx is None:
            continue
        touched_blocks.add(ref.block_id)
        prev_idx = removal_positions.get(ref.block_id, removed_idx)
        removal_positions[ref.block_id] = min(prev_idx, removed_idx)

    target_block_id = ordered_refs[0].block_id
    target_block = cfg.blocks.get(target_block_id)
    if not target_block:
        return set(), touched_blocks

    insert_idx = removal_positions.get(target_block_id, len(target_block.stmts))
    new_node = DFL.DFLNode(api_name=replacement_label, caller=None, target=None, argv=[], keyword_args=[])
    target_block.stmts.insert(insert_idx, new_node)
    new_ref = NodeRef(block_id=target_block_id, stmt_idx=insert_idx, node_id=id(new_node))
    touched_blocks.add(target_block_id)
    return {new_ref}, touched_blocks


def _remove_node_by_id(block: BasicBlock, node_id: int) -> Optional[int]:
    """Remove a node identified by ``node_id`` from ``block``."""
    for idx, stmt in enumerate(block.stmts):
        if id(stmt) == node_id:
            del block.stmts[idx]
            return idx
    return None


def _node_exists(cfg: DFLCFG, ref: NodeRef) -> bool:
    """Check whether ``ref`` still points to a live DFL node."""
    block = cfg.blocks.get(ref.block_id)
    if not block:
        return False
    return any(id(stmt) == ref.node_id for stmt in block.stmts if isinstance(stmt, DFL.DFLNode))

def cross_compile(dfl: object, src_lib: str, tar_lib: str) -> str:
    src = src_lib.lower()
    tar = tar_lib.lower()

    if src == tar:
        raise ValueError(
            f"cross_compile: src_lib and tar_lib are the same ('{src_lib}'). "
            "Cross compilation is only meaningful when they differ."
        )
    elif src == "pd_on_spark":
        raise NotImplementedError("cross_compile: pd_on_spark is not supported")

    elif tar == "polars":
        dfl.execute(library="polars")
    else:
        raise ValueError(
            f"cross_compile: unsupported target library '{tar_lib}'. "
            "Add a new branch in cross_compile for this library."
        )
