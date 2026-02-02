from __future__ import annotations

from dataclasses import dataclass
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set, Tuple, TYPE_CHECKING

# Ensure project root is on sys.path when running as a script.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from IR import DFL  # type: ignore
from Py2DFLTranslator.py2dfl_translator import BasicBlock, DFLCFG  # type: ignore

if TYPE_CHECKING:
    from RewritingRules.rewriting_rules import Rule  # type: ignore
else:
    Rule = Any

BlockId = int


@dataclass(frozen=True, order=True)
class NodeRef:
    """Reference to a DFL statement inside a DFLCFG basic block."""

    block_id: BlockId
    stmt_idx: int
    node_id: int


Subgraph = Set[NodeRef]
Region = Set[BlockId]


@dataclass(frozen=True)
class Match:
    """Structural match between a subgraph and a rule."""

    subgraph: Subgraph
    rule: Rule
    bindings: Dict[str, NodeRef]


def find_matches(cfg: DFLCFG, rules: Iterable[Rule]) -> List[Match]:
    """Find structural matches of rule LHS atoms within the DFLCFG."""
    all_matches: List[Match] = []
    block_ids = sorted(cfg.blocks.keys())

    for bid in block_ids:
        block = cfg.blocks.get(bid)
        if not block:
            continue
        dfl_nodes = _iter_dfl_nodes(block, bid)
        for node_ref, node in dfl_nodes:
            for rule in rules:
                if not rule.lhs_atoms:
                    continue
                for root_idx in rule.root_indices or (0,):
                    if root_idx >= len(rule.lhs_atoms):
                        continue
                    root_atom = rule.lhs_atoms[root_idx]
                    if not root_atom.matches(node):
                        continue
                    bindings: Dict[int, NodeRef] = {root_idx: node_ref}
                    visited: Set[int] = set([root_idx])
                    success = _dfs_match(
                        cfg, rule, bindings, visited, current_idx=root_idx
                    )
                    for binding_map in success:
                        # Convert to external binding keys
                        binding_dict = {
                            f"{rule.name}_a{idx}": ref for idx, ref in binding_map.items()
                        }
                        # Keep legacy root key for convenience
                        binding_dict[f"{rule.name}_root"] = binding_map[root_idx]
                        subgraph = set(binding_map.values())
                        match = Match(
                            subgraph=subgraph,
                            rule=rule,
                            bindings=binding_dict,
                        )
                        all_matches.append(match)

    return _deduplicate_matches(all_matches)


def _dfs_match(
    cfg: DFLCFG,
    rule: Rule,
    bindings: Dict[int, NodeRef],
    visited: Set[int],
    current_idx: int,
) -> List[Dict[int, NodeRef]]:
    """Depth-first expansion along rule edges."""
    results: List[Dict[int, NodeRef]] = []
    expanded = False

    for (u, v) in rule.edges or ():
        if u != current_idx:
            continue
        if v in bindings:
            # Already bound; skip consistency check for now.
            continue
        successors = iter_successor_nodes(cfg, bindings[u])
        target_atom = rule.lhs_atoms[v]
        for succ_ref, succ_node in successors:
            if not target_atom.matches(succ_node):
                continue
            new_bindings = dict(bindings)
            new_bindings[v] = succ_ref
            new_visited = set(visited)
            new_visited.add(v)
            deeper = _dfs_match(cfg, rule, new_bindings, new_visited, current_idx=v)
            results.extend(deeper)
            expanded = True

    # If no outgoing edges to expand from current node, check completion.
    if not expanded:
        if len(bindings) == len(rule.lhs_atoms):
            results.append(bindings)
    return results


def iter_successor_nodes(cfg: DFLCFG, node_ref: NodeRef) -> Iterable[Tuple[NodeRef, DFL.DFLNode]]:
    """Yield successor DFL nodes: same block forward, then successor blocks' first DFL node."""
    block = cfg.blocks.get(node_ref.block_id)
    if block:
        for idx in range(node_ref.stmt_idx + 1, len(getattr(block, "stmts", []))):
            stmt = block.stmts[idx]
            if isinstance(stmt, DFL.DFLNode):
                yield NodeRef(block_id=node_ref.block_id, stmt_idx=idx, node_id=id(stmt)), stmt


def _iter_dfl_nodes(block: BasicBlock, block_id: int) -> Iterable[Tuple[NodeRef, DFL.DFLNode]]:
    """Yield NodeRefs for DFL nodes inside a block."""
    stmts = getattr(block, "stmts", [])
    for idx, stmt in enumerate(stmts):
        if isinstance(stmt, DFL.DFLNode):
            yield NodeRef(block_id=block_id, stmt_idx=idx, node_id=id(stmt)), stmt


def _deduplicate_matches(matches: List[Match]) -> List[Match]:
    """Deduplicate matches by (rule.name, bindings tuple)."""
    seen = set()
    deduped: List[Match] = []
    for m in matches:
        key = (m.rule.name, tuple(sorted(m.bindings.items())))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(m)
    return deduped
