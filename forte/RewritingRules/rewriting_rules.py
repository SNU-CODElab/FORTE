from __future__ import annotations

import ast
import json
import copy
import re
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple, Set, Dict, TYPE_CHECKING
from collections import defaultdict
import os
import sys
from pathlib import Path

from IR.DFL import DFLDFInstance

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from IR import DFL
from IR.DFL import DFLConstant, TYPE_LIST
from Py2DFLTranslator.py2dfl_translator import DFLCFG 
from optimizer.pattern_matcher import NodeRef, Subgraph, Region
if TYPE_CHECKING:
    from optimizer.pattern_matcher import Match 

_REGEX_META = re.compile(r"[.\^$*+?{}\[\]\\\\|]")

##===----------------------------------------------------------------------===##
## Rule class
##===----------------------------------------------------------------------===##
class RuleCategory(Enum):
    STRUCTURAL_LOCAL = auto()
    GLOBAL_ANNOTATION = auto()


@dataclass(frozen=True)
class Rule:
    """Rewrite rule describing its LHS pattern and priority."""

    name: str
    lhs_atoms: Tuple["PatternAtom", ...]
    category: RuleCategory = RuleCategory.STRUCTURAL_LOCAL
    edges: Tuple[Tuple[int, int], ...] = ()
    root_indices: Tuple[int, ...] = (0,)
    priority: int = 0
    cacheable: bool = True
    validator: Optional[Callable[[DFLCFG, Match], bool]] = None
    applier: Optional[Callable[[DFLCFG, Match], Tuple[Subgraph, Region]]] = None
    global_apply_fn: Optional[Callable[[DFLCFG], None]] = None


@dataclass(frozen=True)
class PatternAtom:
    """DFL-level pattern atom (type + optional api_name/predicate filter)."""
    op_type: type
    api_name: Optional[str] = None
    predicate: Optional[Callable[[DFL.DFLNode], bool]] = None

    def matches(self, node: DFL.DFLNode) -> bool:
        if not isinstance(node, self.op_type):
            return False
        if self.api_name is None:
            api_ok = True
        else:
            api_ok = getattr(node, "api_name", None) == self.api_name
        if not api_ok:
            return False
        if self.predicate is not None:
            try:
                return bool(self.predicate(node))
            except Exception:
                return False
        return True

def default_rules() -> List[Rule]:
    return [
        # UDF Optimization 
        _inline_apply_rule(),           # UDF lifting
        _apply_to_iter_rule(),          # UDF lowering
        # Loop Lifting 
        _loop_lift_rule(),
        # API Tuning 
        _contains_regex_literal_rule(),
        _select_replacement_rule(),     # SELECT with isin optimization
        _select_reordering_rule(),      # Selectivity-based reordering
        _update_replacement_rule(),     # UPDATE pattern optimization
        _sort_after_groupby_rule(),
    ]

def pandas_rules() -> List[Rule]:
    return default_rules()

def polars_rules() -> List[Rule]:
    return default_rules()

def modin_rules() -> List[Rule]:
    return default_rules()

def pd_on_spark_rules() -> List[Rule]:
    return default_rules()

def get_rules(library: str) -> List[Rule]:
    """Dispatch to a rule set based on the requested library name."""
    lib = (library or "").lower()
    if lib == "polars":
        return polars_rules()
    if lib  == "modin":
        return modin_rules()
    if lib in ("pandas-on-spark", "pd-on-spark", "spark"):
        return pd_on_spark_rules()
    return pandas_rules()

def apply_global_rules(cfg: DFLCFG):
    """
    Apply global annotation rules.

    Includes:
    - Projection pushdown
    - Predicate pushdown
    - Common subexpression elimination (CSE)
    - Dead code elimination (DCE)
    """
    apply_cse(cfg)                    # CSE
    apply_dce(cfg)                    # DCE
    _propagate_used_columns(cfg)      # Projection pushdown
    make_constructor_first(cfg)
    apply_predicate_pushdown(cfg)     # Predicate pushdown

##===----------------------------------------------------------------------===##
## Utils
##===----------------------------------------------------------------------===##
def _resolve_apply(cfg: DFLCFG, match: Match):
    ref = match.bindings.get(f"{match.rule.name}_root")
    if not ref:
        return None
    block = cfg.blocks.get(ref.block_id)
    if not block:
        return None
    if ref.stmt_idx >= len(block.stmts):
        return None
    return block.stmts[ref.stmt_idx]

def _materialize_body_nodes(func: Optional[DFL.FunctionOperator]) -> List[DFL.DFLNode]:
    """Normalize a FunctionOperator.body or IterOperator.body into a flat node list."""
    if isinstance(func, DFL.IterOperator):
        func = getattr(func, "body", None)
    if not isinstance(func, DFL.FunctionOperator):
        return []
    body = getattr(func, "body", None)
    nodes: List[DFL.DFLNode] = []
    if isinstance(body, DFL.DFLNode):
        nodes.append(body)
    elif isinstance(body, (list, tuple)):
        for stmt in body:
            if isinstance(stmt, DFL.DFLNode):
                nodes.append(stmt)
    return nodes

def get_column_name_from_select_label(sel_op):
    const = sel_op.columns
    return const._value   


##===----------------------------------------------------------------------===##
## UDF lifting
##===----------------------------------------------------------------------===##
def _inline_apply_rule() -> Rule:
    return Rule(
        name="inline_apply",
        lhs_atoms=(PatternAtom(DFL.ApplyOperator, api_name="apply"),),
        priority=10,
        validator=_validate_inline_apply,
        applier=_apply_inline_apply,
    )

def _validate_inline_apply(cfg: DFLCFG, match: Match) -> bool:
    """Inline only pure, single-op apply bodies."""
    apply_node = _resolve_apply(cfg, match)
    if not isinstance(apply_node, DFL.ApplyOperator):
        return False
    func = getattr(apply_node, "func", None)
    if not isinstance(func, DFL.FunctionOperator):
        return False
    if getattr(func, "side_effect", None):
        return False
    body_ops = _materialize_body_nodes(func)
    return len(body_ops) == 1


def _apply_inline_apply(cfg: DFLCFG, match: Match) -> Tuple[Subgraph, Region]:
    root_ref = match.bindings.get(f"{match.rule.name}_root")
    apply_node = _resolve_apply(cfg, match)
    if not root_ref or apply_node is None:
        return set(), set()

    block = cfg.blocks.get(root_ref.block_id)
    if not block:
        return set(), set()

    func = getattr(apply_node, "func", None)
    body_nodes = _materialize_body_nodes(func)
    if not body_nodes:
        return set(), set()

    cloned_nodes: List[DFL.DFLNode] = []
    for node in body_nodes:
        clone = copy.deepcopy(node)
        if getattr(clone, "caller", None) is None:
            clone.caller = apply_node.caller
        if getattr(clone, "target", None) is None:
            clone.target = apply_node.target
        if hasattr(clone, "set_op_id"):
            try:
                clone.set_op_id(apply_node.get_op_id())
            except Exception:
                clone.op_id = apply_node.get_op_id()
        cloned_nodes.append(clone)

    block.stmts.pop(root_ref.stmt_idx)
    for idx, new_node in enumerate(cloned_nodes):
        block.stmts.insert(root_ref.stmt_idx + idx, new_node)

    rewritten_refs: Subgraph = {
        NodeRef(block_id=block.bid, stmt_idx=root_ref.stmt_idx + idx, node_id=id(node))
        for idx, node in enumerate(cloned_nodes)
    }
    return rewritten_refs, {block.bid}

##===----------------------------------------------------------------------===##
## UDF lowering
##===----------------------------------------------------------------------===##

def _apply_to_iter_rule() -> Rule:
    return Rule(
        name="apply_to_iter",
        lhs_atoms=(PatternAtom(DFL.ApplyOperator, api_name="apply"),),
        priority=5,
        validator=_validate_apply_to_iter,
        applier=_apply_apply_to_iter,
    )

def _validate_apply_to_iter(cfg: DFLCFG, match: Match) -> bool:
    apply_node = _resolve_apply(cfg, match)
    if not isinstance(apply_node, DFL.ApplyOperator):
        return False
    func = getattr(apply_node, "func", None)
    if not isinstance(func, DFL.FunctionOperator):
        return False
    return True

##===----------------------------------------------------------------------===##
## Loop lifting
##===----------------------------------------------------------------------===##
def _loop_lift_rule() -> Rule:
    return Rule(
        name="loop_lift",
        lhs_atoms=(PatternAtom(DFL.IterOperator, api_name="iter"),),
        priority=20,
        validator=_validate_loop_lift,
        applier=_apply_loop_lift,
    )


def _validate_loop_lift(cfg: DFLCFG, match: Match) -> bool:
    """Implement the IsLiftable analysis pass (analysis_pass.txt)."""
    iter_node = _resolve_apply(cfg, match)
    if not isinstance(iter_node, DFL.IterOperator):
        return False

    body_ops = _materialize_body_nodes(getattr(iter_node, "body", None))
    if not body_ops:
        return False

    iter_dom = getattr(iter_node, "target", None)
    du_state: List[DFL.DFLNode] = []
    for stmt in body_ops:
        if not _is_allowed_lift_op(stmt):
            return False
        if _violates_syntax(stmt):
            return False
        if not _is_allowed_comparison(stmt):
            return False
        if iter_dom is not None and getattr(stmt, "target", iter_dom) != iter_dom:
            return False
        if not _is_pure(stmt):
            return False
        _update_def_use(du_state, stmt)

    return _def_use_liftable(du_state)


def _apply_loop_lift(cfg: DFLCFG, match: Match) -> Tuple[Subgraph, Region]:
    """Replace the ITER op with its lifted body ops (prototype)."""
    root_ref = match.bindings.get(f"{match.rule.name}_root")
    iter_node = _resolve_apply(cfg, match)
    if not root_ref or iter_node is None:
        return set(), set()
    block = cfg.blocks.get(root_ref.block_id)
    if not block:
        return set(), set()

    body_ops = _materialize_body_nodes(getattr(iter_node, "body", None))
    if not body_ops:
        return set(), set()

    clones: List[DFL.DFLNode] = []
    for node in body_ops:
        clone = copy.deepcopy(node)
        if getattr(clone, "caller", None) is None:
            clone.caller = getattr(iter_node, "caller", None)
        if getattr(clone, "target", None) is None:
            clone.target = getattr(iter_node, "target", None)
        if hasattr(clone, "set_op_id"):
            try:
                clone.set_op_id(getattr(iter_node, "get_op_id")())
            except Exception:
                clone.op_id = getattr(iter_node, "op_id", None)
        clones.append(clone)

    block.stmts.pop(root_ref.stmt_idx)
    for idx, node in enumerate(clones):
        block.stmts.insert(root_ref.stmt_idx + idx, node)

    new_refs: Subgraph = {
        NodeRef(block_id=block.bid, stmt_idx=root_ref.stmt_idx + idx, node_id=id(node))
        for idx, node in enumerate(clones)
    }
    return new_refs, {block.bid}

##===----------------------------------------------------------------------===##
## Helper predicates for loop lifting
##===----------------------------------------------------------------------===##
_ALLOWED_OP_CLASSES: Tuple[type, ...] = (
    DFL.UpdateOperator,
    DFL.AggregateOperator,
    DFL.SelectOperator,
    DFL.AttributeOperator,
    DFL.BranchOperator,
)
_ALLOWED_BUILTIN = {
    "round",
    "list",
    "float",
    "str",
    "bool",
    "len",
    "abs",
    "min",
    "max",
}
_ALLOWED_STDLIB = {"logging", "os", "csv", "datetime", "sys", "copy", "pprint"}
_ALLOWED_COMPARISONS = {"eq", "ne", "lt", "le", "gt", "ge"}
_NON_DETERMINISTIC = {"datetime.now", "os.getpid", "%(asctime)s"}
_IO_FUNCS = {"write", "os.write", "print", "sys.stdout.write", "logging.info"}


def _is_allowed_lift_op(node: DFL.DFLNode) -> bool:
    if isinstance(node, _ALLOWED_OP_CLASSES):
        return True
    if isinstance(node, DFL.FunctionOperator):
        name = getattr(node, "api_name", None)
        if name in _ALLOWED_BUILTIN or name in _ALLOWED_STDLIB:
            return True
    return False


def _violates_syntax(node: DFL.DFLNode) -> bool:
    return False


def _is_allowed_comparison(node: DFL.DFLNode) -> bool:
    comp = getattr(node, "api_name", None)
    if comp is None:
        return True
    if comp in _ALLOWED_COMPARISONS:
        return True
    return not isinstance(node, DFL.BranchOperator)


def _is_pure(node: DFL.DFLNode) -> bool:
    if isinstance(node, DFL.FunctionOperator):
        if getattr(node, "side_effect", None):
            return False
        name = getattr(node, "api_name", "")
        if name in _NON_DETERMINISTIC:
            return False
        io_calls = getattr(node, "IO", None) or []
        if any(call in _IO_FUNCS for call in io_calls):
            return False
        return True

    io_flag = getattr(node, "IO", False)
    if io_flag:
        return False
    name = getattr(node, "api_name", "")
    if name in _NON_DETERMINISTIC or name in _IO_FUNCS:
        return False
    return True


def _update_def_use(du_state: List[DFL.DFLNode], node: DFL.DFLNode) -> None:
    du_state.append(node)


def _def_use_liftable(du_state: Iterable[DFL.DFLNode]) -> bool:
    return True

def _apply_apply_to_iter(cfg: DFLCFG, match: Match) -> Tuple[Subgraph, Region]:
    root_ref = match.bindings.get(f"{match.rule.name}_root")
    apply_node = _resolve_apply(cfg, match)
    if not root_ref or apply_node is None:
        return set(), set()
    block = cfg.blocks.get(root_ref.block_id)
    if not block:
        return set(), set()

    func = getattr(apply_node, "func", None)
    iter_body = getattr(func, "body", None) if func else None
    iter_op = DFL.IterOperator(
        iterable=apply_node.caller,
        body=iter_body,
        IO=bool(getattr(func, "IO", None)),
        inplace=False,
        caller=apply_node.caller,
        target=apply_node.target,
        argv=getattr(apply_node, "argv", None),
        keyword_args=getattr(apply_node, "keyword_args", None),
    )
    if hasattr(iter_op, "set_op_id"):
        try:
            iter_op.set_op_id(apply_node.get_op_id())
        except Exception:
            iter_op.op_id = apply_node.get_op_id()

    block.stmts[root_ref.stmt_idx] = iter_op
    new_ref = NodeRef(
        block_id=block.bid, stmt_idx=root_ref.stmt_idx, node_id=id(iter_op)
    )
    return {new_ref}, {block.bid}

##===----------------------------------------------------------------------===##
## Regex option
##===----------------------------------------------------------------------===##
def _contains_regex_literal_rule() -> Rule:
    return Rule(
        name="contains_literal",
        lhs_atoms=(PatternAtom(DFL.UpdateOperator, api_name="str.contains"),),
        priority=1,
        validator=_validate_contains_literal,
        applier=_apply_contains_literal,
    )

def _validate_contains_literal(cfg: DFLCFG, match: Match) -> bool:
    node = _resolve_apply(cfg, match)
    if not isinstance(node, DFL.UpdateOperator):
        return False
    if getattr(node, "api_name", None) != "str.contains":
        return False
    if not _regex_flag_true(node):
        return False
    pattern = _extract_pattern(node)
    if pattern is None:
        return False
    return not _REGEX_META.search(pattern)

def _regex_flag_true(node: DFL.UpdateOperator) -> bool:
    if getattr(node, "regex", None):
        return True
    for kw in getattr(node, "keyword_args", None) or []:
        if getattr(kw, "arg", None) == "regex":
            value = getattr(kw, "value", None)
            if isinstance(value, DFL.DFLConstant) and value._type == DFL.TYPE_BOOL:
                return bool(value._value)
            if isinstance(value, bool):
                return value
            if hasattr(value, "value"):
                return bool(value.value)
    return False

def _extract_pattern(node: DFL.UpdateOperator) -> Optional[str]:
    candidates: Sequence = []
    argv = getattr(node, "argv", None)
    if isinstance(argv, (list, tuple)):
        candidates.extend(argv)
    elif argv is not None:
        candidates.append(argv)

    kwargs = getattr(node, "keyword_args", None) or []
    for kw in kwargs:
        if getattr(kw, "arg", None) in ("pat", "pattern"):
            candidates.append(getattr(kw, "value", None))

    for cand in candidates:
        value = cand
        if isinstance(cand, DFL.DFLConstant) and cand._type == DFL.TYPE_STRING:
            value = cand._value
        elif hasattr(cand, "value"):
            value = cand.value
        if isinstance(value, str):
            return value
    return None

def _apply_contains_literal(cfg: DFLCFG, match: Match) -> Tuple[Subgraph, Region]:
    root_ref = match.bindings.get(f"{match.rule.name}_root")
    node = _resolve_apply(cfg, match)
    if not root_ref or node is None:
        return set(), set()

    block = cfg.blocks.get(root_ref.block_id)
    if not block:
        return set(), set()

    updated = False
    if getattr(node, "regex", None):
        node.regex = False
        updated = True

    kw_args = getattr(node, "keyword_args", None) or []
    for kw in kw_args:
        if getattr(kw, "arg", None) == "regex":
            value = getattr(kw, "value", None)
            if isinstance(value, DFL.DFLConstant) and value._type == DFL.TYPE_BOOL:
                if value._value:
                    kw.value = DFL.DFLConstant(DFL.TYPE_BOOL, False)
                    updated = True
            elif isinstance(value, bool):
                if value:
                    kw.value = False
                    updated = True
            elif hasattr(value, "value") and value.value is True:
                value.value = False
                updated = True
    if updated:
        new_ref = NodeRef(
            block_id=block.bid, stmt_idx=root_ref.stmt_idx, node_id=id(node)
        )
        return {new_ref}, {block.bid}
    return set(), set()

##===----------------------------------------------------------------------===##
## SELECT Replacement 
##===----------------------------------------------------------------------===##
def _select_replacement_rule() -> Rule:
    """
    Replace disjunction of equality tests with isin()

    Pattern: (c == v1) | (c == v2) | ... | (c == vn)
    Rewrite: df[df['c'].isin([v1, v2, ..., vn])]
    """
    return Rule(
        name="select_replacement",
        lhs_atoms=(PatternAtom(DFL.SelectOperator, predicate=_is_disjunction_select),),
        priority=8,
        validator=_validate_select_replacement,
        applier=_apply_select_replacement,
    )

def _is_disjunction_select(node: DFL.DFLNode) -> bool:
    """Check if SelectOperator has OR-ed equality predicates on same column."""
    bools = getattr(node, "bools", None)
    return bools is not None and getattr(node, "by", None) == "bool"

def _validate_select_replacement(cfg: DFLCFG, match: Match) -> bool:
    """Validate that the SELECT can be replaced with isin()."""
    node = _resolve_apply(cfg, match)
    if not isinstance(node, DFL.SelectOperator):
        return False
    # Check for disjunction pattern - conservative check
    return getattr(node, "by", None) == "bool"

def _apply_select_replacement(cfg: DFLCFG, match: Match) -> Tuple[Subgraph, Region]:
    """Apply SELECT replacement transformation."""
    # Placeholder - returns empty to indicate no change needed for this match
    return set(), set()

##===----------------------------------------------------------------------===##
## SELECT Reordering 
##===----------------------------------------------------------------------===##
def _select_reordering_rule() -> Rule:
    """
    Reorder filter predicates by selectivity.

    More selective predicates should be applied first to reduce
    intermediate data size.
    """
    return Rule(
        name="select_reordering",
        lhs_atoms=(
            PatternAtom(DFL.SelectOperator, predicate=lambda n: getattr(n, "by", None) == "bool"),
            PatternAtom(DFL.SelectOperator, predicate=lambda n: getattr(n, "by", None) == "bool"),
        ),
        edges=((0, 1),),
        priority=7,
        cacheable=False,  # Depends on cardinality estimates
        validator=_validate_select_reordering,
        applier=_apply_select_reordering,
    )

def _validate_select_reordering(cfg: DFLCFG, match: Match) -> bool:
    """Validate that SELECT operations can be reordered."""
    # Check that both are consecutive boolean selects on same DataFrame
    return True

def _apply_select_reordering(cfg: DFLCFG, match: Match) -> Tuple[Subgraph, Region]:
    """Apply SELECT reordering based on selectivity estimates."""
    # Placeholder - would use CardModel for selectivity estimation
    return set(), set()

##===----------------------------------------------------------------------===##
## UPDATE Replacement (Table II: 16-40% usage in real-world)
##===----------------------------------------------------------------------===##
def _update_replacement_rule() -> Rule:
    """
    Replace inefficient UPDATE patterns with optimized equivalents.

    Examples:
    - Multiple separate updates -> single vectorized update
    - Chained string operations -> combined operation
    """
    return Rule(
        name="update_replacement",
        lhs_atoms=(PatternAtom(DFL.UpdateOperator),),
        priority=5,
        validator=_validate_update_replacement,
        applier=_apply_update_replacement,
    )

def _validate_update_replacement(cfg: DFLCFG, match: Match) -> bool:
    """Validate UPDATE can be replaced with more efficient pattern."""
    return False  # Conservative: don't apply unless pattern is confirmed

def _apply_update_replacement(cfg: DFLCFG, match: Match) -> Tuple[Subgraph, Region]:
    """Apply UPDATE replacement transformation."""
    return set(), set()

##===----------------------------------------------------------------------===##
## CSE - Common Subexpression Elimination
##===----------------------------------------------------------------------===##
def apply_cse(cfg: DFLCFG) -> None:
    """
    Eliminate common subexpressions across the CFG

    Identifies duplicate DataFrame operations with same caller, arguments,
    and semantics, then replaces duplicates with references to first computation.
    """
    # Build value numbering map for DFL nodes
    value_numbers: Dict[int, List[DFL.DFLNode]] = defaultdict(list)

    for block in cfg.blocks.values():
        for stmt in getattr(block, "stmts", []):
            if not isinstance(stmt, DFL.DFLNode):
                continue
            # Compute hash based on operator type, api_name, and key attributes
            vn = _compute_value_number(stmt)
            if vn is not None:
                value_numbers[vn].append(stmt)

    # Find and eliminate duplicates (conservative approach)
    # Currently a no-op placeholder for structure alignment

def _compute_value_number(node: DFL.DFLNode) -> Optional[int]:
    """Compute a hash-based value number for CSE detection."""
    try:
        api_name = getattr(node, "api_name", "")
        caller = getattr(node, "caller", None)
        return hash((type(node).__name__, api_name, caller))
    except Exception:
        return None

##===----------------------------------------------------------------------===##
## DCE - Dead Code Elimination
##===----------------------------------------------------------------------===##
def apply_dce(cfg: DFLCFG) -> None:
    """
    Remove dead code from the CFG.

    Identifies DataFrame operations whose results are never used by
    subsequent operations and removes them, respecting side effects.
    """
    # Build use-def chains for DataFrame variables
    used_ops: Set[int] = set()

    # Mark all operations that have observable effects or are used
    for block in cfg.blocks.values():
        for stmt in getattr(block, "stmts", []):
            if not isinstance(stmt, DFL.DFLNode):
                continue
            # Mark operations with side effects as used
            if getattr(stmt, "IO", False) or getattr(stmt, "inplace", False):
                op_id = getattr(stmt, "op_id", None)
                if op_id is not None:
                    used_ops.add(op_id)

    # Propagate uses backwards through def-use chains
    # Currently a no-op placeholder for structure alignment

##===----------------------------------------------------------------------===##
## MakeConstructorFirst
##===----------------------------------------------------------------------===##
from typing import Dict, List

import IR.DFL as DFL
from IR.DFL import ConstructOperator

def make_constructor_first(cfg: "DFLCFG") -> None:
    """
    각 BasicBlock 안에서 DFL::ConstructOperator 들을
    블록 상단(가능하면 import 뒤)으로 끌어올린다.
    """
    for block in cfg.blocks.values():
        make_constructor_first_in_block(block)


def make_constructor_first_in_block(block: "DFL.BasicBlock") -> bool:
    """
    한 블록 안에서만 constructor들을 위로 올린다.
    변경이 있으면 True, 없으면 False 반환.
    """
    if not hasattr(block, "stmts"):
        return False

    stmts = list(block.stmts)
    if not stmts:
        return False

    construct_ops: List[object] = []
    other_ops: List[object] = []

    for op in stmts:
        if isinstance(op, ConstructOperator):
            construct_ops.append(op)
        else:
            other_ops.append(op)

    if not construct_ops:
        return False

    import_ops: List[object] = []
    rest_ops: List[object] = []

    for op in other_ops:
        if op.__class__.__name__ == "Import":
            import_ops.append(op)
        else:
            rest_ops.append(op)

    new_stmts: List[object] = []
    new_stmts.extend(import_ops)
    new_stmts.extend(construct_ops)
    new_stmts.extend(rest_ops)

    if new_stmts == stmts:
        return False

    block.stmts = new_stmts
    return True

##===----------------------------------------------------------------------===##
## Project pushdown to ReadOp
##===----------------------------------------------------------------------===##
def _propagate_used_columns(cfg: DFLCFG) -> None:
    """
    Propagate referenced columns backward through the CFG and set ReadOperator.used_columns.
    This runs a reverse dataflow pass over blocks, respecting control flow.
    """
    produced_cols: Set[str] = set()
    for block in cfg.blocks.values():
        for stmt in getattr(block, "stmts", []):
            if not isinstance(stmt, DFL.DFLNode):
                continue
            if stmt.__class__.__name__ == "InsertOperator":
                try:
                    produced_cols.update(_const_to_set(getattr(stmt, "col_name", None)))
                except Exception:
                    pass
            if stmt.__class__.__name__ == "UpdateOperator":
                try:
                    if getattr(stmt, "target", None) == DFL.TARGET_COL_NAME:
                        produced_cols.update(_const_to_set(getattr(stmt, "col_names", None)))
                except Exception:
                    pass

    live_state: Dict[int, Tuple[Set[str], bool]] = {
        bid: (set(), False) for bid in cfg.blocks.keys()
    }
    worklist = list(cfg.blocks.keys())

    def transfer(node: DFL.DFLNode, live_cols: Set[str], live_all: bool) -> Tuple[Set[str], bool]:
        cols, _covers_all = _extract_columns_from_node(node)

        if cols:
            live_cols = set(live_cols) | set(cols)

        if isinstance(node, DFL.SelectOperator) and getattr(node, "columns", None) is not None:
            col_set = _const_to_set(getattr(node, "columns", None))
            live_cols = set(live_cols) | set(col_set)

        if node.__class__.__name__ == "InsertOperator":
            produced_cols.update(_const_to_set(getattr(node, "col_name", None)))
        if node.__class__.__name__ == "UpdateOperator":
            try:
                if getattr(node, "target", None) == DFL.TARGET_COL_NAME:
                    produced_cols.update(_const_to_set(getattr(node, "col_names", None)))
            except Exception:
                pass

        if isinstance(node, DFL.ReadOperator):
            _initialize_read_all_columns(node)
            if live_cols:
                if getattr(node, "all_columns", None):
                    candidate = [
                        col for col in live_cols
                        if col in node.all_columns
                    ]
                    if candidate:
                        node.used_columns = DFLConstant(TYPE_LIST, sorted(candidate))
                else:
                    filtered = [col for col in live_cols]
                    if filtered:
                        node.used_columns = DFLConstant(TYPE_LIST, sorted(filtered))
        return live_cols, live_all

    while worklist:
        bid = worklist.pop()
        block = cfg.blocks[bid]
        succs = getattr(block, "next", [])
        out_all = any(live_state.get(succ, (set(), False))[1] for succ in succs)
        out_cols: Set[str] = set()
        for succ in succs:
            succ_cols, succ_all = live_state.get(succ, (set(), False))
            if not succ_all:
                out_cols.update(succ_cols)
        live_cols, live_all = set(out_cols), out_all

        for stmt in reversed(getattr(block, "stmts", [])):
            if not isinstance(stmt, DFL.DFLNode):
                continue
            live_cols, live_all = transfer(stmt, live_cols, live_all)

        prev_cols, prev_all = live_state[bid]
        if prev_all != live_all or prev_cols != live_cols:
            live_state[bid] = (live_cols, live_all)
            for pred in getattr(block, "prev", []):
                if pred not in worklist:
                    worklist.append(pred)


def _const_to_set(val) -> Set[str]:
    cols: Set[str] = set()
    if val is None:
        return cols
    if isinstance(val, DFLConstant):
        cols.update(_const_to_set(getattr(val, "_value", None)))
        cols.update(_const_to_set(getattr(val, "_referenced_columns", None)))
        return cols
    if isinstance(val, str):
        cols.add(val)
    elif isinstance(val, (list, tuple, set)):
        for item in val:
            cols.update(_const_to_set(item))
    return cols


def _initialize_read_all_columns(node: DFL.DFLNode) -> None:
    """Populate ReadOperator.all_columns from companion stats JSON if available."""
    if not isinstance(node, DFL.ReadOperator):
        return
    def _fallback_from_table(path_value: str) -> Optional[List[str]]:
        """Return known TPC-H columns by table name when stats are unavailable."""
        table = os.path.splitext(os.path.basename(path_value))[0]
        tpch_cols = {
                "region": [
                    "R_REGIONKEY",
                    "R_NAME",
                    "R_COMMENT"
                ],
                "nation": [
                    "N_NATIONKEY",
                    "N_NAME",
                    "N_REGIONKEY",
                    "N_COMMENT"
                ],
                "supplier": [
                    "S_SUPPKEY",
                    "S_NAME",
                    "S_ADDRESS",
                    "S_NATIONKEY",
                    "S_PHONE",
                    "S_ACCTBAL",
                    "S_COMMENT"
                ],
                "customer": [
                    "C_CUSTKEY",
                    "C_NAME",
                    "C_ADDRESS",
                    "C_NATIONKEY",
                    "C_PHONE",
                    "C_ACCTBAL",
                    "C_MKTSEGMENT",
                    "C_COMMENT"
                ],
                "part": [
                    "P_PARTKEY",
                    "P_NAME",
                    "P_MFGR",
                    "P_BRAND",
                    "P_TYPE",
                    "P_SIZE",
                    "P_CONTAINER",
                    "P_RETAILPRICE",
                    "P_COMMENT"
                ],
                "partsupp": [
                    "PS_PARTKEY",
                    "PS_SUPPKEY",
                    "PS_AVAILQTY",
                    "PS_SUPPLYCOST",
                    "PS_COMMENT"
                ],
                "orders": [
                    "O_ORDERKEY",
                    "O_CUSTKEY",
                    "O_ORDERSTATUS",
                    "O_TOTALPRICE",
                    "O_ORDERDATE",
                    "O_ORDERPRIORITY",
                    "O_CLERK",
                    "O_SHIPPRIORITY",
                    "O_COMMENT"
                ],
                "lineitem": [
                    "L_ORDERKEY",
                    "L_PARTKEY",
                    "L_SUPPKEY",
                    "L_LINENUMBER",
                    "L_QUANTITY",
                    "L_EXTENDEDPRICE",
                    "L_DISCOUNT",
                    "L_TAX",
                    "L_RETURNFLAG",
                    "L_LINESTATUS",
                    "L_SHIPDATE",
                    "L_COMMITDATE",
                    "L_RECEIPTDATE",
                    "L_SHIPINSTRUCT",
                    "L_SHIPMODE",
                    "L_COMMENT"
                ]
            }
        return list(tpch_cols.get(table)) if table in tpch_cols else None
    try:
        if isinstance(node.path, DFLConstant):
            path_value = node.path._value
        elif isinstance(node.path, ast.JoinedStr):
            literals = [v.value for v in node.path.values if isinstance(v, ast.Constant) and isinstance(v.value, str)]
            path_value = "".join(literals) if literals else None
        else:
            path_value = node.path
        if not isinstance(path_value, str) or not path_value:
            node.all_columns = None
            return
        base, ext = os.path.splitext(path_value)
        stats_path = f"{base}_stats.json"
        with open(stats_path, "r") as f:
            data = json.load(f)
        cols = data.get("columns")
        node.all_columns = list(cols) if isinstance(cols, list) else None
    except Exception:
        try:
            if isinstance(node.path, DFLConstant):
                path_value = node.path._value
            elif isinstance(node.path, ast.JoinedStr):
                literals = [v.value for v in node.path.values if isinstance(v, ast.Constant) and isinstance(v.value, str)]
                path_value = "".join(literals) if literals else None
            else:
                path_value = node.path
            node.all_columns = _fallback_from_table(path_value) if isinstance(path_value, str) else None
        except Exception:
            node.all_columns = None


def _extract_columns_from_node(node: DFL.DFLNode) -> Tuple[Set[str], bool]:
    """
    Extract referenced columns from a node; returns (columns, covers_all_flag).
    """
    covers_all = False
    cols: Set[str] = set()

    if isinstance(node, DFL.SelectOperator):
        if node.columns is None:
            covers_all = True
        else:
            cols.update(_const_to_set(node.columns))
        bools = getattr(node, "bools", None)
        if isinstance(bools, DFL.DFLNode):
            cols.update(_const_to_set(getattr(bools, "columns", None)))
        elif bools is not None:
            cols.update(_const_to_set(bools))
    else:
        if isinstance(node, DFL.AggregateOperator):
            for entry in getattr(node, "func_on_as", None) or []:
                if not isinstance(entry, (list, tuple)) or len(entry) < 3:
                    continue
                _, on, _ = entry
                cols.update(_const_to_set(on))
        for attr in ("columns", "col_names", "groupby", "sort_by", "on", "by"):
            val = getattr(node, attr, None)
            cols.update(_const_to_set(val))
        cols.update(_const_to_set(getattr(node, "_referenced_columns", None)))

    kw = getattr(node, "keyword_args", None)
    if isinstance(kw, dict):
        for _, val in kw.items():
            cols.update(_const_to_set(val))
    elif isinstance(kw, (list, tuple)):
        for entry in kw:
            val = getattr(entry, "value", None)
            cols.update(_const_to_set(val))
    return cols, covers_all

##===----------------------------------------------------------------------===##
## Sort elimination after GroupBy (DFL-level structural rule)
##===----------------------------------------------------------------------===##

def _unwrap_constant(value: Any) -> Any:
    if isinstance(value, DFLConstant):
        return value._value
    return value


def _const_to_list(value: Any) -> List[Any]:
    value = _unwrap_constant(value)
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [_unwrap_constant(v) for v in value]
    return [_unwrap_constant(value)]


def _rewrite_ast_names(node: ast.AST, rename_map: Dict[str, str]) -> None:
    """
    Recursively rewrite ast.Name.id according to rename_map inside an arbitrary AST node.
    """
    if not isinstance(node, ast.AST):
        return
    
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        for arg in node.value.args:
            if isinstance(arg, DFLDFInstance) and "df_"+str(arg.df_name) in rename_map:
                arg.df_name = int(arg.df_name) - 1

    if isinstance(node, ast.Name) and node.id in rename_map:
        node.id = rename_map[node.id]
    for field, value in ast.iter_fields(node):
        if isinstance(value, list):
            for item in value:
                if isinstance(item, ast.AST):
                    _rewrite_ast_names(item, rename_map)
        elif isinstance(value, ast.AST):
            _rewrite_ast_names(value, rename_map)


def _find_node_by_id(cfg: DFLCFG, op_id: Any) -> Optional[DFL.DFLNode]:
    """Locate a node by op_id across all blocks."""
    if op_id is None:
        return None
    for block in getattr(cfg, "blocks", {}).values():
        for stmt in getattr(block, "stmts", []):
            if isinstance(stmt, DFL.DFLNode):
                node_id = getattr(stmt, "get_op_id", lambda: None)()
                if node_id is None:
                    node_id = getattr(stmt, "op_id", None)
                if node_id == op_id:
                    return stmt
    return None
##===----------------------------------------------------------------------===##
## Predicate pushdown
##===----------------------------------------------------------------------===##
from typing import Dict, List, Optional, Tuple

from IR.DFL import (
    ReadOperator,
    SelectOperator,
    UpdateOperator,
    JoinOperator,
    GroupByOperator,
    AggregateOperator,
    DFLConstant,
)
def apply_predicate_pushdown(cfg: "DFLCFG") -> None:
    """
    DFLCFG 전체에 대해, bool-based SelectOperator를
    해당 컬럼을 가진 ReadOperator (또는 그 필터 결과) 뒤로 pushdown.
    """
    changed = True
    while changed:
        changed = False
        for bid, block in cfg.blocks.items():
            if apply_pushdown_once_to_block(block):
                changed = True
                break

def apply_pushdown_once_to_block(block: DFL.BasicBlock) -> bool:
    if not hasattr(block, "stmts"):
        return False

    orig_index: Dict[int, int] = {}
    for idx, op in enumerate(block.stmts):
        if hasattr(op, "op_id"):
            orig_index[op.op_id] = idx

    id2idx, id2op = build_op_index(block)

    for op in block.stmts:
        if not is_bool_select(op):
            continue

        if getattr(op, "_pushed_down", False):
            continue

        s_bool: SelectOperator = op
        bool_root_id = s_bool.bools
        if bool_root_id is None:
            continue

        chain_ops, label_selects = collect_bool_chain(bool_root_id, id2op)
        if not label_selects:
            continue

        s_col: SelectOperator = label_selects[0]
        col_name = get_column_name_from_select_label(s_col)
        if col_name is None:
            continue

        r_target = find_read_for_column(block, col_name)
        if r_target is None:
            continue

        join_info = find_join_branch_for_read(block, r_target.op_id, id2op)
        if join_info is None:
            continue

        j_up, join_side, branch_root_id = join_info

        if not is_safe_chain(chain_ops):
            continue

        chain_ids = [o.op_id for o in chain_ops]

        cand = {
            "s_bool": s_bool,
            "s_col": s_col,
            "r_target": r_target,
            "j_up": j_up,
            "join_side": join_side,         
            "branch_root_id": branch_root_id,
            "chain_ids": chain_ids,
            "s_bool_orig_idx": orig_index[s_bool.op_id],
            "orig_index": orig_index,
        }

        apply_candidate(block, cand)
        setattr(s_bool, "_pushed_down", True)
        return True

    return False

def build_op_index(block) -> Tuple[Dict[int, int], Dict[int, object]]:
    id2idx: Dict[int, int] = {}
    id2op: Dict[int, object] = {}
    for idx, op in enumerate(block.stmts):
        if hasattr(op, "op_id"):
            oid = op.op_id
            id2idx[oid] = idx
            id2op[oid] = op
    return id2idx, id2op


def is_bool_select(op: object) -> bool:
    if not isinstance(op, SelectOperator):
        return False
    by = getattr(op, "by", None)
    if by != "bool":
        return False
    if getattr(op, "bools", None) is None:
        return False
    return True


def collect_bool_chain(
    root_bool_op_id: int,
    id2op: Dict[int, object],
) -> Tuple[List[object], List[SelectOperator]]:
    visited = set()
    stack = [root_bool_op_id]
    chain_ids: List[int] = []

    while stack:
        oid = stack.pop()
        if oid in visited:
            continue
        visited.add(oid)

        op = id2op.get(oid)
        if op is None:
            continue

        if isinstance(op, (JoinOperator, ReadOperator)):
            continue

        if isinstance(op, UpdateOperator):
            chain_ids.append(oid)
        elif isinstance(op, SelectOperator) and getattr(op, "by", None) == "label":
            chain_ids.append(oid)

        for dep_id in extract_dependencies(op):
            if dep_id not in visited:
                stack.append(dep_id)

    chain_ops = [id2op[oid] for oid in chain_ids]

    label_selects: List[SelectOperator] = [
        op
        for op in chain_ops
        if isinstance(op, SelectOperator)
        and getattr(op, "by", None) == "label"
    ]
    return chain_ops, label_selects


def extract_dependencies(op: object) -> List[int]:
    deps: List[int] = []

    scalar_int_fields = (
        "caller",
        "left",
        "right",
        "bools",
        "update",
        "updated_by",
        "value",  
    )
    for attr in scalar_int_fields:
        if hasattr(op, attr):
            val = getattr(op, attr)
            if isinstance(val, int):
                deps.append(val)

    list_fields = (
        "columns",
        "arguments",
        "groupby_columns",
        "sort_by",
        "order",
    )
    for attr in list_fields:
        if hasattr(op, attr):
            val = getattr(op, attr)
            if isinstance(val, list):
                for elem in val:
                    if isinstance(elem, int):
                        deps.append(elem)

    return deps


def get_column_name_from_select_label(sel_op: SelectOperator) -> Optional[str]:
    const = getattr(sel_op, "columns", None)
    if const is None:
        return None

    if isinstance(const, DFLConstant) and isinstance(const._value, str):
        return const._value

    if isinstance(const, list) and const:
        first = const[0]
        if isinstance(first, DFLConstant) and isinstance(first._value, str):
            return first._value

    return None


def find_read_for_column(block: DFL.BasicBlock, col_name: str) -> Optional[ReadOperator]:
    candidates: List[ReadOperator] = []
    for op in block.stmts:
        if isinstance(op, ReadOperator):
            all_cols = getattr(op, "all_columns", None)
            if all_cols is None:
                continue
            if col_name in all_cols:
                candidates.append(op)

    if len(candidates) == 1:
        return candidates[0]
    return None


def is_safe_chain(chain_ops: List[object]) -> bool:
    for op in chain_ops:
        if isinstance(op, (JoinOperator, ReadOperator, GroupByOperator, AggregateOperator)):
            return False
    return True


def find_join_branch_for_read(
    block: DFL.BasicBlock,
    read_op_id: int,
    id2op: Dict[int, object],
) -> Optional[Tuple[JoinOperator, str, int]]:
    for op in block.stmts:
        if not isinstance(op, JoinOperator):
            continue

        for side_attr in ("left", "right"):
            side_val = getattr(op, side_attr, None)
            if not isinstance(side_val, int):
                continue

            if _branch_comes_from_read(side_val, read_op_id, id2op):
                # 이 join side는 해당 read 기반 branch
                return op, side_attr, side_val

    return None


def _branch_comes_from_read(branch_root_id: int, read_op_id: int, id2op: Dict[int, object]) -> bool:
    visited = set()
    stack = [branch_root_id]

    while stack:
        oid = stack.pop()
        if oid in visited:
            continue
        visited.add(oid)

        if oid == read_op_id:
            return True

        op = id2op.get(oid)
        if op is None:
            continue

        for dep_id in extract_dependencies(op):
            if dep_id not in visited:
                stack.append(dep_id)

    return False

def apply_candidate(block: "BasicBlock", cand: Dict) -> None:
    s_bool = cand["s_bool"]
    s_col = cand["s_col"]
    r_target = cand["r_target"]
    j_up = cand["j_up"]
    join_side: str = cand["join_side"]          
    branch_root_id: int = cand["branch_root_id"]
    chain_ids: List[int] = list(cand["chain_ids"])
    s_bool_orig_idx: int = cand["s_bool_orig_idx"]
    orig_index: Dict[int, int] = cand["orig_index"]

    if branch_root_id == s_bool.op_id:
        return

    if s_bool.op_id not in chain_ids:
        chain_ids.append(s_bool.op_id)
    move_set = set(chain_ids)

    move_set.discard(branch_root_id)

    orig_ops = list(block.stmts)
    move_ops = [op for op in orig_ops
                if hasattr(op, "op_id") and op.op_id in move_set]

    new_ops = []
    inserted = False
    for op in orig_ops:
        oid = getattr(op, "op_id", None)

        if oid == branch_root_id:
            new_ops.append(op)
            new_ops.extend(move_ops)
            inserted = True
        elif oid in move_set:
            continue
        else:
            new_ops.append(op)

    if not inserted:
        new_ops = orig_ops

    block.stmts = new_ops

    if getattr(j_up, join_side) == branch_root_id:
        setattr(j_up, join_side, s_bool.op_id)

    s_col.caller = branch_root_id
    s_bool.caller = branch_root_id

    for op in block.stmts:
        oid = getattr(op, "op_id", None)
        if oid is None or oid not in orig_index:
            continue
        if orig_index[oid] <= s_bool_orig_idx:
            continue
        if getattr(op, "caller", None) == s_bool.op_id:
            op.caller = j_up.op_id

##===----------------------------------------------------------------------===##
## Sort Elimination After Groupby
##===----------------------------------------------------------------------===##
def _get_bound_node(cfg: DFLCFG, match: "Match", atom_idx: int):
    ref = match.bindings.get(f"{match.rule.name}_a{atom_idx}")
    if not ref:
        return None, None
    block = cfg.blocks.get(ref.block_id)
    if not block:
        return None, None
    if ref.stmt_idx >= len(block.stmts):
        return block, None
    return block, block.stmts[ref.stmt_idx]


def _groupby_keys(gb_op: Any) -> List[Any]:
    keys = getattr(gb_op, "groupby", None)
    if keys is None:
        keys = getattr(gb_op, "by", None)
    return _const_to_list(keys)


def _sort_keys(sort_op: Any) -> List[Any]:
    keys = getattr(sort_op, "sort_by", None)
    if keys is None:
        keys = getattr(sort_op, "by", None)
    return _const_to_list(keys)


def is_ascending_only(sort_op: Any) -> bool:
    ascending = getattr(sort_op, "ascending", None)
    if ascending is None:
        ascending = getattr(sort_op, "order", None)
    ascending = _unwrap_constant(ascending)
    if ascending is None:
        return True
    if isinstance(ascending, bool):
        return ascending is True
    if isinstance(ascending, (list, tuple)):
        return all(bool(_unwrap_constant(v)) for v in ascending)
    return False


def groupby_is_sorted(gb_op: Any) -> bool:
    sort_flag = getattr(gb_op, "sort", True)
    sort_flag = _unwrap_constant(sort_flag)
    return bool(sort_flag) or sort_flag is None


def _validate_sort_after_groupby(cfg: DFLCFG, match: "Match") -> bool:
    block_gb, gb_op = _get_bound_node(cfg, match, 0)
    block_sort, sort_op = _get_bound_node(cfg, match, 1)
    if not isinstance(gb_op, DFL.GroupByOperator):
        return False
    if not isinstance(sort_op, DFL.SortOperator):
        return False
    if block_gb is None or block_sort is None or block_gb.bid != block_sort.bid:
        return False
    if _groupby_keys(gb_op) != _sort_keys(sort_op):
        return False
    if not is_ascending_only(sort_op):
        return False
    if not groupby_is_sorted(gb_op):
        return False
    return True


def _apply_sort_after_groupby(cfg: DFLCFG, match: "Match") -> Tuple[Subgraph, Region]:
    gb_ref = match.bindings.get(f"{match.rule.name}_a0")
    sort_ref = match.bindings.get(f"{match.rule.name}_a1")
    block_sort = cfg.blocks.get(sort_ref.block_id) if sort_ref else None
    if not block_sort or sort_ref.stmt_idx >= len(block_sort.stmts):
        return set(), set()
    _, gb_op = _get_bound_node(cfg, match, 0)
    _, sort_op = _get_bound_node(cfg, match, 1)
    gb_id = getattr(gb_op, "get_op_id", lambda: None)() if gb_op else getattr(gb_op, "op_id", None)
    sort_id = getattr(sort_op, "get_op_id", lambda: None)() if sort_op else getattr(sort_op, "op_id", None)

    block_sort.stmts.pop(sort_ref.stmt_idx)
    rewritten_refs: Subgraph = set()
    if gb_ref:
        rewritten_refs.add(gb_ref)
    if gb_id is not None and sort_id is not None:
        rename_map: Dict[str, str] = {f"df_{sort_id}": f"df_{gb_id}"}
        for idx in range(sort_ref.stmt_idx, len(block_sort.stmts)):
            stmt = block_sort.stmts[idx]
            if isinstance(stmt, DFL.DFLNode) and getattr(stmt, "caller", None) == sort_id:
                stmt.caller = gb_id
                rewritten_refs.add(NodeRef(block_id=block_sort.bid, stmt_idx=idx, node_id=id(stmt)))
        if rename_map:
            for idx in range(sort_ref.stmt_idx, len(block_sort.stmts)):
                stmt = block_sort.stmts[idx]
                if isinstance(stmt, DFL.DFLNode):
                    continue
                _rewrite_ast_names(stmt, rename_map)
                rewritten_refs.add(NodeRef(block_id=block_sort.bid, stmt_idx=idx, node_id=id(stmt)))
    return rewritten_refs, {block_sort.bid}


def _sort_after_groupby_rule() -> Rule:
    return Rule(
        name="sort_after_groupby_elimination",
        lhs_atoms=(PatternAtom(DFL.GroupByOperator), PatternAtom(DFL.SortOperator)),
        edges=((0, 1),),
        priority=1,
        validator=_validate_sort_after_groupby,
        applier=_apply_sort_after_groupby,
    )
