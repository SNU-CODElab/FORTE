from __future__ import annotations
import ast, astor, copy, logging
import json
import os
from dataclasses import dataclass

from typing import Dict, List, Tuple, Set, Optional, Type, Any

from IR import DFL
from Py2DFLTranslator.pandas_dfl_parser import PandasStmtExprVisitor
from Py2DFLTranslator.polars_dfl_parser import PolarsStmtExprVisitor
from DFL2PyTranslator.dfl_pandas_unparser import DFLPandasUnParser
from DFL2PyTranslator.dfl_polars_unparser import DFLPolarsUnParser

LOGGER = logging.getLogger("FORTE")

from itertools import count
_bid = count(0)
def next_bid():
    return next(_bid)

def _make_unparser(library_name: str, symbol_table: dict = None):
    normalized = (library_name or "").lower()
    if (
        normalized.startswith("pl")
        or "polars" in normalized
        or "lazyframe" in normalized
        or "eagerframe" in normalized
    ):
        return DFLPolarsUnParser(library_name)
    return DFLPandasUnParser(library_name, symbol_table=symbol_table)

class _NullStmtExprVisitor:
    def __init__(self):
        self.ops = []
        self.is_df_op = False
        self._symbol_table = {}
        self._op_table = {}

    def visit(self, node):
        return node

    def visit_FunctionDef(self, node):
        return node

    def visit_If(self, node):
        # Return None to indicate no DFL translation - use original AST
        return None

    def update_symbol_table(self, symbol_table):
        self._symbol_table = dict(symbol_table)

    def get_symbol_table(self):
        return dict(self._symbol_table)

    def get_op_table(self):
        return dict(self._op_table)

class BlockId():
    counter: int = 0
    def gen(self) -> int:
        self.counter += 1
        return self.counter


class BasicBlock:
    def __init__(self, bid: int):
        self.bid: int = bid
        self.stmts: List[Type[ast.AST]] = []
        self.calls: List[str] = []
        self.prev: List[int] = []
        self.next: List[int] = []

    def is_empty(self) -> bool:
        return len(self.stmts) == 0

    def has_next(self) -> bool:
        return len(self.next) != 0

    def has_previous(self) -> bool:
        return len(self.prev) != 0

    def remove_from_prev(self, prev_bid: int) -> None:
        if prev_bid in self.prev:
            self.prev.remove(prev_bid)

    def remove_from_next(self, next_bid: int) -> None:
        if next_bid in self.next:
            self.next.remove(next_bid)

    def stmts_to_code(self) -> str:
        code = ''
        for stmt in self.stmts:
            if isinstance(stmt, DFL.DFLNode):
                continue
            try:
                line = astor.to_source(stmt)
            except AttributeError:
                line = ast.unparse(stmt)
            code += line.split('\n')[0] + "\n" if type(stmt) in [ast.If, ast.For, ast.While, ast.FunctionDef,
                                                                 ast.AsyncFunctionDef] else line
        return code

    def calls_to_code(self) -> str:
        return '\n'.join(self.calls)


class DFLCFG:
    def __init__(self):
        self.start: Optional[BasicBlock] = None
        self.func_calls: Dict[str, DFLCFG] = {}
        self.blocks: Dict[int, BasicBlock] = {}
        self.edges: Dict[Tuple[int, int], Type[ast.AST]] = {}
        self.library: Optional[str] = None
        self.library_alias: Optional[str] = None
        self.symbol_table: Dict[str, int] = {}  # Maps original var names to df_N ids

    def show_ops(
        self,
        calls: bool = False,
        library_alias: Optional[str] = None,
        py_mode: str = "ast",           # "ast" | "dump"
        dump_kwargs: Optional[dict] = None,
    ) -> None:
        """
        DFL-level operator view (and Python nodes at AST level).

        - DFL node : print_op() result is printed first. (if not, DFLUnParser visit string is used as fallback)
        - Python   : if py_mode=="ast", simply print the class name + one line representation, if "dump" use ast.dump()
        """
        resolved_library = library_alias or self.library_alias or self.library or "pandas"
        unparser = _make_unparser(resolved_library)

        if dump_kwargs is None:
            dump_kwargs = dict(annotate_fields=False, include_attributes=False)

        for bid in sorted(self.blocks.keys()):
            block = self.blocks[bid]
            print(f"Block {bid}:")
            print("  ops:")

            if not block.stmts:
                print("    <empty>")
            else:
                for idx, stmt in enumerate(block.stmts):
                    if isinstance(stmt, DFL.DFLNode):
                        header = f"[{idx}] DFL::{stmt.__class__.__name__}"
                        printed = False

                        printer = getattr(stmt, "print_op", None)
                        if callable(printer):
                            try:
                                op_str = printer()
                                if op_str:
                                    print(f"    {header}")
                                    for ln in op_str.splitlines():
                                        print(f"      {ln}")
                                    printed = True
                            except Exception:
                                LOGGER.debug("print_op() failed", exc_info=True)

                        if not printed:
                            try:
                                txt = (unparser.visit(stmt) or "").rstrip()
                            except Exception:
                                LOGGER.debug("DFL unparse failed; fallback to repr", exc_info=True)
                                txt = repr(stmt)
                            lines = txt.splitlines() or [repr(stmt)]
                            print(f"    {header}")
                            for ln in lines:
                                print(f"      {ln}")
                    else:
                        kind = stmt.__class__.__name__
                        if py_mode == "dump":
                            try:
                                short = ast.dump(stmt, **dump_kwargs)
                            except Exception:
                                short = repr(stmt)
                            print(f"    [{idx}] PY::{kind}  {short}")
                        else:
                            try:
                                text = (unparser.visit(stmt) or "").strip()
                                one = text.splitlines()[0] if text else ""
                            except Exception:
                                try:
                                    one = ast.unparse(stmt)
                                    one = one.splitlines()[0]
                                except Exception:
                                    one = ast.dump(stmt, **dump_kwargs)
                            print(f"    [{idx}] PY::{kind}  {one}")

            if calls and block.calls:
                print("  calls:")
                for call in block.calls:
                    print(f"    {call}")

            print(f"  prev: {block.prev or []}")
            print(f"  next: {block.next or []}")

        if self.edges:
            print("Edges:")
            for frm, to in sorted(self.edges.keys()):
                cond = self.edges[(frm, to)]
                if cond is None:
                    label = "unconditional"
                else:
                    try:
                        label = (unparser.visit(cond) or "").strip() or "<expr>"
                    except Exception:
                        try:
                            label = ast.unparse(cond)
                        except Exception:
                            label = ast.dump(cond, **dump_kwargs)
                print(f"  {frm} -> {to} [{label}]")
        else:
            print("Edges: <none>")

        for func_name, cfg in self.func_calls.items():
            print(f"\nFunction CFG `{func_name}`:")
            cfg.show_ops(calls=calls, library_alias=library_alias, py_mode=py_mode, dump_kwargs=dump_kwargs)


    def show_unparsed(self, calls: bool = False, library_alias: Optional[str] = None) -> None:
        resolved_library = library_alias or self.library_alias or self.library or 'pandas'
        unparser = _make_unparser(resolved_library, symbol_table=self.symbol_table)

        for bid in sorted(self.blocks.keys()):
            block = self.blocks[bid]
            print(f'Block {bid}:')
            print('  statements:')
            if not block.stmts:
                print('    <empty>')
            else:
                for idx, stmt in enumerate(block.stmts):
                    try:
                        text = unparser.visit(stmt) or ""
                    except Exception:
                        LOGGER.debug("Unparse failed; falling back to repr", exc_info=True)
                        text = repr(stmt)
                    lines = [ln for ln in text.rstrip().splitlines()] or [repr(stmt)]
                    
                    if len(lines) == 1:
                        print(f'    [{idx}] {lines[0]}')
                    else:
                        print(f'    [{idx}] {lines[0]}')
                        for ln in lines[1:]:
                            print(f'      {ln}')

            if calls and block.calls:
                print('  calls:')
                for call in block.calls:
                    print(f'    {call}')

            print(f'  prev: {block.prev or []}')
            print(f'  next: {block.next or []}')

        if self.edges:
            print('Edges:')
            for frm, to in sorted(self.edges.keys()):
                cond = self.edges[(frm, to)]
                if cond:
                    try:
                        label = (unparser.visit(cond) or '').strip() or '<expr>'
                    except Exception:
                        LOGGER.debug("Edge condition unparse failed; fallback to repr", exc_info=True)
                        label = repr(cond)
                else:
                    label = 'unconditional'
                print(f'  {frm} -> {to} [{label}]')
        else:
            print('Edges: <none>')

        for func_name, cfg in self.func_calls.items():
            print(f'\nFunction CFG `{func_name}`:')
            cfg.show_unparsed(calls, library_alias)

    def _stmt_to_source(self, stmt, unparser) -> str:
        """Render a single statement or DFL node into Python source."""
        
        try:
            return (unparser.visit(stmt) or "").rstrip()
        except Exception:
            LOGGER.debug("Failed to unparse DFL node", exc_info=True)
            try:
                return astor.to_source(stmt).rstrip()
            except Exception:
                LOGGER.debug("Failed to unparse AST statement", exc_info=True)
                return ""

    def execute(self, library: Optional[str] = None) -> None:
        if library:
            resolved_library = library
        else:
            resolved_library = self.library_alias or self.library or "pandas"
        unparser = _make_unparser(resolved_library)

        src_lines: List[str] = []
        for bid in sorted(self.blocks.keys()):
            block = self.blocks[bid]
            for stmt in block.stmts:
                rendered = self._stmt_to_source(stmt, unparser)
                if rendered:
                    src_lines.append(rendered)

        python_src = "\n".join(src_lines)
        LOGGER.debug("Executing generated Python source:\n%s", python_src)

        exec_env: Dict[str, Any] = {}
        exec(python_src, exec_env, exec_env)

@dataclass
class CompCtx:
    """Holds per-comprehension/lambda context."""
    target_name: Optional[str]  
    node: ast.AST

class DFLTranslator(ast.NodeVisitor):
    invertComparators: Dict[Type[ast.AST], Type[ast.AST]] = {ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.Lt: ast.GtE,
                                                               ast.LtE: ast.Gt,
                                                               ast.Gt: ast.LtE, ast.GtE: ast.Lt, ast.Is: ast.IsNot,
                                                               ast.IsNot: ast.Is, ast.In: ast.NotIn, ast.NotIn: ast.In}
    def __init__(self, library: str = "pandas"):
        super().__init__()
        self.library = library.lower() if library else library
        self.loop_stack: List[BasicBlock] = []
        self.continue_stack: List[BasicBlock] = []
        self.ifexp_depth: int = 0                   # replaces boolean ifExp
        self.terminated_blocks: Set[int] = set()
        self.finally_stack: List[Dict[str, Any]] = []
        self.temp_counter: int = 0
        self.stmt_expr_visitor = _NullStmtExprVisitor()
        self.as_name: Optional[str] = None
        self.op_table: Dict[int, Any] = {}
        self.symbol_table: Dict[str, Any] = {}

        # New stacks replacing single "registers"
        self.list_comp_stack: List[CompCtx] = []
        self.set_comp_stack: List[CompCtx] = []
        self.dict_comp_stack: List[CompCtx] = []
        self.gen_comp_stack:  List[CompCtx] = []
        self.lambda_stack:    List[CompCtx] = []

        # Track when inside loop bodies to skip DFL translation (dynamic iteration)
        self._inside_loop_body: int = 0

    def build(self, tree: Type[ast.AST]) -> DFLCFG:
        self.cfg = DFLCFG()
        self.cfg.library = self.library
        self.curr_block = self.new_block()
        self.cfg.start = self.curr_block
        self.symbol_table = {}
        self.op_table = {}
        self.as_name = None
        self.stmt_expr_visitor = _NullStmtExprVisitor()
        self.list_comp_stack.clear()
        self.set_comp_stack.clear()
        self.dict_comp_stack.clear()
        self.gen_comp_stack.clear()
        self.lambda_stack.clear()
        self._inside_loop_body = 0

        self.visit(tree)
        self.remove_empty_blocks(self.cfg.start)
        self.cfg.library_alias = self.as_name
        self.cfg.symbol_table = self.symbol_table.copy()  # Copy symbol table for variable renaming
        return self.cfg

    def new_block(self) -> BasicBlock:
        bid: int = next_bid()
        self.cfg.blocks[bid] = BasicBlock(bid)
        return self.cfg.blocks[bid]

    def add_stmt(self, block: BasicBlock, stmt: Type[ast.AST]) -> None:
        block.stmts.append(stmt)

    def add_edge(self, frm_id: int, to_id: int, condition=None) -> BasicBlock:
        if frm_id in self.terminated_blocks:
            # Prevent edges from terminal blocks (e.g. after return)
            return self.cfg.blocks[frm_id]
        self.cfg.blocks[frm_id].next.append(to_id)
        self.cfg.blocks[to_id].prev.append(frm_id)
        self.cfg.edges[(frm_id, to_id)] = condition
        return self.cfg.blocks[to_id]

    def add_loop_block(self) -> BasicBlock:
        if self.curr_block.is_empty() and not self.curr_block.has_next():
            return self.curr_block
        else:
            loop_block = self.new_block()
            self.add_edge(self.curr_block.bid, loop_block.bid)
            return loop_block

    def add_subgraph(self, tree: Type[ast.AST]) -> None:
        sub_cfg = DFLTranslator(self.library).build(ast.Module(body=tree.body))
        if self.as_name:
            sub_cfg.library_alias = self.as_name
        self.cfg.func_calls[tree.name] = sub_cfg

    def add_condition(self, cond1: Optional[Type[ast.AST]], cond2: Optional[Type[ast.AST]]) -> Optional[Type[ast.AST]]:
        if cond1 and cond2:
            return ast.BoolOp(ast.And(), values=[cond1, cond2])
        else:
            return cond1 if cond1 else cond2

    def remove_empty_blocks(self, block: BasicBlock, visited: Set[int] = set()) -> None:
        if block.bid not in visited:
            visited.add(block.bid)
            if block.is_empty():
                for prev_bid in block.prev:
                    prev_block = self.cfg.blocks[prev_bid]
                    for next_bid in block.next:
                        next_block = self.cfg.blocks[next_bid]
                        self.add_edge(prev_bid, next_bid, self.add_condition(self.cfg.edges.get((prev_bid, block.bid)), self.cfg.edges.get((block.bid, next_bid))))
                        self.cfg.edges.pop((block.bid, next_bid), None)
                        next_block.remove_from_prev(block.bid)
                    self.cfg.edges.pop((prev_bid, block.bid), None)
                    prev_block.remove_from_next(block.bid)
                block.prev.clear()
                for next_bid in block.next:
                    self.remove_empty_blocks(self.cfg.blocks[next_bid], visited)
                block.next.clear()

            else:
                for next_bid in block.next:
                    self.remove_empty_blocks(self.cfg.blocks[next_bid], visited)

    def _initialize_stmt_expr_visitor(self, alias: Optional[str]):
        self.as_name = alias
        if self.library == "pandas":
            self.stmt_expr_visitor = PandasStmtExprVisitor(self.as_name)
        elif self.library == "polars":
            self.stmt_expr_visitor = PolarsStmtExprVisitor(self.as_name)
        elif self.library in ("modin", "pd-on-spark"):
            # Modin and pandas-on-spark are pandas-compatible APIs
            self.stmt_expr_visitor = PandasStmtExprVisitor(self.as_name)
        else:
            self.stmt_expr_visitor = _NullStmtExprVisitor()

    def _process_stmt_expr_node(self, node: ast.AST, *, update_symbol_table: bool = False, flush_ops: bool = True) -> bool:
        """Run the stmt/expr visitor and optionally flush translated DFL ops."""
        if not self.stmt_expr_visitor:
            return False
        # Skip DFL translation inside loop bodies (dynamic iteration cannot be statically analyzed)
        if self._inside_loop_body > 0:
            return False
        try:
            if update_symbol_table:
                self.stmt_expr_visitor.update_symbol_table(self.symbol_table)
            self.stmt_expr_visitor.visit(node)
            self.symbol_table = self.stmt_expr_visitor.get_symbol_table()
            self.op_table = self.stmt_expr_visitor.get_op_table()
            emitted = False
            if flush_ops and getattr(self.stmt_expr_visitor, "ops", None):
                while self.stmt_expr_visitor.ops:
                    op = self.stmt_expr_visitor.ops.pop(0)
                    self.add_stmt(self.curr_block, op)
                    emitted = True
                if emitted:
                    LOGGER.debug("op_table: %s", self.op_table)
                    LOGGER.debug("symbol_table: %s", self.symbol_table)
            return emitted
        except TypeError:
            LOGGER.debug("Skipping stmt_expr visitor for node due to unsupported type")
            return False

    def check_import(self, node: ast.AST) -> None:
        node_type = type(node)
        if node_type == ast.Import:
            for alias in node.names:
                module_name = alias.name
                alias_name = alias.asname or alias.name
                if module_name == self.library:
                    self._initialize_stmt_expr_visitor(alias_name)
                elif self.library == "modin" and module_name == "modin.pandas":
                    self._initialize_stmt_expr_visitor(alias_name)
                elif self.library == "pd-on-spark" and module_name == "pyspark.pandas":
                    self._initialize_stmt_expr_visitor(alias_name)
        elif node_type == ast.ImportFrom:
            if node.module:
                module_root = node.module.split(".")[0]
                if module_root == self.library:
                    self._initialize_stmt_expr_visitor(module_root)
                elif self.library == "modin" and node.module.startswith("modin"):
                    for alias in node.names:
                        alias_name = alias.asname or alias.name
                        self._initialize_stmt_expr_visitor(alias_name)
                elif self.library == "pd-on-spark" and node.module == "pyspark.pandas":
                    for alias in node.names:
                        alias_name = alias.asname or alias.name
                        self._initialize_stmt_expr_visitor(alias_name)

    def invert(self, node: Type[ast.AST]) -> Type[ast.AST]:
        if type(node) == ast.Compare:
            if len(node.ops) == 1:
                return ast.Compare(left=node.left, ops=[self.invertComparators[type(node.ops[0])]()], comparators=node.comparators)
            else:
                tmpNode = ast.BoolOp(op=ast.And(), values = [ast.Compare(left=node.left, ops=[node.ops[0]], comparators=[node.comparators[0]])])
                for i in range(0, len(node.ops) - 1):
                    tmpNode.values.append(ast.Compare(left=node.comparators[i], ops=[node.ops[i+1]], comparators=[node.comparators[i+1]]))
                return self.invert(tmpNode)
        elif isinstance(node, ast.BinOp) and type(node.op) in self.invertComparators:
            return ast.BinOp(node.left, self.invertComparators[type(node.op)](), node.right)
        elif type(node) == ast.NameConstant and type(node.value) == bool:
            return ast.NameConstant(value=not node.value)
        elif type(node) == ast.BoolOp:
            return ast.BoolOp(values = [self.invert(x) for x in node.values], op = {ast.And: ast.Or(), ast.Or: ast.And()}.get(type(node.op)))
        elif type(node) == ast.UnaryOp:
            return self.UnaryopInvert(node)
        else:
            return ast.UnaryOp(op=ast.Not(), operand=node)

    def UnaryopInvert(self, node: Type[ast.AST]) -> Type[ast.AST]:
        if type(node.op) == ast.UAdd:
            return ast.UnaryOp(op=ast.USub(),operand = node.operand)
        elif type(node.op) == ast.USub:
            return ast.UnaryOp(op=ast.UAdd(),operand = node.operand)
        elif type(node.op) == ast.Invert:
            return ast.UnaryOp(op=ast.Not(), operand=node)
        else:
            return node.operand

    def combine_conditions(self, node_list: List[Type[ast.AST]]) -> Type[ast.AST]:
        return node_list[0] if len(node_list) == 1 else ast.BoolOp(op=ast.And(), values = node_list)

    def generic_visit(self, node):
        if type(node) in [ast.Import, ast.ImportFrom]:
            self.add_stmt(self.curr_block, node)
            self.check_import(node)
            return
        if type(node) in [ast.FunctionDef, ast.AsyncFunctionDef]:
            self.add_stmt(self.curr_block, node)
            self.add_subgraph(node)
            if self.stmt_expr_visitor:
                self.stmt_expr_visitor.visit_FunctionDef(node)
            return
        if type(node) in [ast.AnnAssign, ast.AugAssign]:
            # Skip adding raw AST inside loop bodies (already part of For/While node)
            if self._inside_loop_body == 0:
                self.add_stmt(self.curr_block, node)
        super().generic_visit(node)

    def get_function_name(self, node: Type[ast.AST]) -> str:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            base = self.get_function_name(node.value)
            return f"{base}.{node.attr}" if base else node.attr
        if isinstance(node, ast.Str):
            return node.s
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Subscript):
            base = getattr(node.value, 'id', None)
            return base or self.get_function_name(node.value)
        if isinstance(node, ast.Call):
            return self.get_function_name(node.func)
        if isinstance(node, ast.Lambda):
            return 'lambda function'
        try:
            return ast.unparse(node)
        except Exception:
            return getattr(node, 'id', None) or node.__class__.__name__

    def populate_body(self, body_list: List[Type[ast.AST]], to_bid: int) -> None:
        for child in body_list:
            self.visit(child)
        if not self.curr_block.next:
            self.add_edge(self.curr_block.bid, to_bid)
    
    # assert type check
    def visit_Assert(self, node):
        # Skip adding raw AST inside loop bodies (already part of For/While node)
        if self._inside_loop_body == 0:
            self.add_stmt(self.curr_block, node)
            # success block
            self.curr_block = self.add_edge(self.curr_block.bid, self.new_block().bid, node.test)
        self.generic_visit(node)

    def visit_Assign(self, node):
        handled_special = False
        # Handle comprehensions/lambda assigned to a single Name
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            tgt = node.targets[0].id
            v = node.value
            if isinstance(v, ast.ListComp):
                handled_special = True
                # Initialize list variable
                self.add_stmt(self.curr_block, ast.Assign(
                    targets=[ast.Name(id=tgt, ctx=ast.Store())],
                    value=ast.List(elts=[], ctx=ast.Load())
                ))
                self.list_comp_stack.append(CompCtx(tgt, v))
                try:
                    self.generic_visit(ast.Module(self._listcomp_stmt_seq(v)))
                finally:
                    self.list_comp_stack.pop()
            elif isinstance(v, ast.SetComp):
                handled_special = True
                self.add_stmt(self.curr_block, ast.Assign(
                    targets=[ast.Name(id=tgt, ctx=ast.Store())],
                    value=ast.Call(func=ast.Name(id='set', ctx=ast.Load()), args=[], keywords=[])
                ))
                self.set_comp_stack.append(CompCtx(tgt, v))
                try:
                    self.generic_visit(ast.Module(self._setcomp_stmt_seq(v)))
                finally:
                    self.set_comp_stack.pop()
            elif isinstance(v, ast.DictComp):
                handled_special = True
                self.add_stmt(self.curr_block, ast.Assign(
                    targets=[ast.Name(id=tgt, ctx=ast.Store())],
                    value=ast.Dict(keys=[], values=[])
                ))
                self.dict_comp_stack.append(CompCtx(tgt, v))
                try:
                    self.generic_visit(ast.Module(self._dictcomp_stmt_seq(v)))
                finally:
                    self.dict_comp_stack.pop()
            elif isinstance(v, ast.GeneratorExp):
                handled_special = True
                # Keep original approach: assign to a synthetic generator function
                self.add_stmt(self.curr_block, ast.Assign(
                    targets=[ast.Name(id=tgt, ctx=ast.Store())],
                    value=ast.Call(func=ast.Name(id='__' + tgt + 'Generator__', ctx=ast.Load()), args=[], keywords=[])
                ))
                self.gen_comp_stack.append(CompCtx(tgt, v))
                try:
                    self._emit_genfunc_from_genexp()
                finally:
                    self.gen_comp_stack.pop()
            elif isinstance(v, ast.Lambda):
                handled_special = True
                self.lambda_stack.append(CompCtx(tgt, v))
                try:
                    self._emit_lambda_as_function()
                finally:
                    self.lambda_stack.pop()

        if not handled_special:
            translated = self._process_stmt_expr_node(node)
            # Skip adding raw AST inside loop bodies (already part of For/While node)
            if not translated and self._inside_loop_body == 0:
                self.add_stmt(self.curr_block, node)
        self.generic_visit(node)

    def visit_Delete(self, node):
        if not self._process_stmt_expr_node(node):
            # Skip adding raw AST inside loop bodies (already part of For/While node)
            if self._inside_loop_body == 0:
                self.add_stmt(self.curr_block, node)
        self.generic_visit(node)

    def visit_Await(self, node):
        afterawait_block = self.new_block()
        self.add_edge(self.curr_block.bid, afterawait_block.bid)
        self.generic_visit(node)
        self.curr_block = afterawait_block

    def visit_Break(self, node):
        assert len(self.loop_stack), "Found break not inside loop"
        self.add_edge(self.curr_block.bid, self.loop_stack[-1].bid, ast.Break())

    def visit_Call(self, node):
        if type(node.func) == ast.Lambda:
            # Anonymous lambda used inline
            self.lambda_stack.append(CompCtx('Anonymous Function', node.func))
            try:
                self._emit_lambda_as_function()
            finally:
                self.lambda_stack.pop()
            self.generic_visit(node)
        else:
            self.curr_block.calls.append(self.get_function_name(node.func))

    def visit_Continue(self, node):
        assert len(self.continue_stack), "Found continue not inside loop"
        self.add_edge(self.curr_block.bid, self.continue_stack[-1].bid, ast.Continue())

    # -----------------------------
    # DictComp (stack-based version)
    # -----------------------------
    def _dictcomp_stmt_seq(self, node: ast.DictComp) -> List[Type[ast.AST]]:
        """Expand a DictComp using the current stack context."""
        ctx = self.dict_comp_stack[-1]
        # Preserve evaluation side-effects
        self.generic_visit(node.key)
        self.generic_visit(node.value)
        if ctx.target_name:
            leaf: List[Type[ast.AST]] = [ast.Assign(
                targets=[ast.Subscript(
                    value=ast.Name(id=ctx.target_name, ctx=ast.Load()),
                    slice=ast.Index(value=node.key), ctx=ast.Store()
                )],
                value=node.value
            )]
        else:
            leaf = [ast.Expr(value=node.value)]
        return self.build_comprehension_loops(node.generators, leaf)

    def visit_DictComp(self, node):
        # Only executed when a bare DictComp appears as an expression.
        # Mirror prior behavior: attempt expansion; otherwise noop.
        try:
            # Treat as expression-only: no target_name
            self.dict_comp_stack.append(CompCtx(None, node))
            try:
                self.generic_visit(ast.Module(self._dictcomp_stmt_seq(node)))
            finally:
                self.dict_comp_stack.pop()
        except Exception:
            LOGGER.debug("DictComp expansion failed", exc_info=True)

    def visit_Expr(self, node):
        v = node.value
        if isinstance(v, ast.ListComp):
            self.list_comp_stack.append(CompCtx(None, v))
            try:
                self.generic_visit(ast.Module(self._listcomp_stmt_seq(v)))
            finally:
                self.list_comp_stack.pop()
        elif isinstance(v, ast.Lambda):
            self.lambda_stack.append(CompCtx('Anonymous Function', v))
            try:
                self._emit_lambda_as_function()
            finally:
                self.lambda_stack.pop()
        else:
            translated = self._process_stmt_expr_node(node, update_symbol_table=True, flush_ops=True)
            # Skip adding raw AST inside loop bodies (already part of For/While node)
            if not translated and self._inside_loop_body == 0:
                self.add_stmt(self.curr_block, node)
        self.generic_visit(node)

    # -----------------
    # For / While / If
    # -----------------
    def visit_For(self, node):
        loop_guard = self.add_loop_block()
        self.curr_block = loop_guard
        self.add_stmt(self.curr_block, node)
        # New block for the body of the for-loop.
        for_block = self.add_edge(self.curr_block.bid, self.new_block().bid)
        if not node.orelse:
            afterfor_block = self.add_edge(self.curr_block.bid, self.new_block().bid)
            orelse_block = None
        else:
            afterfor_block = self.new_block()
            orelse_block = self.add_edge(self.curr_block.bid, self.new_block().bid, ast.Name(id='else', ctx=ast.Load()))

        self.loop_stack.append(afterfor_block)
        self.continue_stack.append(loop_guard)
        self.curr_block = for_block

        # Skip DFL translation for loop body (dynamic iteration cannot be statically analyzed)
        self._inside_loop_body += 1
        self.populate_body(node.body, loop_guard.bid)
        self._inside_loop_body -= 1

        if orelse_block:
            self.curr_block = orelse_block
            for child in node.orelse:
                self.visit(child)
            self.add_edge(orelse_block.bid, afterfor_block.bid)

        self.curr_block = afterfor_block
        self.continue_stack.pop()
        self.loop_stack.pop()

    # ----------------------------
    # GeneratorExp (stack version)
    # ----------------------------
    def _emit_genfunc_from_genexp(self) -> None:
        """Create a synthetic generator function from the top-of-stack genexp."""
        ctx = self.gen_comp_stack[-1]
        gen: ast.GeneratorExp = ctx.node  # type: ignore
        # yield True if elt evaluates True (keeps parity with your earlier pattern)
        inner_body: List[Type[ast.AST]] = [ast.If(test=gen.elt, body=[ast.Expr(value=ast.Yield(value=gen.elt))], orelse=[])]
        loop_nodes = self.build_comprehension_loops(gen.generators, inner_body)
        func = ast.FunctionDef(
            name='__' + ctx.target_name + 'Generator__',
            args=ast.arguments(args=[], vararg=None, kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[]),
            body=loop_nodes,
            decorator_list=[], returns=None
        )
        self.generic_visit(func)

    def visit_GeneratorExp(self, node):
        # Bare generator expression in an expression position:
        self.gen_comp_stack.append(CompCtx(None, node))
        try:
            # Emit a lightweight generator-producing function for parity
            name = '__genexp_' + self._new_temp('g')
            func = ast.FunctionDef(
                name=name,
                args=ast.arguments(args=[], vararg=None, kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[]),
                body=self.build_comprehension_loops(
                    node.generators, [ast.Expr(value=ast.Yield(value=node.elt))]
                ),
                decorator_list=[], returns=None
            )
            self.generic_visit(func)
        finally:
            self.gen_comp_stack.pop()

    def visit_If(self, node):
        # Try to process through stmt_expr_visitor to create BranchOperator
        if self.stmt_expr_visitor:
            result = self.stmt_expr_visitor.visit_If(node)
            if result is not None:
                # BranchOperator was created - add it to the block
                # The BranchOperator already contains all branch operations,
                # so we don't need to process the body/orelse again
                self.add_stmt(self.curr_block, result)
                # Just create the after-if block for control flow continuation
                afterif_block = self.new_block()
                self.add_edge(self.curr_block.bid, afterif_block.bid)
                self.curr_block = afterif_block
                return

        # Fallback: add raw if statement
        # Skip adding raw AST inside loop bodies (already part of For/While node)
        if self._inside_loop_body == 0:
            self.add_stmt(self.curr_block, node)

        afterif_block = self.new_block()
        if_block = self.add_edge(self.curr_block.bid, self.new_block().bid, node.test)

        if node.orelse:
            self.curr_block = self.add_edge(self.curr_block.bid, self.new_block().bid, self.invert(node.test))
            self.populate_body(node.orelse, afterif_block.bid)
        else:
            self.add_edge(self.curr_block.bid, afterif_block.bid, self.invert(node.test))

        self.curr_block = if_block
        self.populate_body(node.body, afterif_block.bid)

        self.curr_block = afterif_block

    # ------------------
    # IfExp (depth-based)
    # ------------------
    def visit_IfExp_Rec(self, node: Type[ast.AST]) -> List[Type[ast.AST]]:
        return [ast.If(
            test=node.test,
            body=[ast.Return(value=node.body)],
            orelse=self.visit_IfExp_Rec(node.orelse) if isinstance(node.orelse, ast.IfExp) else [ast.Return(value=node.orelse)]
        )]

    def visit_IfExp(self, node):
        if self.ifexp_depth > 0:
            self.generic_visit(ast.Module(self.visit_IfExp_Rec(node)))

    # --------------
    # Lambda (stack)
    # --------------
    def _emit_lambda_as_function(self):
        ctx = self.lambda_stack[-1]
        lam: ast.Lambda = ctx.node  # type: ignore
        fn = ast.FunctionDef(
            name=ctx.target_name or 'Anonymous Function',
            args=lam.args,
            body=[ast.Return(value=lam.body)],
            decorator_list=[],
            returns=None
        )
        self.add_subgraph(fn)

    # --------------------
    # ListComp (stack ver)
    # --------------------
    def _listcomp_inner_body(self, node: ast.ListComp) -> List[Type[ast.AST]]:
        ctx = self.list_comp_stack[-1]
        # visit elt for side effects (parity with original)
        self.generic_visit(node.elt)
        if ctx.target_name:
            return [ast.Expr(value=ast.Call(
                func=ast.Attribute(value=ast.Name(id=ctx.target_name, ctx=ast.Load()), attr='append', ctx=ast.Load()),
                args=[node.elt], keywords=[]
            ))]
        else:
            return [ast.Expr(value=node.elt)]

    def _listcomp_stmt_seq(self, node: ast.ListComp) -> List[Type[ast.AST]]:
        return self.build_comprehension_loops(node.generators, self._listcomp_inner_body(node))

    def visit_ListComp(self, node):
        # Bare expression list-comp
        self.list_comp_stack.append(CompCtx(None, node))
        try:
            self.generic_visit(ast.Module(self._listcomp_stmt_seq(node)))
        finally:
            self.list_comp_stack.pop()

    # -------------------
    # SetComp (stack ver)
    # -------------------
    def _setcomp_inner_body(self, node: ast.SetComp) -> List[Type[ast.AST]]:
        ctx = self.set_comp_stack[-1]
        self.generic_visit(node.elt)
        if ctx.target_name:
            return [ast.Expr(value=ast.Call(
                func=ast.Attribute(value=ast.Name(id=ctx.target_name, ctx=ast.Load()), attr='add', ctx=ast.Load()),
                args=[node.elt], keywords=[]
            ))]
        else:
            return [ast.Expr(value=node.elt)]

    def _setcomp_stmt_seq(self, node: ast.SetComp) -> List[Type[ast.AST]]:
        return self.build_comprehension_loops(node.generators, self._setcomp_inner_body(node))

    def visit_SetComp(self, node):
        self.set_comp_stack.append(CompCtx(None, node))
        try:
            self.generic_visit(ast.Module(self._setcomp_stmt_seq(node)))
        finally:
            self.set_comp_stack.pop()

    def visit_Pass(self, node):
        # Skip adding raw AST inside loop bodies (already part of For/While node)
        if self._inside_loop_body == 0:
            self.add_stmt(self.curr_block, node)

    def visit_Raise(self, node):
        # Skip adding raw AST inside loop bodies (already part of For/While node)
        if self._inside_loop_body == 0:
            self.add_stmt(self.curr_block, node)
            self.curr_block = self.new_block()

    # ----------------------
    # Return (IfExp handling)
    # ----------------------
    def visit_Return(self, node):
        value = node.value
        if isinstance(value, ast.IfExp):
            self.ifexp_depth += 1
            try:
                self.generic_visit(node)
            finally:
                self.ifexp_depth -= 1
            return

        if self.is_any_generator_call(value):
            self.expand_any_return(value)
            return

        value = self.normalize_return_value(value) if value else None

        return_block = self.new_block()
        self.add_stmt(return_block, ast.Return(value=value))
        self.terminated_blocks.add(return_block.bid)

        if self.finally_stack:
            next_target = return_block.bid
            for frame in self.finally_stack:
                frame['pending_targets'].add(next_target)
                next_target = frame['after_try']
            self.add_edge(self.curr_block.bid, next_target)
        else:
            self.add_edge(self.curr_block.bid, return_block.bid)

        self.curr_block = self.new_block()

    def visit_Match(self, node: ast.Match):
        temp_name = self._new_temp('match_subject')
        assign = ast.Assign(targets=[ast.Name(id=temp_name, ctx=ast.Store())], value=node.subject)
        self.add_stmt(self.curr_block, assign)

        cases = []
        for case in node.cases:
            cond, bindings = self.build_match_case(case.pattern, ast.Name(id=temp_name, ctx=ast.Load()))
            cond = cond if cond else ast.Constant(True)
            guard_expr = copy.deepcopy(case.guard) if case.guard else None
            cases.append((cond, bindings, guard_expr, case.body))

        if not cases:
            return

        root = self.build_match_chain_node(cases, 0)
        if root:
            self.visit(root)

    def _new_temp(self, prefix: str) -> str:
        self.temp_counter += 1
        return f'__{prefix}_{self.temp_counter}'

    def normalize_return_value(self, value: Optional[Type[ast.AST]]) -> Optional[Type[ast.AST]]:
        if isinstance(value, ast.ListComp):
            temp_name = self._new_temp('listcomp')
            assign_node = ast.Assign(targets=[ast.Name(id=temp_name, ctx=ast.Store())], value=value)
            self.visit(assign_node)
            return ast.Name(id=temp_name, ctx=ast.Load())
        return value

    def is_any_generator_call(self, value: Optional[Type[ast.AST]]) -> bool:
        return (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == 'any'
            and len(value.args) == 1
            and isinstance(value.args[0], ast.GeneratorExp)
        )

    def expand_any_return(self, call: ast.Call) -> None:
        gen: ast.GeneratorExp = call.args[0]

        true_return = ast.Return(value=ast.Constant(True))
        false_return = ast.Return(value=ast.Constant(False))

        inner_body: List[Type[ast.AST]] = [ast.If(test=gen.elt, body=[true_return], orelse=[])]
        loop_nodes = self.build_comprehension_loops(gen.generators, inner_body)

        for node in loop_nodes:
            self.visit(node)

        self.visit(false_return)

    def build_match_case(self, pattern: ast.pattern, subject_expr: ast.expr) -> Tuple[Optional[ast.expr], List[ast.stmt]]:
        cond, bindings = self.pattern_condition(pattern, subject_expr)
        return cond, bindings

    def build_match_chain_node(self, cases: List[Tuple[ast.expr, List[ast.stmt], Optional[ast.expr], List[ast.stmt]]], idx: int) -> Optional[ast.If]:
        if idx >= len(cases):
            return None
        cond, bindings, guard_expr, body = cases[idx]
        next_node = self.build_match_chain_node(cases, idx + 1)

        def clone_next():
            return copy.deepcopy(next_node) if next_node else None

        guard_next = clone_next()
        guard_list = [guard_next] if guard_next else []
        outer_next = clone_next()
        outer_list = [outer_next] if outer_next else []

        if guard_expr:
            guard_if = ast.If(test=guard_expr, body=body, orelse=guard_list)
            case_body = bindings + [guard_if]
        else:
            case_body = bindings + body

        return ast.If(test=cond, body=case_body, orelse=outer_list)

    def pattern_condition(self, pattern: ast.pattern, subject_expr: ast.expr) -> Tuple[Optional[ast.expr], List[ast.stmt]]:
        if isinstance(pattern, ast.MatchValue):
            return ast.Compare(left=copy.deepcopy(subject_expr), ops=[ast.Eq()], comparators=[copy.deepcopy(pattern.value)]), []
        if isinstance(pattern, ast.MatchSingleton):
            return ast.Compare(left=copy.deepcopy(subject_expr), ops=[ast.Is()], comparators=[ast.Constant(value=pattern.value)]), []
        if isinstance(pattern, ast.MatchAs):
            cond = None
            bindings: List[ast.stmt] = []
            if pattern.pattern:
                cond, bindings = self.pattern_condition(pattern.pattern, subject_expr)
            name = pattern.name
            if name and name != '_':
                bindings.append(ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=copy.deepcopy(subject_expr)))
            return cond, bindings
        if isinstance(pattern, ast.MatchSequence):
            length_check = ast.Compare(
                left=ast.Call(func=ast.Name(id='len', ctx=ast.Load()), args=[copy.deepcopy(subject_expr)], keywords=[]),
                ops=[ast.Eq()],
                comparators=[ast.Constant(value=len(pattern.patterns))]
            )
            cond = length_check
            bindings: List[ast.stmt] = []
            for idx, subpattern in enumerate(pattern.patterns):
                element_expr = ast.Subscript(value=copy.deepcopy(subject_expr), slice=ast.Constant(value=idx), ctx=ast.Load())
                sub_cond, sub_bindings = self.pattern_condition(subpattern, element_expr)
                cond = self.add_condition(cond, sub_cond)
                bindings.extend(sub_bindings)
            return cond, bindings
        # Fallback wildcard
        return None, []

    def visit_Try(self, node):
        loop_guard = self.add_loop_block()
        self.curr_block = loop_guard
        self.add_stmt(loop_guard, ast.Try(body=[], handlers=[], orelse=[], finalbody=[]))

        after_try_block = self.new_block()
        self.add_stmt(after_try_block, ast.Name(id='handle errors', ctx=ast.Load()))
        frame = None
        if node.finalbody:
            frame = {'after_try': after_try_block.bid, 'pending_targets': set()}
            self.finally_stack.append(frame)

        self.populate_body(node.body, after_try_block.bid)

        self.curr_block = after_try_block

        if node.handlers:
            for handler in node.handlers:
                before_handler_block = self.new_block()
                self.curr_block = before_handler_block
                self.add_edge(after_try_block.bid, before_handler_block.bid, handler.type if handler.type else ast.Name(id='Error', ctx=ast.Load()))

                after_handler_block = self.new_block()
                self.add_stmt(after_handler_block, ast.Name(id='end except', ctx=ast.Load()))
                self.populate_body(handler.body, after_handler_block.bid)
                self.add_edge(after_handler_block.bid, after_try_block.bid)

        if node.orelse:
            before_else_block = self.new_block()
            self.curr_block = before_else_block
            self.add_edge(after_try_block.bid, before_else_block.bid, ast.Name(id='No Error', ctx=ast.Load()))

            after_else_block = self.new_block()
            self.add_stmt(after_else_block, ast.Name(id='end no error', ctx=ast.Load()))
            self.populate_body(node.orelse, after_else_block.bid)
            self.add_edge(after_else_block.bid, after_try_block.bid)

        finally_block = self.new_block()
        self.curr_block = finally_block

        if node.finalbody:
            active_frame = self.finally_stack.pop()
            self.add_edge(after_try_block.bid, finally_block.bid, ast.Name(id='Finally', ctx=ast.Load()))
            after_finally_block = self.new_block()
            self.populate_body(node.finalbody, after_finally_block.bid)
            for target_bid in active_frame['pending_targets']:
                self.add_edge(after_finally_block.bid, target_bid)
            self.curr_block = after_finally_block
        else:
            self.add_edge(after_try_block.bid, finally_block.bid)

    def visit_While(self, node):
        loop_guard = self.add_loop_block()
        self.curr_block = loop_guard
        self.add_stmt(loop_guard, node)
        # New block for the case where the test in the while is False.
        afterwhile_block = self.new_block()
        self.loop_stack.append(afterwhile_block)
        self.continue_stack.append(loop_guard)
        inverted_test = self.invert(node.test)

        if not node.orelse:
            if not (isinstance(inverted_test, ast.NameConstant) and inverted_test.value == False):
                self.add_edge(self.curr_block.bid, afterwhile_block.bid, inverted_test)
            self.curr_block = self.add_edge(self.curr_block.bid, self.new_block().bid, node.test)
            # Skip DFL translation for loop body (dynamic iteration cannot be statically analyzed)
            self._inside_loop_body += 1
            self.populate_body(node.body, loop_guard.bid)
            self._inside_loop_body -= 1
        else:
            orelse_block = self.new_block()
            if not (isinstance(inverted_test, ast.NameConstant) and inverted_test.value == False):
                self.add_edge(self.curr_block.bid, orelse_block.bid, inverted_test)
            self.curr_block = self.add_edge(self.curr_block.bid, self.new_block().bid, node.test)
            # Skip DFL translation for loop body (dynamic iteration cannot be statically analyzed)
            self._inside_loop_body += 1
            self.populate_body(node.body, loop_guard.bid)
            self._inside_loop_body -= 1
            self.curr_block = orelse_block
            for child in node.orelse:
                self.visit(child)
            self.add_edge(orelse_block.bid, afterwhile_block.bid)

        self.curr_block = afterwhile_block
        self.loop_stack.pop()
        self.continue_stack.pop()

    def visit_Yield(self, node):
        self.curr_block = self.add_edge(self.curr_block.bid, self.new_block().bid)

    # ------------------------
    # Helpers you already had
    # ------------------------
    def build_comprehension_loops(self, generators: List[Type[ast.comprehension]], inner_body: List[Type[ast.AST]]) -> List[Type[ast.AST]]:
        body = inner_body
        for gen in reversed(generators):
            if gen.ifs:
                body = [ast.If(test=self.combine_conditions(gen.ifs), body=body, orelse=[])]
            body = [ast.For(target=gen.target, iter=gen.iter, body=body, orelse=[])]
        return body
