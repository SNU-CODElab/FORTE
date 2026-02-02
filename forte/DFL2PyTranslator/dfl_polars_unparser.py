import ast
from typing import Optional

from IR.DFL import (
    AttributeOperator,
    BranchOperator,
    DFLConstant,
    DFLNode,
    SELECT_BY_EXPRESSION,
    SelectOperator,
    TYPE_BOOL,
    TYPE_FLOAT,
    TYPE_INT,
    TYPE_LIST,
    TYPE_STRING,
    UpdateOperator,
)

from DFL2PyTranslator.dfl_pandas_unparser import DFLPandasUnParser


class DFLPolarsUnParser(DFLPandasUnParser):
    """Polars-specific unparser that renders expressions and aggregations idiomatically."""
    _REVERSED_BINOPS = {
        "radd": "+",
        "rsub": "-",
        "rmul": "*",
        "rdiv": "/",
        "rfloordiv": "//",
        "rmod": "%",
        "rpow": "**",
    }
    _FORWARD_BINOPS = {
        "add": "+",
        "sub": "-",
        "mul": "*",
        "div": "/",
        "floordiv": "//",
        "mod": "%",
        "pow": "**",
        "eq": "==",
        "ne": "!=",
        "lt": "<",
        "le": "<=",
        "gt": ">",
        "ge": ">=",
    }

    def _select_expression_to_str(self, node) -> Optional[str]:
        if (
            isinstance(node, SelectOperator)
            and getattr(node, "by", None) == SELECT_BY_EXPRESSION
            and getattr(node, "api_name", None) == "col"
            and getattr(node, "caller", None) in (None,)
        ):
            predicate = getattr(node, "predicate", None)
            if isinstance(predicate, DFLConstant) and predicate._type == TYPE_STRING:
                return predicate._value
        return None

    def _make_expression_constant(self, expr: str) -> DFLConstant:
        const = DFLConstant(TYPE_STRING, expr)
        setattr(const, "_is_expression", True)
        return const

    def visit_ReadOperator(self, node):
        self.write(f"df_{node.get_op_id()}=")
        self.write(f"{node.caller}.{node.api_name}(")
        if isinstance(node.path, DFLConstant):
            self.visit_DFLConstant(node.path)
        elif isinstance(node.path, ast.JoinedStr):
            self.visit_JoinedStr(node.path)
        if node.used_columns:
            # Polars uses `columns` instead of Pandas' `usecols`.
            if isinstance(node.used_columns, DFLConstant):
                if getattr(node.used_columns, "_type", None) == TYPE_STRING and getattr(
                    node.used_columns, "_value", None
                ) == "all":
                    pass
                else:
                    self.write(", columns=")
                    self.visit_DFLConstant(node.used_columns)
            else:
                if node.used_columns == "all":
                    pass
                else:
                    self.write(", columns=")
                    # Fallback for plain Python containers/strings
                    self.write(str(node.used_columns))
        if node.keyword_args:
            self._write_keyword_args(node.keyword_args)
        self.write(")")

    def visit_SelectOperator(self, node):
        expr = self._select_expression_to_str(node)
        if expr is not None:
            self.write(f"df_{node.get_op_id()}=")
            self.write(expr)
            return
        if node.api_name == "unique":
            self.write(f"df_{node.get_op_id()}=")
            if node.caller is None:
                expr = self._select_expression_to_str(node)
                if expr:
                    self.write(expr)
                else:
                    self.write(f"{self.library}.unique()")
            else:
                self.write(f"df_{node.caller}.unique(")
                subset_rendered = None
                if getattr(node, "columns", None):
                    subset_rendered = self._render_polars_operand(node.columns)
                    if subset_rendered is not None:
                        self.write(f"subset={subset_rendered}")
                if node.keyword_args:
                    self._write_keyword_args(node.keyword_args)
                self.write(")")
            return
        if node.api_name == "filter":
            predicate_operand = getattr(node, "_predicate_operand", None)
            if predicate_operand is not None:
                predicate = self._render_polars_operand(predicate_operand)
            else:
                predicate = self._render_polars_predicate(node.predicate)
            if predicate is None:
                return super().visit_SelectOperator(node)
            self.write(f"df_{node.get_op_id()}=")
            self.write(f"df_{node.caller}.filter(")
            self.write(predicate)
            self.write(")")
            return
        if node.api_name == "select":
            column_exprs = self._extract_select_columns(node.columns)
            self.write(f"df_{node.get_op_id()}=")
            self.write(f"df_{node.caller}.select(")
            for idx, col_expr in enumerate(column_exprs):
                if idx:
                    self.write(",")
                self.write(col_expr)
            if node.keyword_args:
                if column_exprs:
                    self.write(",")
                self._write_keyword_args(node.keyword_args)
            self.write(")")
            return
        return super().visit_SelectOperator(node)

    def visit_GroupByOperator(self, node):
        """Preserve the original Polars API name (e.g., group_by) when unparsing."""
        if node.api_name not in {"groupby", "group_by"}:
            return super().visit_GroupByOperator(node)

        api_name = node.api_name
        self.write(f"df_{node.get_op_id()}=")
        self.write(f"df_{node.caller}")
        self.write(f".{api_name}(")
        if node.groupby and isinstance(node.groupby, DFLConstant):
            self.visit_DFLConstant(node.groupby)
        if node.keyword_args:
            self._write_keyword_args(node.keyword_args)
        self.write(")")

    def visit_AggregateOperator(self, node):
        if node.api_name not in {"agg", "aggregate"}:
            return super().visit_AggregateOperator(node)

        expressions = []
        for entry in node.func_on_as or []:
            func, on, as_name = entry
            expr = self._build_polars_agg_expression(func, on, as_name)
            if expr is None:
                return super().visit_AggregateOperator(node)
            expressions.append(expr)

        self.write(f"df_{node.get_op_id()}=")
        self.write(f"df_{node.caller}")
        self.write(f".{node.api_name}(")

        for idx, expr in enumerate(expressions):
            if idx:
                self.write(",")
            self.write(expr)

        if node.keyword_args:
            self._write_keyword_args(node.keyword_args)

        self.write(")")

    def visit_AttributeOperator(self, node):
        expr = getattr(node, "_expression", None)
        caller = getattr(node, "caller", None)
        if caller is not None:
            self.write(f"df_{node.get_op_id()}=")
            self.write(f"df_{caller}.{node.api_name}()")
            return
        if expr:
            self.write(f"df_{node.get_op_id()}={expr}")
            return
        return super().visit_AttributeOperator(node)

    def visit_BranchOperator(self, node):
        expr = getattr(node, "_expression", None)
        has_node_operand = any(
            isinstance(operand, DFLNode) for operand in (node.predicate, node.true_branch, node.false_branch)
        )
        if expr and not has_node_operand:
            self.write(f"df_{node.get_op_id()}={expr}")
            return

        def _branch_operand(value):
            if isinstance(value, DFLNode):
                return f"df_{value.get_op_id()}"
            return self._render_polars_operand(value)

        predicate = _branch_operand(node.predicate)
        true_branch = _branch_operand(node.true_branch)
        false_branch = _branch_operand(node.false_branch)
        self.write(f"df_{node.get_op_id()}=")
        self.write(f"{self.library}.when({predicate}).then({true_branch}).otherwise({false_branch})")

    def visit_JoinOperator(self, node):
        if node.api_name == "concat":
            self.write(f"df_{node.get_op_id()}=")
            self.write(f"{self.library}.concat(")
            if isinstance(node.right, DFLConstant) and node.right._type == TYPE_LIST:
                self.write("[")
                for idx, val in enumerate(node.right._value):
                    if idx:
                        self.write(",")
                    if isinstance(val, DFLConstant):
                        self.visit_DFLConstant(val)
                    else:
                        self.write(f"df_{val}")
                self.write("]")
            else:
                self.write(node.right)
            if node.keyword_args:
                filtered = [kw for kw in node.keyword_args if getattr(kw, "arg", None) != "axis"]
                if filtered:
                    self._write_keyword_args(filtered)
            self.write(")")
            return
        return super().visit_JoinOperator(node)
    
    def visit_SortOperator(self, node):
        self.write(f"df_{node.get_op_id()}=")
        self.write(f"df_{node.caller}.sort(")
        wrote_arg = False
        if node.sort_by is not None:
            self.write("by=")
            self._write_sort_value(node.sort_by)
            wrote_arg = True
        if node.order is not None:
            if wrote_arg:
                self.write(",")
            self.write("descending=")
            self._write_sort_value(node.order)
            wrote_arg = True
        if node.keyword_args:
            if wrote_arg:
                self.write(",")
            self._write_keyword_args(node.keyword_args)
        self.write(")")

    def _render_polars_predicate(self, predicate: Optional[object]) -> Optional[str]:
        if predicate is None:
            return None
        if isinstance(predicate, DFLNode):
            return f"df_{predicate.get_op_id()}"
        if isinstance(predicate, DFLConstant):
            if predicate._type == TYPE_STRING:
                return predicate._value
            return str(predicate._value)
        return str(predicate)

    def visit_DFLConstant(self, constant):
        if getattr(constant, "_is_expression", False):
            self.write(constant._value)
            return
        super().visit_DFLConstant(constant)

    def _constant_to_string(self, constant: DFLConstant) -> str:
        if constant._type == TYPE_STRING:
            if getattr(constant, "_is_expression", False):
                return constant._value
            # Check if value looks like Polars code (not a plain string literal)
            val = constant._value
            if isinstance(val, str) and (val.startswith("pl.") or val.startswith("df_")):
                return val
            return f"\"{constant._value}\""
        if constant._type in {TYPE_INT, TYPE_FLOAT, TYPE_BOOL}:
            return str(constant._value)
        if constant._type == TYPE_LIST:
            items = []
            for val in constant._value:
                if isinstance(val, DFLConstant):
                    items.append(self._constant_to_string(val))
                else:
                    items.append(str(val))
            return "[" + ",".join(items) + "]"
        return str(constant._value)

    def _render_polars_operand(self, value) -> str:
        if value is None:
            return "None"
        if isinstance(value, DFLConstant):
            return self._constant_to_string(value)
        if isinstance(value, SelectOperator):
            if value.api_name == "col":
                return f"df_{value.get_op_id()}"
            expr = self._select_expression_to_str(value)
            if expr is not None:
                return expr
        if isinstance(value, DFLNode):
            return f"df_{value.get_op_id()}"
        if isinstance(value, ast.AST):
            return ast.unparse(value)
        if isinstance(value, str):
            return f"\"{value}\""
        if isinstance(value, (int, float, bool)):
            return str(value)
        return str(value)

    def _write_sort_value(self, value):
        if isinstance(value, DFLConstant):
            self.write(self._constant_to_string(value))
        elif isinstance(value, list):
            self.write("[")
            for idx, item in enumerate(value):
                if idx:
                    self.write(",")
                self._write_sort_value(item)
            self.write("]")
        else:
            self.write(str(value))

    def _extract_with_columns_names(self, col_name, expected_len):
        names = []
        if isinstance(col_name, DFLConstant):
            if col_name._type == TYPE_LIST:
                names = list(col_name._value)
            else:
                names = [col_name]
        elif isinstance(col_name, list):
            names = col_name
        elif col_name is not None:
            names = [col_name]
        while len(names) < expected_len:
            names.append(None)
        return names

    def _extract_select_columns(self, columns):
        if columns is None:
            return []
        if isinstance(columns, DFLConstant):
            if columns._type == TYPE_LIST:
                items = columns._value
            else:
                items = [columns]
        elif isinstance(columns, list):
            items = columns
        else:
            items = [columns]
        rendered = []
        for item in items:
            rendered.append(self._render_polars_operand(item))
        return rendered

    def _format_alias_value(self, alias):
        if alias is None:
            return None
        if isinstance(alias, DFLConstant):
            return self._constant_to_string(alias)
        if isinstance(alias, str):
            return f"\"{alias}\""
        if isinstance(alias, (int, float, bool)):
            return str(alias)
        return str(alias)

    def visit_InsertOperator(self, node):
        if node.api_name != "with_columns":
            return super().visit_InsertOperator(node)

        if node.insert is None:
            insert_values = []
        elif isinstance(node.insert, list):
            insert_values = node.insert
        else:
            insert_values = [node.insert]
        column_names = self._extract_with_columns_names(node.col_name, len(insert_values))

        self.write(f"df_{node.get_op_id()}=")
        self.write(f"df_{node.caller}.with_columns(")

        for idx, value in enumerate(insert_values):
            if idx:
                self.write(",")
            expr_str = self._render_polars_operand(value)
            alias = column_names[idx] if idx < len(column_names) else None
            alias_str = self._format_alias_value(alias)
            if alias_str:
                self.write(f"{expr_str}.alias({alias_str})")
            else:
                self.write(expr_str)

        if node.keyword_args:
            if insert_values:
                self.write(",")
            self._write_keyword_args(node.keyword_args)

        self.write(")")
    
    def visit_UpdateOperator(self, node):
        replacements = {}
        try:
            for attr in ("left", "right", "update"):
                value = getattr(node, attr, None)
                if isinstance(value, SelectOperator):
                    expr = self._select_expression_to_str(value)
                    if expr is not None:
                        replacements[attr] = value
                        setattr(node, attr, self._make_expression_constant(expr))
                elif isinstance(value, list):
                    new_values = []
                    replaced = False
                    for item in value:
                        if isinstance(item, SelectOperator):
                            expr = self._select_expression_to_str(item)
                            if expr is not None:
                                new_values.append(self._make_expression_constant(expr))
                                replaced = True
                            else:
                                new_values.append(item)
                        else:
                            new_values.append(item)
                    if replaced:
                        replacements[attr] = value
                        setattr(node, attr, new_values)
            if node.api_name == "rename":
                self._emit_polars_rename(node)
                return
            if node.api_name == "is_between":
                self._emit_is_between(node)
                return
            if node.api_name in self._REVERSED_BINOPS:
                self._emit_reversed_binop(node)
                return
            if node.api_name in self._FORWARD_BINOPS:
                self._emit_forward_binop(node)
                return
            super().visit_UpdateOperator(node)
        finally:
            for attr, original in replacements.items():
                setattr(node, attr, original)
    
    def _render_update_operand(self, value):
        if value is None:
            return "None"
        if isinstance(value, SelectOperator):
            expr = self._select_expression_to_str(value)
            if expr is not None:
                return expr
        if isinstance(value, DFLNode):
            return f"df_{value.get_op_id()}"
        if isinstance(value, DFLConstant):
            return self._constant_to_string(value)
        if isinstance(value, ast.AST):
            return ast.unparse(value)
        if isinstance(value, int):
            return f"df_{value}"
        if isinstance(value, str):
            return f"\"{value}\""
        return str(value)

    def _emit_reversed_binop(self, node):
        op_symbol = self._REVERSED_BINOPS[node.api_name]
        left_expr = self._render_update_operand(getattr(node, "left", None))
        right_value = getattr(node, "right", None)
        if isinstance(right_value, list) and len(right_value) == 1:
            right_value = right_value[0]
        right_expr = self._render_update_operand(right_value)
        self.write(f"df_{node.get_op_id()}=")
        self.write(f"{left_expr} {op_symbol} {right_expr}")

    def _emit_forward_binop(self, node):
        op_symbol = self._FORWARD_BINOPS[node.api_name]
        left_value = getattr(node, "left", None)
        right_value = getattr(node, "right", None)

        # Fall back to caller/update list when explicit operands are missing.
        update_args = getattr(node, "update", None)
        if left_value is None:
            left_value = node.caller
            if left_value is None and isinstance(update_args, list) and update_args:
                left_value = update_args[0]
        if right_value is None and isinstance(update_args, list) and update_args:
            if len(update_args) >= 2:
                right_value = update_args[1]
            else:
                right_value = update_args[0]

        if isinstance(right_value, list) and len(right_value) == 1:
            right_value = right_value[0]
        left_expr = self._render_update_operand(left_value)
        right_expr = self._render_update_operand(right_value)
        self.write(f"df_{node.get_op_id()}=")
        self.write(f"{left_expr} {op_symbol} {right_expr}")
    
    def _emit_simple_polars_update(self, node):
        self.write(f"df_{node.get_op_id()}=")
        if node.caller == self.library:
            self.write(f"{self.library}.")
        elif node.api_name == "~":
            self.write("~")
        else:
            self.write(f"df_{node.caller}.")
        self.write(f"{node.api_name}(")
        if node.keyword_args:
            self._write_keyword_args(node.keyword_args)
        self.write(")")

    def _emit_is_between(self, node):
        lower, upper = self._extract_is_between_bounds(node)
        self.write(f"df_{node.get_op_id()}=")
        self.write(f"df_{node.caller}.is_between(")
        self.write(self._render_polars_operand(lower))
        self.write(",")
        self.write(self._render_polars_operand(upper))
        if node.keyword_args:
            self._write_keyword_args(node.keyword_args)
        self.write(")")

    def _extract_is_between_bounds(self, node):
        def _usable(seq):
            return isinstance(seq, list) and any(item is not None for item in seq)

        candidates = None
        # Prefer resolved update arguments, then fallback to raw argv.
        for attr in ("update", "argv"):
            value = getattr(node, attr, None)
            if _usable(value):
                candidates = value
                break

        # If still missing, look for explicit keywords.
        if (not _usable(candidates)) and node.keyword_args:
            lower_kw = next((kw for kw in node.keyword_args if getattr(kw, "arg", None) in {"lower", "low"}), None)
            upper_kw = next((kw for kw in node.keyword_args if getattr(kw, "arg", None) in {"upper", "high"}), None)
            if lower_kw or upper_kw:
                candidates = [
                    getattr(lower_kw, "value", None) if lower_kw is not None else None,
                    getattr(upper_kw, "value", None) if upper_kw is not None else None,
                ]

        # Last resort: positional left/right slots.
        if not _usable(candidates):
            candidates = [getattr(node, "left", None), getattr(node, "right", None)]

        # Normalize to two entries.
        candidates = list(candidates) if isinstance(candidates, (list, tuple)) else [candidates]
        while len(candidates) < 2:
            candidates.append(None)
        return candidates[:2]

    def _build_polars_agg_expression(self, func, on, as_name) -> Optional[str]:
        if isinstance(func, DFLConstant) and func._type == TYPE_STRING:
            func_value = str(func._value)
            # Bare aggregator names (e.g., "sum") should be rendered as pl.<agg>(...)
            if func_value.isidentifier():
                return self._emit_polars_agg(func_value.lower(), on, as_name)
            expr = func._value
            alias_expr = self._format_alias(as_name)
            if alias_expr and ".alias(" not in expr:
                expr = f"{expr}.alias({alias_expr})"
            return expr
        if isinstance(func, DFLNode):
            expr = f"df_{func.get_op_id()}"
            alias_expr = self._format_alias(as_name)
            if alias_expr and not isinstance(func, UpdateOperator):
                expr = f"{expr}.alias({alias_expr})"
            return expr
        func_name = self._extract_function_name(func)
        if not func_name:
            return None

        return self._emit_polars_agg(func_name.lower(), on, as_name)

    def _emit_polars_agg(self, func_name: str, on, as_name) -> Optional[str]:
        if func_name == "len":
            base_expr = f"{self.library}.len()"
        else:
            on_expr = self._format_on_operand(on)
            if on_expr is None:
                return None
            base_expr = f"{self.library}.{func_name}({on_expr})"

        alias_expr = self._format_alias(as_name)
        if alias_expr:
            base_expr = f"{base_expr}.alias({alias_expr})"

        return base_expr

    def _extract_function_name(self, func) -> Optional[str]:
        if isinstance(func, DFLConstant):
            return str(func._value)
        if isinstance(func, str):
            return func
        return None

    def _format_alias(self, alias) -> Optional[str]:
        if alias is None:
            return None
        if isinstance(alias, DFLConstant):
            value = alias._value
        else:
            value = alias
        if isinstance(value, str):
            return f"\"{value}\""
        return str(value)

    def _format_on_operand(self, on) -> Optional[str]:
        if on is None:
            return None
        if isinstance(on, DFLConstant):
            value = on._value
            if getattr(on, "_is_expression", False):
                return value
            if on._type == TYPE_STRING:
                return f"\"{value}\""
            if on._type in {TYPE_INT, TYPE_FLOAT, TYPE_BOOL}:
                return str(value)
            return f"df_{value}"
        if isinstance(on, DFLNode):
            expr = self._select_expression_to_str(on)
            if expr is not None:
                return expr
            return f"df_{on.get_op_id()}"
        if isinstance(on, str):
            return f"\"{on}\""
        if isinstance(on, (int, float, bool)):
            return str(on)
        return str(on)

    def _emit_polars_rename(self, node):
        """Emit Polars rename: df.rename({'old': 'new'}) without columns= keyword."""
        self.write(f"df_{node.get_op_id()}=")
        self.write(f"df_{node.caller}.rename(")

        # Get the rename mapping dict from the update field
        rename_dict = None
        if isinstance(node.update, list) and len(node.update) > 0:
            first_item = node.update[0]
            if isinstance(first_item, DFLConstant):
                rename_dict = first_item._value
        elif isinstance(node.update, DFLConstant):
            rename_dict = node.update._value

        if rename_dict and isinstance(rename_dict, dict):
            # Output the dict directly
            self.write("{")
            items = list(rename_dict.items())
            for idx, (old_name, new_name) in enumerate(items):
                if idx:
                    self.write(", ")
                self.write(f'"{old_name}": "{new_name}"')
            self.write("}")
        else:
            # Fallback - try to output the value as-is
            self.write(str(rename_dict))

        if node.keyword_args:
            self._write_keyword_args(node.keyword_args)
        self.write(")")
