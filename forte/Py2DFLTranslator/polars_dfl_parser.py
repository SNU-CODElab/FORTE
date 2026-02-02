import ast

from IR.DFL import (
    AggregateOperator,
    ApplyOperator,
    AttributeOperator,
    BranchOperator,
    BaseStmtExprVisitor,
    ConstructOperator,
    DFLConstant,
    DFLDFInstance,
    DFLNode,
    DFLVar,
    FunctionOperator,
    GroupByOperator,
    InsertOperator,
    JOIN_TYPE_HORIZONTAL,
    JOIN_TYPE_INNER,
    JOIN_TYPE_VERTICAL,
    JoinOperator,
    LOGGER,
    NO_COLUMNS,
    ReadOperator,
    ReshapeOperator,
    SELECT_BY_BOOL,
    SELECT_BY_INDEX,
    SELECT_BY_LABEL,
    SELECT_BY_POS,
    SELECT_BY_EXPRESSION,
    SELECT_BY_PREDICATE,
    SELECT_BY_RANDOM,
    SELECT_BY_VALUE,
    SelectOperator,
    SortOperator,
    TARGET_COL,
    TARGET_COL_NAME,
    TARGET_DF,
    TARGET_DOM,
    TARGET_INDEX,
    TARGET_ROW,
    TARGET_VALUE,
    TARGET_GROUP,
    TYPE_FLOAT,
    TYPE_INT,
    TYPE_LIST,
    TYPE_STRING,
    UPDATE_BY_EXTERNAL,
    UPDATE_BY_INTERNAL,
    UPDATE_OP_BUILTIN,
    UpdateOperator
)
from .polars_dfl_mapping import (
    AGG_OP,
    APPLY_OP,
    ATTRIBUTE_OP,
    GROUPBY_OP,
    INSERT_OP,
    JOIN_OP,
    READ_OP,
    RESHAPE_OP,
    SELECT_OP,
    SORT_OP,
    UPDATE_OP,
)

polars_read_apis = READ_OP
polars_update_apis = UPDATE_OP
polars_construct_apis = ["DataFrame"]
polars_groupby_apis = GROUPBY_OP
polars_aggregate_apis = AGG_OP
polars_sort_apis = SORT_OP
polars_join_apis = JOIN_OP
polars_select_apis = SELECT_OP
polars_attribute_apis = ATTRIBUTE_OP
polars_apply_apis = APPLY_OP
polars_reshape_apis = RESHAPE_OP
polars_insert_apis = INSERT_OP
polars_known_library_apis = set().union(
    polars_read_apis,
    polars_construct_apis,
    polars_update_apis,
    polars_groupby_apis,
    polars_aggregate_apis,
    polars_sort_apis,
    polars_join_apis,
    polars_select_apis,
    polars_attribute_apis,
    polars_apply_apis,
    polars_reshape_apis,
    polars_insert_apis,
)

class PolarsStmtExprVisitor(BaseStmtExprVisitor):
    IO_FUNCTION_IDS = {"print", "input", "open"}

    def __init__(self, library):
        super().__init__(library)
        self._expression_node_map = {}
        self._expression_node_map = {}

    @staticmethod
    def _clone_call_args(node):
        """Return shallow copies of args/keywords to avoid mutating the AST."""
        return list(node.args), list(node.keywords)

    @staticmethod
    def _consume_keyword(keywords, name):
        """Remove and return keyword AST node by name if present."""
        for index, keyword in enumerate(list(keywords)):
            if keyword.arg == name:
                return keywords.pop(index)
        return None

    def _ensure_constant(self, node):
        """Normalize AST nodes into DFLConstant where appropriate."""
        if node is None or isinstance(node, DFLConstant):
            return node
        if self.is_ast_list(node) or self.is_ast_constant(node) or self.is_ast_tuple(node):
            return self.make_dfl_constant(node)
        return node

    def _call_name_from_node(self, node):
        """Return dotted name for a callable AST node."""
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            base = self._call_name_from_node(node.value)
            return f"{base}.{node.attr}" if base else node.attr
        return None

    def _is_polars_col_call(self, node):
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == self.library
            and node.func.attr == "col"
        )

    def _render_expression(self, node):
        try:
            return ast.unparse(node)
        except Exception:
            return ast.dump(node)

    def _make_polars_col_constant(self, node):
        if not isinstance(node, ast.Call) or not node.args:
            return None
        arg = node.args[0]
        col_const = None
        if self.is_ast_constant(arg):
            col_const = self.make_dfl_constant(arg)
        elif self.is_ast_name(arg):
            col_const = DFLConstant(TYPE_STRING, arg.id)
        else:
            col_const = DFLConstant(TYPE_STRING, self._render_expression(arg))
        if isinstance(col_const, DFLConstant):
            setattr(col_const, "_is_polars_col", True)
            # Track column usage for projection pushdown.
            try:
                if isinstance(col_const._value, str):
                    col_const._referenced_columns = {col_const._value}
            except Exception:
                pass
        return col_const

    def _split_alias_expression(self, node):
        """Return (alias_constant, base_expression) for alias-wrapped expressions."""
        if node is None:
            return None, None
        alias_const = None
        expr_node = node
        while (
            isinstance(expr_node, ast.Call)
            and isinstance(expr_node.func, ast.Attribute)
            and expr_node.func.attr == "alias"
        ):
            alias_arg = expr_node.args[0] if expr_node.args else None
            if alias_arg is None and expr_node.keywords:
                alias_arg = expr_node.keywords[0].value
            alias_const = self._expression_to_constant(alias_arg)
            expr_node = expr_node.func.value
            break
        return alias_const, expr_node

    def _resolve_df_operand(self, operand):
        """Resolve a dataframe-like operand into an op_id or constant."""
        if operand is None:
            return None
        if isinstance(operand, DFLNode):
            return operand.op_id
        if isinstance(operand, (DFLConstant, DFLDFInstance)):
            return operand
        if isinstance(operand, int):
            return operand
        if isinstance(operand, ast.Name):
            if self.is_in_sym_tab(operand.id):
                return self.symbol_table[operand.id]
            if operand.id in self.var_mapping:
                return self.var_mapping[operand.id]
            return operand.id
        if isinstance(operand, ast.AST):
            resolved = self.visit(operand)
            return self._resolve_df_operand(resolved)
        return operand

    def _register_expression_node(self, expr, node):
        if not expr:
            return
        self._expression_node_map.setdefault(expr, []).append(node)

    def _create_polars_col_select(self, node, args, kwargs):
        expr = self._render_expression(node)
        expr_const = self._make_expression_constant(expr)
        columns = self._make_polars_col_constant(node)
        select_op = SelectOperator(
            predicate=expr_const,
            columns=columns,
            rows=None,
            bools=None,
            by=SELECT_BY_EXPRESSION,
            sort=None,
            exclude=False,
            target=TARGET_COL,
            api_name="col",
            caller=None,
            argv=args,
            keyword_args=kwargs,
        )
        select_op.set_op_id(self.op_id)
        self.op_table[self.op_id] = select_op
        self.op_id += 1
        self.ops.append(select_op)
        setattr(select_op, "_is_expression_node", True)
        self._register_expression_node(expr, select_op)
        return select_op

    def _create_expression_select_operator(self, base_node, api_name, args, kwargs, ast_node):
        expr_text = self._render_expression(ast_node)
        referenced_columns = self._collect_polars_columns(ast_node)
        expr_const = self._make_expression_constant(expr_text, columns=referenced_columns)
        select_op = SelectOperator(
            predicate=expr_const,
            columns=None,
            rows=None,
            bools=None,
            by=SELECT_BY_EXPRESSION,
            sort=None,
            exclude=False,
            target=getattr(base_node, "target", TARGET_COL),
            api_name=api_name,
            caller=base_node.op_id,
            argv=args,
            keyword_args=kwargs,
        )
        select_op.set_op_id(self.op_id)
        self.op_table[self.op_id] = select_op
        self.op_id += 1
        setattr(select_op, "_expression", expr_text)
        setattr(select_op, "_referenced_columns", self._normalize_column_names(referenced_columns))
        setattr(select_op, "_is_expression_node", True)
        self._register_expression_node(expr_text, select_op)
        self.ops.append(select_op)
        return select_op

    def _select_expression_string(self, node):
        if (
            isinstance(node, SelectOperator)
            and getattr(node, "by", None) == SELECT_BY_EXPRESSION
            and getattr(node, "api_name", None) == "col"
            and getattr(node, "caller", None) in (None, self.library)
        ):
            predicate = getattr(node, "predicate", None)
            if isinstance(predicate, DFLConstant) and predicate._type == TYPE_STRING:
                return predicate._value
        return None

    def _is_polars_col_operand(self, operand):
        if isinstance(operand, DFLConstant) and (
            getattr(operand, "_is_polars_col", False) or getattr(operand, "_is_expression", False)
        ):
            return True
        if isinstance(operand, SelectOperator) and getattr(operand, "by", None) == SELECT_BY_EXPRESSION:
            return True
        return False

    def _make_expression_constant(self, expr, columns=None):
        if expr is None:
            return None
        column_names = self._normalize_column_names(columns)
        const = DFLConstant(TYPE_STRING, expr, referenced_columns=column_names)
        setattr(const, "_is_expression", True)
        return const

    def _resolve_expression_node(self, expr):
        nodes = self._expression_node_map.get(expr)
        if not nodes:
            return None
        return nodes[-1]

    def _resolve_expression_operand(self, constant, allow_node):
        if not isinstance(constant, DFLConstant):
            return None
        if not getattr(constant, "_is_expression", False):
            return None
        expr_value = getattr(constant, "_value", None)
        if not expr_value:
            return None
        resolved_node = self._resolve_expression_node(expr_value)
        if resolved_node is None:
            return None
        if allow_node:
            return resolved_node
        return self._maybe_convert_expression_select(resolved_node)

    def _normalize_column_names(self, columns):
        if columns is None:
            return None
        names = []

        def add_value(value):
            if value is None:
                return
            if isinstance(value, DFLConstant):
                names.append(value._value)
            else:
                names.append(str(value))

        if isinstance(columns, list):
            for entry in columns:
                if isinstance(entry, DFLConstant) and entry._type == TYPE_LIST:
                    nested = self._normalize_column_names(entry._value)
                    if nested:
                        names.extend(nested)
                else:
                    add_value(entry)
        elif isinstance(columns, DFLConstant) and columns._type == TYPE_LIST:
            for entry in columns._value:
                add_value(entry)
        else:
            add_value(columns)
        return names or None

    def _extract_alias_name(self, operand):
        if getattr(operand, "api_name", None) == "alias":
            return None
        alias_value = getattr(operand, "col_names", None)
        if isinstance(alias_value, DFLConstant):
            return alias_value._value
        if isinstance(alias_value, str):
            return alias_value
        return None

    def _primitive_to_constant(self, value):
        if isinstance(value, bool):
            return DFLConstant(TYPE_STRING, str(value))
        elif isinstance(value, int):
            return DFLConstant(TYPE_INT, value)
        elif isinstance(value, float):
            return DFLConstant(TYPE_FLOAT, value)
        elif isinstance(value, str):
            return DFLConstant(TYPE_STRING, value)
        else:
            return DFLConstant(TYPE_STRING, str(value))

    def _maybe_convert_expression_select(self, node):
        if isinstance(node, SelectOperator) and getattr(node, "by", None) == SELECT_BY_EXPRESSION:
            expr = self._select_expression_string(node)
            if expr is not None:
                return self._make_expression_constant(expr)
        return node

    def _collect_polars_columns(self, *nodes):
        class _ColumnCollector(ast.NodeVisitor):
            def __init__(self, outer):
                self.outer = outer
                self.found = []

            def visit_Call(self, call):
                if self.outer._is_polars_col_call(call):
                    col_const = self.outer._make_polars_col_constant(call)
                    if col_const:
                        self.found.append(col_const)
                elif (
                    isinstance(call.func, ast.Attribute)
                    and isinstance(call.func.value, ast.Name)
                    and call.func.value.id == self.outer.library
                    and call.func.attr in polars_aggregate_apis
                ):
                    if call.args:
                        arg0 = call.args[0]
                        if self.outer.is_ast_constant(arg0):
                            col_const = self.outer.make_dfl_constant(arg0)
                            if isinstance(col_const, DFLConstant):
                                setattr(col_const, "_is_polars_col", True)
                            self.found.append(col_const)
                self.generic_visit(call)

        collector = _ColumnCollector(self)
        for node in nodes:
            if node is not None:
                collector.visit(node)

        if not collector.found:
            return None
        if len(collector.found) == 1:
            return collector.found[0]
        return DFLConstant(TYPE_LIST, collector.found)

    def _wrap_expression_constant(self, base_expr, api_name, args, kwargs):
        rendered_args = []
        for arg in args:
            rendered_args.append(self._render_expression(arg))
        for kw in kwargs:
            rendered_args.append(f"{kw.arg}={self._render_expression(kw.value)}")
        arg_str = ", ".join(rendered_args)
        base_value = base_expr._value if isinstance(base_expr, DFLConstant) else str(base_expr)
        expr = f"{base_value}.{api_name}({arg_str})"
        return DFLConstant(TYPE_STRING, expr)

    def _expression_to_constant(self, node):
        """Convert arbitrary AST nodes into a DFLConstant (best-effort)."""
        if node is None:
            return None
        ensured = self._ensure_constant(node)
        if isinstance(ensured, DFLConstant):
            return ensured
        if ensured is None:
            return None
        node = ensured
        select_expr = self._select_expression_string(node)
        if select_expr is not None:
            return self._make_expression_constant(select_expr)
        if isinstance(node, str):
            return DFLConstant(TYPE_STRING, node)
        if isinstance(node, DFLNode):
            return DFLConstant(TYPE_STRING, f"df_{node.op_id}")
        return self._make_expression_constant(self._render_expression(node))

    def _expression_to_operand(self, node, allow_node=False):
        """Best-effort conversion of AST nodes into DFLNodes or constants."""
        if node is None:
            return None
        if isinstance(node, DFLConstant):
            resolved = self._resolve_expression_operand(node, allow_node)
            return resolved if resolved is not None else node
        if isinstance(node, DFLNode):
            if allow_node:
                return node
            return self._maybe_convert_expression_select(node)
        if isinstance(node, ast.AST):
            try:
                visited = self.visit(node)
            except Exception:
                visited = None
            if visited is not None:
                if isinstance(visited, DFLNode) and not allow_node:
                    return self._maybe_convert_expression_select(visited)
                return visited
        constant_value = self._expression_to_constant(node)
        if isinstance(constant_value, DFLConstant):
            resolved = self._resolve_expression_operand(constant_value, allow_node)
            if resolved is not None:
                return resolved
        return constant_value

    def _operand_reference(self, operand):
        if isinstance(operand, DFLNode):
            return operand.op_id
        return operand

    def _collect_io_operations(self, func_node):
        """Collect IO-related call identifiers from a function definition."""
        io_calls = []
        for child in ast.walk(func_node):
            if isinstance(child, ast.Call):
                call_id = self._call_name_from_node(child.func)
                if call_id and call_id.split(".")[-1] in self.IO_FUNCTION_IDS:
                    io_calls.append(call_id)
        # preserve order while removing duplicates
        seen = {}
        for call_id in io_calls:
            seen.setdefault(call_id, None)
        return list(seen.keys())

    def _lookup_caller_node(self, caller):
        """Resolve caller identifier into a DFLNode when possible."""
        if isinstance(caller, DFLNode):
            return caller
        if isinstance(caller, int) and caller in self.op_table:
            return self.op_table[caller]
        return None

    @staticmethod
    def _is_simple_return_body(body):
        return len(body) == 1 and isinstance(body[0], ast.Return) and body[0].value is not None

    def _determine_function_target(self, caller_node):
        if isinstance(caller_node, GroupByOperator):
            return TARGET_GROUP
        if isinstance(caller_node, SelectOperator):
            columns = getattr(caller_node, "columns", None)
            if columns is not None:
                try:
                    if len(columns) == 1:
                        return TARGET_COL
                except TypeError:
                    pass
        if caller_node and getattr(caller_node, "target", None):
            return caller_node.target
        return TARGET_COL

    def _build_function_operator_from_name(self, func_name, caller):
        func_def = self.func_table.get(func_name)
        if not func_def:
            return None

        caller_node = self._lookup_caller_node(caller)
        target = self._determine_function_target(caller_node)
        arg_nodes = list(func_def.args.args)

        body_representation = None
        transformed_body = None

        if arg_nodes:
            transformed_body = [self.transform_lambda_args(stmt, arg_nodes) for stmt in func_def.body]
            if self._is_simple_return_body(func_def.body):
                transformed_expr = self.transform_lambda_args(func_def.body[0].value, arg_nodes)
                if caller_node is not None:
                    arg_key = f"{arg_nodes[0].arg}_lambda"
                    self.symbol_table[arg_key] = caller_node
                    try:
                        body_representation = self.visit(transformed_expr)
                    finally:
                        self.symbol_table.pop(arg_key, None)
                else:
                    body_representation = transformed_expr
            else:
                body_representation = transformed_body
        else:
            body_representation = list(func_def.body)

        if body_representation is None:
            body_representation = transformed_body or list(func_def.body)

        io_ops = self._collect_io_operations(func_def)
        caller_id = caller_node.op_id if isinstance(caller_node, DFLNode) else caller

        dfl_op = FunctionOperator(
            body=body_representation,
            decorated=bool(func_def.decorator_list),
            allowed_operators=None,
            allowed_builtins=None,
            allowed_stdlib=None,
            allowed_syntax=None,
            deterministic=None,
            side_effect=bool(io_ops),
            IO=io_ops,
            target=target,
            api_name=func_name,
            caller=caller_id,
            argv=arg_nodes,
            keyword_args=None,
        )
        dfl_op.set_op_id(self.op_id)
        self.op_table[self.op_id] = dfl_op
        self.op_id += 1
        self.ops.append(dfl_op)
        return dfl_op

    def _resolve_call_arguments(self, args):
        resolved = []
        for arg in args:
            if isinstance(arg, (DFLNode, DFLConstant)):
                resolved.append(arg)
            elif self.is_ast_constant(arg):
                resolved.append(self.make_dfl_constant(arg))
            else:
                visited = self.visit(arg)
                if visited is None:
                    # Fall back to a constant representation when the call is
                    # not handled elsewhere (e.g., stdlib functions like date()).
                    visited = self._expression_to_constant(arg)
                resolved.append(visited)
        return resolved

    def _resolve_call_keywords(self, keywords):
        resolved = []
        for kw in keywords:
            value = kw.value
            if isinstance(value, (DFLNode, DFLConstant)):
                resolved_value = value
            elif self.is_ast_constant(value):
                resolved_value = self.make_dfl_constant(value)
            else:
                resolved_value = self.visit(value)
                if resolved_value is None:
                    resolved_value = self._expression_to_constant(value)
            resolved.append(ast.keyword(arg=kw.arg, value=resolved_value))
        return resolved

    def _finalize_update_operator(self, dfl_op, ast_node):
        expression = None
        try:
            expression = self._render_expression(ast_node)
            setattr(dfl_op, "_expression", expression)
        except Exception:
            pass
        try:
            referenced = self._collect_polars_columns(ast_node)
            setattr(dfl_op, "_referenced_columns", self._normalize_column_names(referenced))
        except Exception:
            pass
        if expression:
            self._register_expression_node(expression, dfl_op)
        setattr(dfl_op, "_is_expression_node", True)
        return dfl_op

    def _parse_polars_when_expression(self, node):
        if not isinstance(node, ast.Call):
            return None
        if not isinstance(node.func, ast.Attribute):
            return None
        if node.func.attr != "otherwise":
            return None
        then_call = node.func.value
        if not isinstance(then_call, ast.Call) or not isinstance(then_call.func, ast.Attribute):
            return None
        if then_call.func.attr != "then":
            return None
        when_call = then_call.func.value
        if not isinstance(when_call, ast.Call) or not isinstance(when_call.func, ast.Attribute):
            return None
        if when_call.func.attr != "when":
            return None
        base = when_call.func.value
        if not (isinstance(base, ast.Name) and base.id == self.library):
            return None

        predicate_arg = when_call.args[0] if when_call.args else None
        true_arg = then_call.args[0] if then_call.args else None
        false_arg = node.args[0] if node.args else None

        predicate = self._expression_to_operand(predicate_arg, allow_node=True)
        true_branch = self._expression_to_operand(true_arg, allow_node=True)
        false_branch = self._expression_to_operand(false_arg, allow_node=True)

        branch_op = BranchOperator(
            predicate=predicate,
            true_branch=true_branch,
            false_branch=false_branch,
            target=TARGET_VALUE,
            api_name="when",
            caller=None,
        )
        expression_text = self._render_expression(node)
        setattr(branch_op, "_expression", expression_text)
        referenced = self._collect_polars_columns(predicate_arg, true_arg, false_arg)
        setattr(branch_op, "_referenced_columns", self._normalize_column_names(referenced))
        setattr(branch_op, "_is_expression_node", True)
        self._register_expression_node(expression_text, branch_op)
        branch_op.set_op_id(self.op_id)
        self.op_table[self.op_id] = branch_op
        self.op_id += 1
        self.ops.append(branch_op)
        return branch_op

    def _handle_expression_chained_call(self, base_node, api_name, args, kwargs, ast_node):
        if not getattr(base_node, "_is_expression_node", False):
            return None
        if api_name == "alias":
            return None
        if api_name == "unique":
            args = self._resolve_call_arguments(args)
            return self._create_expression_select_operator(base_node, api_name, args, kwargs, ast_node)
        return None

    def _resolve_polars_expression_argument(self, node):
        """Render a Polars expression while ensuring nested operators are parsed."""
        if node is None:
            return None, None, None
        operand = self._expression_to_operand(node, allow_node=True)
        referenced_columns = self._collect_polars_columns(node)
        expression_text = self._render_expression(node)
        expression_const = self._make_expression_constant(expression_text, columns=referenced_columns)
        return expression_const, referenced_columns, operand

    def _resolve_apply_function(self, func_arg, caller):
        """Normalize apply callable argument into a supported representation."""
        if func_arg is None:
            return None
        if self.is_ast_lambda(func_arg):
            return self.visit_Lambda(func_arg, caller)
        if self.is_ast_name(func_arg):
            func_operator = self._build_function_operator_from_name(func_arg.id, caller)
            return func_operator if func_operator else func_arg.id
        return func_arg
    
    def _resolve_python_udf(self, node, caller):
        """Return a FunctionOperator when node references a user-defined python function."""
        if node is None:
            return None
        if self.is_ast_lambda(node):
            return self.visit_Lambda(node, caller)
        if self.is_ast_name(node) and node.id in self.func_table:
            return self._build_function_operator_from_name(node.id, caller)
        return None

    def _parse_polars_aggregate_expression(self, node):
        """Extract (func, on, alias) from polars expression trees."""
        if node is None:
            return None

        original_node = node
        if isinstance(node, DFLConstant):
            if node._type != TYPE_STRING:
                return None
            try:
                original_node = ast.parse(node._value, mode="eval").body
            except SyntaxError:
                return None

        alias_value = None
        expr_node = original_node
        while (
            isinstance(expr_node, ast.Call)
            and isinstance(expr_node.func, ast.Attribute)
            and expr_node.func.attr == "alias"
        ):
            alias_arg = expr_node.args[0] if expr_node.args else None
            if alias_arg is None and expr_node.keywords:
                alias_arg = expr_node.keywords[0].value
            alias_const = self._expression_to_constant(alias_arg)
            alias_value = alias_const._value if isinstance(alias_const, DFLConstant) else alias_const
            expr_node = expr_node.func.value

        if not isinstance(expr_node, ast.Call):
            return None
        if not isinstance(expr_node.func, ast.Attribute):
            return None

        func_name = expr_node.func.attr
        if func_name not in polars_aggregate_apis:
            return None

        func_const = DFLConstant(TYPE_STRING, func_name)
        base_obj = expr_node.func.value

        if isinstance(base_obj, ast.Name) and base_obj.id == self.library:
            on_arg = expr_node.args[0] if expr_node.args else None
            on_const = self._expression_to_operand(on_arg)
        else:
            on_const = self._expression_to_operand(base_obj)

        return func_const, on_const, alias_value

    def _build_aggregate_entry(self, func_node, on, as_name, caller):
        """Create a (func, on, as_name) tuple resolving python functions to FunctionOperator."""
        if func_node is None:
            return None
        if isinstance(func_node, DFLConstant) and func_node._type == TYPE_STRING and not getattr(func_node, "_is_expression", False):
            func_node = self._make_expression_constant(func_node._value, columns=getattr(func_node, "_referenced_columns", None))
        parsed = self._parse_polars_aggregate_expression(func_node)
        if parsed:
            func_const, parsed_on, parsed_alias = parsed
            if isinstance(parsed_on, SelectOperator):
                parsed_on = self._maybe_convert_expression_select(parsed_on)
            final_on = parsed_on if parsed_on is not None else on
            final_alias = parsed_alias if parsed_alias is not None else as_name
            return (func_const, final_on, final_alias)
        resolved = self._resolve_python_udf(func_node, caller)
        if resolved is not None:
            return (resolved, on, as_name)
        if isinstance(func_node, FunctionOperator):
            return (func_node, on, as_name)
        if isinstance(func_node, DFLConstant):
            return (func_node, on, as_name)
        if isinstance(func_node, DFLNode):
            return (func_node, on, as_name)
        if self.is_ast_constant(func_node):
            return (self.make_dfl_constant(func_node), on, as_name)
        if self.is_ast_call(func_node):
            return (self.visit(func_node), on, as_name)
        if self.is_ast_name(func_node):
            return (func_node.id, on, as_name)
        return (func_node, on, as_name)

    ##===----------------------------------------------------------------------===##
    ## Visit ast.Call(func, args, keywords)
    ## Get:
    ## - api_name from func
    ## - args from args
    ## - kwargs from keywords
    ## - caller from func
    ##===----------------------------------------------------------------------===##    
    def visit_Call(self, node):
        branch_op = self._parse_polars_when_expression(node)
        if branch_op is not None:
            return branch_op
        # instance function call
        if isinstance(node.func, ast.Attribute):
            # when caller is polars library,
            # Set api_name, caller, argv, keyword_args
            if self.is_ast_name(node.func.value) and node.func.value.id == self.library:
                self.is_df_op = True
                api_name = node.func.attr
                args, kwargs = self._clone_call_args(node)
                caller = self.library

                if api_name == "col":
                    return self._create_polars_col_select(node, args, kwargs)

                if api_name == "lit":
                    literal_arg = args[0] if args else None
                    constant_value = self._ensure_constant(literal_arg)
                    if constant_value is not None:
                        return constant_value
                    return DFLConstant(TYPE_STRING, self._render_expression(node))

                if api_name in polars_aggregate_apis or api_name in polars_update_apis:
                    expression = self._render_expression(node)
                    columns = self._collect_polars_columns(node)
                    return self._make_expression_constant(expression, columns=columns)

                ##===----------------------------------------------------------------------===##
                ## Read Operator
                ## Set path, all_columns, used_columns, column_names, target
                ##===----------------------------------------------------------------------===##
                if api_name in polars_read_apis:
                    path = args[0] if args else None
                    if self.is_ast_constant(path):
                        path = self.make_dfl_constant(path)
                    all_columns = None
                    used_columns = None
                    column_names = None
                    target = TARGET_DF

                    usecols_kw = self._consume_keyword(kwargs, "usecols")
                    if usecols_kw:
                        used_columns = usecols_kw.value
                    names_kw = self._consume_keyword(kwargs, "names")
                    if names_kw:
                        column_names = names_kw.value

                    dfl_op = ReadOperator(path=path, all_columns=all_columns, used_columns=used_columns, column_names=column_names, target=target, 
                                                        api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                    dfl_op.set_op_id(self.op_id)                    
                    self.op_table[self.op_id] = dfl_op
                    self.op_id += 1
                    self.ops.append(dfl_op)
                
                ##===----------------------------------------------------------------------===##
                ## Construct Operator
                ## Set all_columns, used_columns, column_names, target
                ##===----------------------------------------------------------------------===##
                if api_name in polars_construct_apis:
                    if api_name == "Timestamp":
                        if self.is_ast_constant(args[0]):
                            value = self.make_dfl_constant(args[0])
                            all_columns = NO_COLUMNS
                            used_columns = NO_COLUMNS
                            column_names = NO_COLUMNS
                            target = TARGET_VALUE
                    elif api_name == "DataFrame":
                        if self.is_ast_dict(args[0]):
                            columns = []
                            for key in args[0].keys:
                                columns.append(self.make_dfl_constant(key))
                            columns = self.make_dfl_constant(columns)
                            values = []
                            for value in args[0].values:
                                if self.is_ast_list(value):
                                    for v in value.elts:
                                        if self.is_ast_name(v):
                                            values.append(self.symbol_table[v.id])
                                        else:
                                            tmp_res = self.visit(v)
                                            if tmp_res is not None:
                                                values.append(tmp_res)
                            if len(values) == 1 and isinstance(values[0], DFLNode):
                                values = values[0].op_id
                            else:
                                values = self.make_dfl_constant(values)
                            
                            all_columns = columns
                            used_columns = columns
                            column_names = columns
                            target = TARGET_DF
                            value = values
                    dfl_op = ConstructOperator(value=value, all_columns=all_columns, used_columns=used_columns, column_names=column_names, target=target, 
                                                        api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                    dfl_op.set_op_id(self.op_id)
                    self.op_table[self.op_id] = dfl_op
                    self.op_id += 1
                    self.ops.append(dfl_op)
                    
                ##===----------------------------------------------------------------------===##
                ## Update Operator
                ## Set update, updated_by, target
                ## - update for column: {df_name:column_name}
                ##===----------------------------------------------------------------------===##
                if api_name in polars_update_apis:
                    print("!!!!!!!!!!",api_name)
                    if api_name == "is_between":
                        def _convert_arg(arg):
                            if self.is_ast_constant(arg):
                                return self.make_dfl_constant(arg)
                            if self.is_ast_name(arg) and self.is_in_symbol_table(arg.id):
                                return self.symbol_table[arg.id]
                            if self.is_ast_call(arg):
                                visited = self.visit(arg)
                                if visited is None:
                                    visited = self._expression_to_constant(arg)
                                return visited
                            visit_res = self.visit(arg)
                            if visit_res is None:
                                visit_res = self._expression_to_constant(arg)
                            return visit_res

                        update_args = [_convert_arg(arg) for arg in args]
                        kwargs = self._resolve_call_keywords(kwargs)
                        
                        target = TARGET_COL
                        update_by = UPDATE_BY_INTERNAL
                        dfl_op = UpdateOperator(
                            update=update_args,
                            updated_by=update_by,
                            target=target,
                            api_name=api_name,
                            caller=caller,
                            argv=args,
                            keyword_args=kwargs,
                        )
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                    update = args[0]
                    if isinstance(update, ast.Subscript):
                        update = self.visit(update)
                        LOGGER.debug("Resolved update subscript to %s", update)
                        if update is not None and isinstance(update, SelectOperator) and update.target == TARGET_COL:
                            self.update_targets.append(update)
                        if self.is_in_op_tab(update.op_id):
                            update = update.op_id

                        target = TARGET_COL
                        update_by = UPDATE_BY_INTERNAL
                        dfl_op = UpdateOperator(update=update, updated_by=update_by, target=target, 
                                                       api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                    else:
                        target = TARGET_COL
                        update_by = UPDATE_BY_INTERNAL
                        dfl_op = UpdateOperator(update=caller, updated_by=update_by, target=target,
                                                       api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                    
                ##===----------------------------------------------------------------------===##
                ## Join Operator
                ## Set left, right, on, how, target, api_name, caller, argv, keyword_args
                ##===----------------------------------------------------------------------===##
                if api_name in polars_join_apis:
                    if api_name == "merge":
                        pass
                    elif api_name == "concat":
                        left = self.library
                        right = None
                        target = TARGET_COL
                        how = JOIN_TYPE_VERTICAL
                        on = "ALL"
                        tmp_args = []
                        if len(args) == 1:
                            if self.is_ast_list(args[0]):
                                for arg in args[0].elts:
                                    if self.is_ast_name(arg):
                                        if arg.id in self.symbol_table:
                                            tmp_args.append(self.symbol_table[arg.id])
                                        else:
                                            # Variable not tracked - create a placeholder reference
                                            tmp_args.append(DFLVar(arg.id))
                            else:
                                tmp_args.append(self.visit(args[0]))
                        argv = self.make_dfl_constant(tmp_args)
                        axis_kw = self._consume_keyword(kwargs, "axis")
                        if axis_kw and getattr(axis_kw, "value", None) == 1:
                            how = JOIN_TYPE_HORIZONTAL
                        right = argv
                        dfl_op = JoinOperator(left=left, right=right, on=on, how=how, target=TARGET_COL, 
                                                       api_name=api_name, caller=caller, argv=argv, keyword_args=kwargs)
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                if api_name not in polars_known_library_apis:
                    return DFLConstant(TYPE_STRING, self._render_expression(node))
            # when caller is df instance,
            # Set api_name, caller, argv, keyword_args
            elif self.is_ast_name(node.func.value) and node.func.value.id in self.symbol_table:
                self.is_df_op = True
                api_name = node.func.attr
                args, kwargs = self._clone_call_args(node)
                caller = self.symbol_table[node.func.value.id]
            elif self.is_ast_call(node.func.value):
                inner_result = self.visit(node.func.value)
                if inner_result is not None:
                    api_name = node.func.attr
                    args, kwargs = self._clone_call_args(node)
                    expr_chained = self._handle_expression_chained_call(inner_result, api_name, args, kwargs, node)
                    if expr_chained is not None:
                        return expr_chained
                    if isinstance(inner_result, DFLConstant):
                        return self._wrap_expression_constant(inner_result, api_name, args, kwargs)
                    self.is_df_op = True
                    caller = inner_result.op_id
                else:
                    return None
            elif self.is_ast_attribute(node.func.value):
                potential_expr = None
                if not self.is_ast_name(node.func.value):
                    potential_expr = self.visit(node.func.value)
                attr_chain_name = None
                if self.is_ast_attribute(node.func.value):
                    attr_chain_name = f"{node.func.value.attr}.{node.func.attr}"
                if isinstance(potential_expr, DFLConstant) and (
                    not attr_chain_name or attr_chain_name not in polars_attribute_apis
                ):
                    args, kwargs = self._clone_call_args(node)
                    return self._wrap_expression_constant(potential_expr, node.func.attr, args, kwargs)
                if attr_chain_name in polars_update_apis or attr_chain_name in polars_attribute_apis:
                    inner_result = self.visit(node.func.value.value)
                    if inner_result is not None:
                        self.is_df_op = True
                        api_name = attr_chain_name
                        args, kwargs = self._clone_call_args(node)
                        resolved_args = []
                        for arg in args:
                            if self.is_ast_name(arg) and arg.id in self.symbol_table:
                                resolved_args.append(self.symbol_table[arg.id])
                            elif self.is_ast_name(arg) and arg.id in self.var_mapping:
                                resolved_args.append(self.var_mapping[arg.id])
                            elif self.is_ast_constant(arg):
                                resolved_args.append(self.make_dfl_constant(arg))
                            else:
                                resolved_args.append(self.visit(arg))
                        args = resolved_args
                        caller = inner_result.op_id
                else:
                    inner_result = self.visit(node.func.value)
                    if inner_result is not None:
                        self.is_df_op = True
                        api_name = node.func.attr
                        args, kwargs = self._clone_call_args(node)
                        caller = inner_result.op_id

            elif self.is_ast_subscript(node.func.value):
                inner_result = self.visit(node.func.value)
                if inner_result is not None:
                    self.is_df_op = True
                    api_name = node.func.attr
                    args, kwargs = self._clone_call_args(node)
                    caller = inner_result.op_id
            elif self.is_ast_bin_op(node.func.value):
                inner_result = self.visit(node.func.value)
                if inner_result is not None:
                    self.is_df_op = True
                    api_name = node.func.attr
                    args, kwargs = self._clone_call_args(node)
                    caller = inner_result.op_id

            if 'api_name' in locals() and 'caller' in locals():
                ##===----------------------------------------------------------------------===##
                ## Groupby Operator
                ## Set groupby, sort, api_name, caller, target, argv, keyword_args
                ##===----------------------------------------------------------------------===##
                if api_name in polars_groupby_apis:
                    sort = None
                    for kwarg in kwargs:
                        if kwarg.arg == "sort":
                            if self.is_ast_constant(kwarg.value):
                                sort = self.make_dfl_constant(kwarg.value)
                    if isinstance(args, DFLConstant):
                        groupby = args
                        dfl_op = GroupByOperator(groupby=groupby, sort=sort, target=TARGET_ROW, 
                                                       api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                    elif isinstance(args, list) and args and all(
                        isinstance(arg, DFLConstant) or self.is_ast_constant(arg) for arg in args
                    ):
                        normalized = [
                            arg if isinstance(arg, DFLConstant) else self.make_dfl_constant(arg)
                            for arg in args
                        ]
                        if len(normalized) == 1:
                            groupby = normalized[0]
                        else:
                            groupby = DFLConstant(TYPE_LIST, normalized)
                        dfl_op = GroupByOperator(groupby=groupby, sort=sort, target=TARGET_ROW, 
                                                       api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                    elif self.is_ast_list(args[0]):
                        groupby = self.visit(args[0])
                        dfl_op = GroupByOperator(groupby=groupby, sort=sort, target=TARGET_ROW, 
                                                       api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                    elif self.is_ast_constant(args[0]):
                        groupby = self.make_dfl_constant(args[0])
                        dfl_op = GroupByOperator(groupby=groupby, sort=sort, target=TARGET_ROW, 
                                                       api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                ##===----------------------------------------------------------------------===##
                ## Aggregate Operator
                ## Set func_on_as, multi_func, api_name, caller, target, argv, keyword_args
                ##===----------------------------------------------------------------------===##
                if api_name in polars_aggregate_apis:
                    func_on_as = []
                    multi_func = False
                    target = TARGET_ROW
                    if isinstance(args, DFLConstant):
                        args = args._value
                        if isinstance(args, list) and len(args) == 0:
                            tmp_func_on_as = ()
                            as_name = None
                            func = api_name
                            on = caller
                            tmp_func_on_as = (func, on, as_name)
                            func_on_as.append(tmp_func_on_as)
                        elif self.is_ast_tuple(args):
                            for func_node in args.elts:
                                entry = self._build_aggregate_entry(func_node, caller, None, caller)
                                if entry:
                                    func_on_as.append(entry)
                        elif isinstance(args, list):
                            for func_node in args:
                                entry = self._build_aggregate_entry(func_node, caller, None, caller)
                                if entry:
                                    func_on_as.append(entry)
                    elif len(args) == 1:
                        arg = args[0]
                        if self.is_ast_dict(arg):
                            for key_node, value_node in zip(arg.keys, arg.values):
                                on = self.make_dfl_constant(key_node) if key_node is not None else None
                                entry = self._build_aggregate_entry(value_node, on, None, caller)
                                if entry:
                                    func_on_as.append(entry)
                        elif self.is_ast_tuple(arg):
                            for func_node in arg.elts:
                                entry = self._build_aggregate_entry(func_node, caller, None, caller)
                                if entry:
                                    func_on_as.append(entry)
                        else:
                            handled = False
                            if not self.is_ast_dict(arg):
                                visited_arg = self._expression_to_operand(arg, allow_node=True)
                                if isinstance(visited_arg, DFLNode):
                                    alias_name = self._extract_alias_name(visited_arg)
                                    func_on_as.append((visited_arg, None, alias_name))
                                    handled = True
                            if not handled:
                                entry = self._build_aggregate_entry(arg, caller, None, caller)
                                if entry:
                                    func_on_as.append(entry)
                    elif len(args) == 0:
                        if len(kwargs) > 1:
                            for kwarg in kwargs:
                                if kwarg.arg == "axis":
                                    if kwarg.value.value == 0 or kwarg.value.value == "index":
                                        target = TARGET_ROW
                                    elif kwarg.value.value == 1 or kwarg.value.value == "columns":
                                        target = TARGET_COL
                                    continue
                                as_name = kwarg.arg
                                func = None
                                on = None
                                func_on = kwarg.value
                                if self.is_ast_call(func_on) and self.is_ast_attribute(func_on.func) and func_on.func.attr == "NamedAgg":
                                    for func_on_kw in func_on.keywords:
                                        if func_on_kw.arg == "column" and self.is_ast_constant(func_on_kw.value):
                                            on = self.make_dfl_constant(func_on_kw.value)
                                        elif func_on_kw.arg == "aggfunc":
                                            if self.is_ast_constant(func_on_kw.value):
                                                func = self.make_dfl_constant(func_on_kw.value)
                                            else:
                                                func = func_on_kw.value
                                entry = self._build_aggregate_entry(func, on, as_name, caller)
                                if entry:
                                    func_on_as.append(entry)
                        else:
                            for kwarg in kwargs:
                                if kwarg.arg == "axis":
                                    if kwarg.value.value == 0 or kwarg.value.value == "index":
                                        target = TARGET_ROW
                                    elif kwarg.value.value == 1 or kwarg.value.value == "columns":
                                        target = TARGET_COL
                                    continue
                            func_on_as.append((api_name, caller, None))
                            target = TARGET_ROW
                        LOGGER.debug("Aggregate functions resolved to %s", func_on_as)
                    else:
                        for func_node in args:
                            visited_func = self._expression_to_operand(func_node, allow_node=True)
                            if isinstance(visited_func, DFLNode):
                                alias_name = self._extract_alias_name(visited_func)
                                func_on_as.append((visited_func, None, alias_name))
                                continue
                            entry = self._build_aggregate_entry(func_node, caller, None, caller)
                            if entry:
                                func_on_as.append(entry)
                    if len(func_on_as) > 1:
                        multi_func = True
                    
                    dfl_op = AggregateOperator(func_on_as=func_on_as, multi_func=multi_func, target=target, 
                                                    api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                    dfl_op.set_op_id(self.op_id)
                    self.op_table[self.op_id] = dfl_op
                    self.op_id += 1
                    self.ops.append(dfl_op)
                    return dfl_op
                
                ##===----------------------------------------------------------------------===##
                ## Sort Operator
                ## Set sort_by, order, api_name, caller, target, argv, keyword_args
                ##===----------------------------------------------------------------------===##
                if api_name in polars_sort_apis:
                    sort_by = None
                    order = None
                    target = None

                    if args:
                        if isinstance(args, DFLConstant):
                            sort_by = args
                        elif len(args) == 1:
                            first_arg = args[0]
                            if self.is_ast_list(first_arg):
                                sort_by = self.visit(first_arg)
                            elif self.is_ast_constant(first_arg):
                                sort_by = self.make_dfl_constant(first_arg)
                        else:
                            normalized = []
                            for arg in args:
                                if isinstance(arg, DFLConstant):
                                    normalized.append(arg)
                                elif self.is_ast_constant(arg):
                                    normalized.append(self.make_dfl_constant(arg))
                                else:
                                    normalized.append(self.visit(arg))
                            sort_by = DFLConstant(TYPE_LIST, normalized)

                    by_kw = self._consume_keyword(kwargs, "by")
                    if by_kw:
                        sort_by = by_kw.value
                        if self.is_ast_constant(sort_by) or self.is_ast_list(sort_by):
                            sort_by = self.make_dfl_constant(sort_by)

                    descending_kw = self._consume_keyword(kwargs, "descending")
                    if descending_kw:
                        order = descending_kw.value
                        if self.is_ast_constant(order) or self.is_ast_list(order):
                            order = self.make_dfl_constant(order)
                    else:
                        ascending_kw = self._consume_keyword(kwargs, "ascending")
                        if ascending_kw:
                            order = ascending_kw.value
                            if self.is_ast_constant(order) or self.is_ast_list(order):
                                order = self.make_dfl_constant(order)
                        else:
                            axis_kw = self._consume_keyword(kwargs, "axis")
                            if axis_kw:
                                axis_value = axis_kw.value
                                if axis_value in (0, "index"):
                                    target = TARGET_INDEX
                                elif axis_value in (1, "columns"):
                                    target = TARGET_COL
                                else:
                                    target = TARGET_INDEX

                    dfl_op = SortOperator(sort_by=sort_by, order=order, target=target, 
                                                       api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                    dfl_op.set_op_id(self.op_id)
                    self.op_table[self.op_id] = dfl_op
                    self.op_id += 1
                    self.ops.append(dfl_op)
                    return dfl_op
                
                ##===----------------------------------------------------------------------===##
                ## Join Operator
                ## Set left, right, on, how, target, api_name, caller, argv, keyword_args
                ##===----------------------------------------------------------------------===##
                if api_name in polars_join_apis:
                    if api_name == "merge":
                        how_kw = self._consume_keyword(kwargs, "how")
                        how = self.make_dfl_constant(how_kw.value) if how_kw else JOIN_TYPE_INNER

                        axis_kw = self._consume_keyword(kwargs, "axis")
                        if axis_kw:
                            axis_value = axis_kw.value
                            if axis_value in (0, "index"):
                                target = TARGET_INDEX
                            elif axis_value in (1, "columns"):
                                target = TARGET_COL
                            else:
                                target = TARGET_INDEX
                        else:
                            target = TARGET_INDEX

                        left_on_kw = self._consume_keyword(kwargs, "left_on")
                        right_on_kw = self._consume_keyword(kwargs, "right_on")
                        on_kw = self._consume_keyword(kwargs, "on")

                        l_on = left_on_kw.value if left_on_kw else None
                        r_on = right_on_kw.value if right_on_kw else None
                        on = on_kw.value if on_kw else None

                        # Handle case where caller is a DFLNode (result of previous operation)
                        if isinstance(caller, DFLNode):
                            left = caller.op_id
                        else:
                            left = caller

                        right = None
                        if args:
                            right_arg = args.pop(0)
                            if isinstance(right_arg, ast.Name):
                                if self.is_in_sym_tab(right_arg.id):
                                    right = self.symbol_table[right_arg.id]
                                else:
                                    right = right_arg.id
                            else:
                                right = self.visit(right_arg)

                        l_on = self._ensure_constant(l_on)
                        r_on = self._ensure_constant(r_on)
                        on = self._ensure_constant(on)

                        if l_on is not None and r_on is not None:
                            on = self.make_dfl_constant((l_on, r_on))
                        elif l_on is not None:
                            on = self.make_dfl_constant((l_on, None))
                        elif r_on is not None:
                            on = self.make_dfl_constant((None, r_on))
                        elif on is not None:
                            on = self.make_dfl_constant((on, on))

                        dfl_op = JoinOperator(left=left, right=right, on=on, how=how, target=TARGET_COL, 
                                                       api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                    elif api_name == "join":
                        how_kw = self._consume_keyword(kwargs, "how")
                        how = self.make_dfl_constant(how_kw.value) if how_kw else JOIN_TYPE_INNER

                        on_kw = self._consume_keyword(kwargs, "on")
                        left_on_kw = self._consume_keyword(kwargs, "left_on")
                        right_on_kw = self._consume_keyword(kwargs, "right_on")
                        other_kw = self._consume_keyword(kwargs, "other")

                        def normalize_join_key(value):
                            if value is None:
                                return None
                            if isinstance(value, DFLConstant):
                                return value
                            return self._expression_to_constant(value)

                        l_on = normalize_join_key(left_on_kw.value) if left_on_kw else None
                        r_on = normalize_join_key(right_on_kw.value) if right_on_kw else None
                        on = normalize_join_key(on_kw.value) if on_kw else None

                        left = self._resolve_df_operand(caller)

                        right_arg = None
                        if args:
                            right_arg = args.pop(0)
                        elif other_kw:
                            right_arg = other_kw.value
                        right = self._resolve_df_operand(right_arg)

                        if l_on is not None and r_on is not None:
                            on = self.make_dfl_constant((l_on, r_on))
                        elif l_on is not None:
                            on = self.make_dfl_constant((l_on, None))
                        elif r_on is not None:
                            on = self.make_dfl_constant((None, r_on))
                        elif on is not None:
                            on = self.make_dfl_constant((on, on))

                        dfl_op = JoinOperator(
                            left=left,
                            right=right,
                            on=on,
                            how=how,
                            target=TARGET_COL,
                            api_name=api_name,
                            caller=caller,
                            argv=args,
                            keyword_args=kwargs,
                        )
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                ##===------------------------------------------------------------------===##
                ## Attribute Operator
                ##===------------------------------------------------------------------===##
                if api_name in polars_attribute_apis:
                    target = TARGET_VALUE
                    attr_caller = caller
                    dfl_op = AttributeOperator(target=target, api_name=api_name, caller=attr_caller, argv=args, keyword_args=kwargs)
                    expression_text = self._render_expression(node)
                    referenced = self._collect_polars_columns(node)
                    setattr(dfl_op, "_expression", expression_text)
                    setattr(dfl_op, "_referenced_columns", self._normalize_column_names(referenced))
                    setattr(dfl_op, "_is_expression_node", True)
                    if expression_text:
                        self._register_expression_node(expression_text, dfl_op)
                    dfl_op.set_op_id(self.op_id)
                    self.op_table[self.op_id] = dfl_op
                    self.op_id += 1
                    self.ops.append(dfl_op)
                    return dfl_op
                
                ##===----------------------------------------------------------------------===##
                ## Update Operator
                ## Set update, updated_by, target
                ## - update for column: {df_name:column_name}
                ##===----------------------------------------------------------------------===##
                if api_name in polars_update_apis:
                    args = self._resolve_call_arguments(args)
                    kwargs = self._resolve_call_keywords(kwargs)
                    target = TARGET_COL
                    update_by = UPDATE_BY_INTERNAL
                    new_names = None
                    updates = args
                    if api_name == "rename":
                        update_by = UPDATE_BY_EXTERNAL
                        target = TARGET_COL_NAME
                        columns_kw = self._consume_keyword(kwargs, "columns")
                        columns = columns_kw.value if columns_kw else None
                        
                        if isinstance(columns, ast.Dict):
                            updates = []
                            new_names = []
                            if len(columns.keys) > 0:
                                for k in columns.keys:
                                    updates.append(self.make_dfl_constant(k))
                            if len(columns.values) > 0:
                                for v in columns.values:
                                    new_names.append(self.make_dfl_constant(v))

                            updates = self.make_dfl_constant(updates)
                            new_names = self.make_dfl_constant(new_names)
                    elif api_name == "alias":
                        update_by = UPDATE_BY_EXTERNAL
                        target = TARGET_COL
                        alias_arg = args[0] if args else None
                        if isinstance(alias_arg, DFLConstant):
                            alias_const = alias_arg
                        elif self.is_ast_constant(alias_arg):
                            alias_const = self.make_dfl_constant(alias_arg)
                        else:
                            alias_const = alias_arg
                        updates = caller
                        new_names = alias_const
                        args = [alias_const] if alias_const is not None else []
                    elif api_name == "astype":
                        target = TARGET_DOM
                        updates = []
                        col_names = []
                        if len(args) == 1:
                            arg = args[0]
                            if self.is_ast_dict(arg):
                                for key in arg.keys:
                                    updates.append(key.value)
                                    col_names.append(arg.values[arg.keys.index(key)].id)
                            elif self.is_ast_name(arg):
                                col_names.append(arg.id)
                        updates = self.make_dfl_constant(updates)
                        new_names = self.make_dfl_constant(updates)
                    elif api_name in {"fillna", "fill_null", "fill_nan"}:
                        if len(args) == 1:
                            update_by = UPDATE_BY_EXTERNAL
                            new_names = self.visit(args[0])
                        updates = caller
                    else:
                        updates = args

                    dfl_op = UpdateOperator(update=updates, updated_by=update_by, target=target, col_names = new_names,
                                                    api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                    dfl_op.set_op_id(self.op_id)
                    dfl_op = self._finalize_update_operator(dfl_op, node)
                    self.op_table[self.op_id] = dfl_op
                    self.op_id += 1
                    self.ops.append(dfl_op)
                    return dfl_op
            
                ##===----------------------------------------------------------------------===##
                ## Select Operator
                ## 
                ##===----------------------------------------------------------------------===##
                if api_name in polars_select_apis:
                    if api_name == "filter":
                        target = TARGET_ROW
                        select_by = SELECT_BY_PREDICATE
                        exclude = False
                        predicate_node = args[0] if args else None
                        predicate = None
                        columns = None
                        predicate_operand = None
                        if predicate_node is not None:
                            predicate, columns, predicate_operand = self._resolve_polars_expression_argument(predicate_node)
                        dfl_op = SelectOperator(predicate=predicate, columns=columns, rows=None, bools=None, by=select_by, sort=None, exclude=exclude, target=target,
                                                api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                        if isinstance(predicate_operand, DFLNode):
                            setattr(dfl_op, "_predicate_operand", predicate_operand)
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                    if api_name == "head":
                        target = TARGET_ROW
                        select_by = SELECT_BY_POS
                        if len(args) == 0:
                            n = 5
                        else:
                            n = args.pop(0)
                        if self.is_ast_constant(n):
                            n = self.make_dfl_constant(n)
                        dfl_op = SelectOperator(predicate=None, columns=None, rows=n, bools=None, by=select_by, sort=None, exclude=False, target=target,
                                                api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                    elif api_name == "drop_duplicates":
                        target = TARGET_ROW
                        select_by = SELECT_BY_VALUE
                        exclude = True
                        columns = None
                        for kwarg in kwargs:
                            if kwarg.arg == "axis" and getattr(kwarg.value, "value", None) == 1:
                                target = TARGET_COL
                        subset_kw = self._consume_keyword(kwargs, "subset")
                        if subset_kw:
                            columns = self.make_dfl_constant(subset_kw.value)
                        dfl_op = SelectOperator(predicate=None, columns=columns, rows=None, bools=None, by=select_by, sort=None, exclude=exclude, target=target,
                                                api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                    elif api_name in {"dropna", "drop_nulls"}:
                        target = TARGET_ROW
                        select_by = SELECT_BY_VALUE
                        exclude = True
                        columns = None
                        for kwarg in kwargs:
                            if kwarg.arg == "axis" and getattr(kwarg.value, "value", None) == 1:
                                target = TARGET_COL
                        dfl_op = SelectOperator(predicate=None, columns=columns, rows=None, bools=None, by=select_by, sort=None, exclude=exclude, target=target,
                                                api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                    elif api_name == "unique":
                        target = TARGET_ROW
                        select_by = SELECT_BY_VALUE
                        exclude = True
                        columns = None
                        if args:
                            subset_arg = args[0]
                            columns = self._expression_to_constant(subset_arg)
                        subset_kw = self._consume_keyword(kwargs, "subset")
                        if subset_kw:
                            columns = self._expression_to_constant(subset_kw.value)
                        dfl_op = SelectOperator(
                            predicate=None,
                            columns=columns,
                            rows=None,
                            bools=None,
                            by=select_by,
                            sort=None,
                            exclude=exclude,
                            target=target,
                            api_name=api_name,
                            caller=caller,
                            argv=args,
                            keyword_args=kwargs,
                        )
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                    elif api_name == "drop":
                        target = TARGET_ROW
                        select_by = SELECT_BY_VALUE
                        exclude = True
                        columns = None
                        for kwarg in kwargs:
                            if kwarg.arg == "axis" and getattr(kwarg.value, "value", None) == 1:
                                target = TARGET_COL
                        dfl_op = SelectOperator(predicate=None, columns=columns, rows=None, bools=None, by=select_by, sort=None, exclude=exclude, target=target,
                                                api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                    elif api_name == "sample":
                        target = TARGET_ROW
                        select_by = SELECT_BY_RANDOM
                        exclude = False
                        columns = None
                        for kwarg in kwargs:
                            if kwarg.arg == "axis" and getattr(kwarg.value, "value", None) == 1:
                                target = TARGET_COL
                        dfl_op = SelectOperator(predicate=None, columns=columns, rows=None, bools=None, by=select_by, sort=None, exclude=exclude, target=target,
                                                api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                    elif api_name == "query":
                        target = TARGET_ROW
                        select_by = SELECT_BY_PREDICATE
                        exclude = False
                        columns = None
                        for kwarg in kwargs:
                            if kwarg.arg == "axis" and getattr(kwarg.value, "value", None) == 1:
                                target = TARGET_COL
                        predicate = self.make_dfl_constant(args[0])
                        dfl_op = SelectOperator(predicate=predicate, columns=columns, rows=None, bools=None, by=select_by, sort=None, exclude=exclude, target=target,
                                                api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                    elif api_name == "select":
                        target = TARGET_COL
                        select_by = SELECT_BY_LABEL
                        exclude = False
                        normalized_args = []
                        for arg in args:
                            if self.is_ast_list(arg):
                                normalized_args.extend(arg.elts)
                            else:
                                normalized_args.append(arg)
                        column_values = []
                        for arg in normalized_args:
                            operand = None
                            visited_result = None
                            if not self.is_ast_constant(arg):
                                try:
                                    visited_result = self.visit(arg)
                                except Exception:
                                    visited_result = None
                            if isinstance(visited_result, DFLConstant):
                                if getattr(visited_result, "_is_expression", False):
                                    resolved_node = self._resolve_expression_node(visited_result._value)
                                    operand = resolved_node if resolved_node is not None else visited_result
                                else:
                                    operand = visited_result
                            elif isinstance(visited_result, DFLNode):
                                operand = visited_result
                            elif self.is_ast_constant(arg):
                                operand = self.make_dfl_constant(arg)
                            elif self.is_ast_name(arg) and self.is_in_sym_tab(arg.id):
                                operand = self._expression_to_constant(self.symbol_table[arg.id])
                            else:
                                expr_columns = self._collect_polars_columns(arg)
                                expr_text = self._render_expression(arg)
                                operand = self._make_expression_constant(expr_text, columns=expr_columns)
                            if operand is not None:
                                column_values.append(operand)
                        columns = None
                        if column_values:
                            if any(isinstance(val, DFLNode) for val in column_values):
                                columns = column_values
                            else:
                                columns = DFLConstant(TYPE_LIST, column_values)
                        dfl_op = SelectOperator(
                            predicate=None,
                            columns=columns,
                            rows=None,
                            bools=None,
                            by=select_by,
                            sort=None,
                            exclude=exclude,
                            target=target,
                            api_name=api_name,
                            caller=caller,
                            argv=args,
                            keyword_args=kwargs,
                        )
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                    elif api_name == "get":
                        args_copy = list(node.args)
                        tmp_caller = self.op_table[caller]
                        if type(tmp_caller).__name__ == "SelectOperator":
                            if tmp_caller.columns._type == "str" or len(tmp_caller.columns._value) == "1":
                                target = TARGET_ROW
                                select_by = SELECT_BY_INDEX
                            else:
                                target = TARGET_COL
                                select_by = SELECT_BY_LABEL
                        else:
                            target = TARGET_COL
                            select_by = SELECT_BY_LABEL
                        exclude = False
                        default = None
                        columns = None
                        if len(args_copy) == 2:
                            columns = args_copy[0]
                            default = args_copy[1]
                        elif len(args_copy) == 1:
                            columns = args_copy[0]

                        columns = self.make_dfl_constant(columns) if columns is not None else None
                        dfl_op = SelectOperator(predicate=None, columns=columns, rows=None, bools=None, by=select_by, sort=None, exclude=exclude, default=default, target=target,
                                                api_name=api_name, caller=caller, argv=args_copy, keyword_args=kwargs)
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op

                ##===----------------------------------------------------------------------===##
                ## Apply Operator
                ## 
                ##===----------------------------------------------------------------------===##
                if api_name in polars_apply_apis:
                    target = TARGET_COL
                    if args is None:
                        args = list(node.args)
                    func_arg = node.args[0] if node.args else None
                    if func_arg is None and kwargs:
                        for kw in kwargs:
                            if kw.arg == "func":
                                func_arg = kw.value
                                break
                    func = self._resolve_apply_function(func_arg, caller)
                    dfl_op = ApplyOperator(func=func, target=target, api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                    dfl_op.set_op_id(self.op_id)
                    self.op_table[self.op_id] = dfl_op
                    self.op_id += 1
                    self.ops.append(dfl_op)
                    return dfl_op
                
                ##===----------------------------------------------------------------------===##
                ## Reshape Operator
                ## Set api_name, caller, target, argv, keyword_args
                ##===----------------------------------------------------------------------===##
                if api_name in polars_reshape_apis:
                    target = TARGET_DF
                    if api_name == "unstack":
                        target = TARGET_INDEX
                    dfl_op = ReshapeOperator(target=target, api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                    dfl_op.set_op_id(self.op_id)
                    self.op_table[self.op_id] = dfl_op
                    self.op_id += 1
                    self.ops.append(dfl_op)
                    return dfl_op
                ##===----------------------------------------------------------------------===##
                ## Insert Operator
                ## _fields = ("col_name", "insert")
                ##===----------------------------------------------------------------------===##
                if api_name in polars_insert_apis:
                    target = TARGET_COL
                    kwargs = list(node.keywords)
                    col_name_entries = []
                    insert_entries = []
                    for kwarg in kwargs:
                        key = kwarg.arg
                        value = kwarg.value
                        col_name_entries.append(self.make_dfl_constant(key))
                        tmp_insert = self.visit(value)
                        if tmp_insert is None:
                            tmp_insert = self._expression_to_operand(value)
                        insert_entries.append(tmp_insert)
                    argv = list(node.args)
                    for arg in argv:
                        alias_const, expr_node = self._split_alias_expression(arg)
                        value_node = expr_node if expr_node is not None else arg
                        insert_value = self.visit(value_node)
                        if insert_value is None:
                            insert_value = self._expression_to_operand(value_node)
                        col_name_entries.append(alias_const)
                        insert_entries.append(insert_value)
                    col_name = None
                    if col_name_entries:
                        col_name = self.make_dfl_constant(col_name_entries)
                    dfl_op = InsertOperator(col_name=col_name, insert=insert_entries, api_name=api_name, caller=caller, argv=argv, keyword_args=kwargs)
                    dfl_op.set_op_id(self.op_id)
                    self.op_table[self.op_id] = dfl_op
                    self.op_id += 1
                    self.ops.append(dfl_op)
                    return dfl_op
        ### if python built-in functions
        elif self.is_ast_name(node.func):
            func = node.func
            args = list(node.args)
            kwargs = list(node.keywords)
            if func.id == 'map':
                api_name = 'py_map'
                argv = self.visit_python_arguments(args)
                if len(kwargs) > 0:
                    kwargs = self.visit_keyword(kwarg)
                else:
                    kwargs = None
                target= TARGET_ROW
                in_func = args[0]
                if self.is_ast_attribute(in_func):
                    if self.is_ast_name(in_func.value):
                        func = f"{in_func.value.id}.{in_func.attr}"
                for arg in argv:
                    if isinstance(arg, DFLNode):
                        caller = arg.op_id
                dfl_op = ApplyOperator(func=func, target=target, api_name=api_name, caller=caller, argv=argv, keyword_args=kwargs)
                dfl_op.set_op_id(self.op_id)
                self.op_table[self.op_id] = dfl_op
                self.op_id += 1
                self.ops.append(dfl_op)
                return dfl_op
            elif func.id == 'len':
                api_name = 'py_len'
                argv = self.visit_python_arguments(args)
                kwargs = None
                target= TARGET_ROW
                in_func = args[0]
                if self.is_ast_attribute(in_func):
                    if self.is_ast_name(in_func.value):
                        func = f"{in_func.value.id}.{in_func.attr}"
                for arg in argv:
                    if isinstance(arg, DFLNode):
                        caller = arg.op_id
                func_on_as = [('len', caller, None)]
                dfl_op = AggregateOperator(func_on_as=func_on_as, multi_func=False, target=target, 
                                                    api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                dfl_op.set_op_id(self.op_id)
                self.op_table[self.op_id] = dfl_op
                self.op_id += 1
                self.ops.append(dfl_op)
                return dfl_op
    ##===----------------------------------------------------------------------===##
    ## Visit ast.Compare(left, ops, comparators)
    ## FIELD:
    ## - value, slice
    ##===----------------------------------------------------------------------===## 
    def visit_Compare(self, node):
        lhs = node.left
        if len(node.ops) == 1 and len(node.comparators) == 1:
            op = node.ops[0]
            api_name = self.get_comp_op(op)
            rhs = node.comparators[0]            
            if self.is_ast_subscript(lhs) or self.is_ast_attribute(lhs):
                left = self.visit(lhs)
                if self.is_ast_name(rhs):
                    rhs_id = self.get_ast_name_id(rhs)
                    if self.is_in_sym_tab(rhs_id):
                        right = self.symbol_table[rhs_id]
                        ##===----------------------------------------------------------------------===##
                        ## Update Operator
                        ## Set update, updated_by, target, left, right, op, regex
                        ## - update for column: {df_name:column_name}
                        ##===----------------------------------------------------------------------===##
                        dfl_op = UpdateOperator(left=left.op_id, right=right, op=UPDATE_OP_BUILTIN, api_name=api_name, caller=left.op_id)
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                    elif self.is_in_var_mapping(rhs_id):
                        rhs = self.var_mapping[rhs_id]
                        dfl_op = UpdateOperator(left=left.op_id, right=rhs, op=UPDATE_OP_BUILTIN, api_name=api_name, caller=left.op_id)
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                elif self.is_ast_constant(rhs):
                    rhs = self.make_dfl_constant(rhs)
                    dfl_op = UpdateOperator(left=left.op_id, right=rhs, op=UPDATE_OP_BUILTIN, api_name=api_name, caller=left.op_id)
                    dfl_op.set_op_id(self.op_id)
                    self.op_table[self.op_id] = dfl_op
                    self.op_id += 1
                    self.ops.append(dfl_op)
                    return dfl_op
                elif self.is_ast_subscript(rhs):
                    rhs = self.visit(rhs)
                    dfl_op = UpdateOperator(left=left.op_id, right=rhs.op_id, op=UPDATE_OP_BUILTIN, api_name=api_name, caller=left.op_id)
                    dfl_op.set_op_id(self.op_id)
                    self.op_table[self.op_id] = dfl_op
                    self.op_id += 1
                    self.ops.append(dfl_op)
                    return dfl_op
                elif self.is_ast_attribute(rhs):
                    rhs = self.visit(rhs)
                    dfl_op = UpdateOperator(left=left.op_id, right=rhs.op_id, op=UPDATE_OP_BUILTIN, api_name=api_name, caller=left.op_id)
                    dfl_op.set_op_id(self.op_id)
                    self.op_table[self.op_id] = dfl_op
                    self.op_id += 1
                    self.ops.append(dfl_op)
                    return dfl_op
                elif self.is_ast_bin_op(rhs):
                    rhs = self.visit(rhs)
                    dfl_op = UpdateOperator(left=left.op_id, right=rhs.op_id, op=UPDATE_OP_BUILTIN, api_name=api_name, caller=left.op_id)
                    dfl_op.set_op_id(self.op_id)
                    self.op_table[self.op_id] = dfl_op
                    self.op_id += 1
                    self.ops.append(dfl_op)
                    return dfl_op
            left_operand = self._expression_to_operand(lhs, allow_node=True)
            right_operand = self._expression_to_operand(rhs, allow_node=True)
            if isinstance(left_operand, DFLNode):
                left_ref = left_operand.op_id
                right_ref = self._operand_reference(right_operand)
                dfl_op = UpdateOperator(left=left_ref, right=right_ref, op=UPDATE_OP_BUILTIN, api_name=api_name, caller=left_ref)
                dfl_op.set_op_id(self.op_id)
                self.op_table[self.op_id] = dfl_op
                self.op_id += 1
                self.ops.append(dfl_op)
                return dfl_op
    
    ##===----------------------------------------------------------------------===##
    ## Visit ast.UnaryOp(op, operand)
    ## FIELD:
    ## - op, operand
    ##===----------------------------------------------------------------------===## 
    def visit_UnaryOp(self, node):
        op = node.op
        api_name = self.get_unary_op(op)
        operand = node.operand
        if self.is_ast_constant(operand):
            operand = self.make_dfl_constant(operand)
        else:
            operand = self.visit(operand)

        if api_name and isinstance(operand, DFLNode):
            dfl_op = UpdateOperator(updated_by=UPDATE_BY_INTERNAL, left=operand.op_id, right=None, op=UPDATE_OP_BUILTIN, api_name=api_name, caller=operand.op_id)
            dfl_op.set_op_id(self.op_id)
            self.op_table[self.op_id] = dfl_op
            self.op_id += 1
            self.ops.append(dfl_op)
            return dfl_op
        
    ##===----------------------------------------------------------------------===##
    ## Visit ast.BinOp(left, op, right)
    ## FIELD:
    ## - left, op, right
    ##===----------------------------------------------------------------------===## 
    def visit_BinOp(self, node):
        left = node.left
        api_name = self.get_bin_op(node.op)
        right = node.right
        if self.is_ast_name(left) and self.is_in_sym_tab(left.id):
            left = self.symbol_table[left.id]
        if self.is_ast_name(right) and self.is_in_sym_tab(right.id):
            right = self.symbol_table[right.id]
        
        if self.is_ast_constant(left):
            left = self.make_dfl_constant(left)
        elif isinstance(left, DFLNode):
            left = self._maybe_convert_expression_select(left)
        elif isinstance(left, (int, float, str, bool, type(None))):
            left = self._primitive_to_constant(left)
        else:
            left = self.visit(left)
            if isinstance(left, (int, float, str, bool, type(None))):
                left = self._primitive_to_constant(left)
            elif self.is_select_column(left):
                self.update_targets.append(left)

        if self.is_ast_constant(right):
            right = self.make_dfl_constant(right)
        elif isinstance(right, DFLNode):
            right = self._maybe_convert_expression_select(right)
        elif isinstance(right, (int, float, str, bool, type(None))):
            right = self._primitive_to_constant(right)
        else:
            right = self.visit(right)
            if isinstance(right, (int, float, str, bool, type(None))):
                right = self._primitive_to_constant(right)
            elif self.is_select_column(right):
                self.update_targets.append(right)

        left_is_polars_col = self._is_polars_col_operand(left)
        right_is_polars_col = self._is_polars_col_operand(right)
        
        if isinstance(left, DFLNode) and isinstance(right, DFLNode) and api_name:
            if self.is_in_op_tab(left.op_id):
                dfl_op = UpdateOperator(updated_by=UPDATE_BY_EXTERNAL, left=left.op_id, right=right.op_id, op=UPDATE_OP_BUILTIN, api_name=api_name, caller=left.op_id)
                dfl_op.set_op_id(self.op_id)
                self.op_table[self.op_id] = dfl_op
                self.op_id += 1
                self.ops.append(dfl_op)
                return dfl_op
        elif isinstance(right, DFLNode) and api_name:
            if self.is_in_op_tab(right.op_id):
                api_name = self.reverse_bin_op(api_name)
                dfl_op = UpdateOperator(updated_by=UPDATE_BY_EXTERNAL, left=left, right=right.op_id, op=UPDATE_OP_BUILTIN, api_name=api_name, caller=right.op_id)
                dfl_op.set_op_id(self.op_id)                
                self.op_table[self.op_id] = dfl_op
                self.op_id += 1
                self.ops.append(dfl_op)
                return dfl_op
        elif isinstance(left, DFLNode) and api_name:
            if self.is_in_op_tab(left.op_id):
                dfl_op = UpdateOperator(updated_by=UPDATE_BY_EXTERNAL, left=left.op_id, right=right, op=UPDATE_OP_BUILTIN, api_name=api_name, caller=left.op_id)
                dfl_op.set_op_id(self.op_id)
                self.op_table[self.op_id] = dfl_op
                self.op_id += 1
                self.ops.append(dfl_op)
                return dfl_op
        elif api_name:
            if right_is_polars_col and not left_is_polars_col:
                reversed_api = self.reverse_bin_op(api_name)
                if reversed_api:
                    api_name = reversed_api
            if isinstance(left, DFLNode):
                left_val = left.op_id
            else:
                left_val = left
            if isinstance(right, DFLNode):
                right_val = right.op_id
            else:
                right_val = right
            caller = None
            if isinstance(left, DFLNode):
                caller = left.op_id
            elif isinstance(right, DFLNode):
                caller = right.op_id
            dfl_op = UpdateOperator(
                updated_by=UPDATE_BY_EXTERNAL,
                left=left_val,
                right=right_val,
                op=UPDATE_OP_BUILTIN,
                api_name=api_name,
                caller=caller,
            )
            dfl_op.set_op_id(self.op_id)
            self.op_table[self.op_id] = dfl_op
            self.op_id += 1
            self.ops.append(dfl_op)
            return dfl_op
    
    ##===----------------------------------------------------------------------===##
    ## Visit ast.List(elts)
    ## FIELD:
    ## - elts
    ##===----------------------------------------------------------------------===## 
    def visit_List(self, node: ast.List):
        elts = []
        for e in node.elts:
            if self.is_ast_constant(e):
                e = self.make_dfl_constant(e)
                elts.append(e)
        return DFLConstant(TYPE_LIST, elts)

    ##===----------------------------------------------------------------------===##
    ## Visit ast.Attribute(value, attr)
    ## FIELD:
    ## - value, attr
    ##===----------------------------------------------------------------------===## 
    def visit_Attribute(self, node):
        value = node.value
        attribute = node.attr
        if self.is_ast_name(value) and self.is_in_sym_tab(value.id):
            if attribute in polars_attribute_apis:
                self.is_df_op = True
                api_name = f"{value.id}.{attribute}"
                if attribute == "columns":
                    target = TARGET_COL_NAME
                else:
                    target = TARGET_VALUE
                caller = self.symbol_table[node.value.id]
                dfl_op = AttributeOperator(target=target, api_name=api_name, caller=caller)
                dfl_op.set_op_id(self.op_id)
                self.op_table[self.op_id] = dfl_op
                self.op_id += 1
                self.ops.append(dfl_op)
            else:
                self.is_df_op = True
                if type(attribute) == str:
                    columns = self.make_dfl_constant(attribute)
                api_name = "attribute_selection"
                target = TARGET_COL
                by = SELECT_BY_LABEL
                exclude = False
                dfl_op = SelectOperator(predicate=None, columns=columns, rows=None, bools=None, by=by, sort=None, exclude=exclude, target=target,
                                                api_name=api_name, caller=self.symbol_table[node.value.id], argv=None, keyword_args=None)
                dfl_op.set_op_id(self.op_id)            
                self.op_table[self.op_id] = dfl_op
                self.op_id += 1
                self.ops.append(dfl_op)
            return dfl_op
        elif self.is_ast_attribute(value) and f"{value.attr}.{attribute}" in polars_attribute_apis:
            self.is_df_op = True
            api_name = f"{value.attr}.{attribute}"
            target = TARGET_VALUE
            caller = self.visit(value.value)
            dfl_op = AttributeOperator(target=target, api_name=api_name, caller=caller.op_id)
            dfl_op.set_op_id(self.op_id)
            self.op_table[self.op_id] = dfl_op
            self.op_id += 1
            self.ops.append(dfl_op)
            return dfl_op
        elif self.is_ast_subscript(value):
            self.is_df_op = True
            api_name = "attribute_selection"
            target = TARGET_COL
            by = SELECT_BY_LABEL
            exclude = False
            caller = self.visit(value)
            if type(attribute) == str:
                columns = self.make_dfl_constant(attribute)
            dfl_op = SelectOperator(predicate=None, columns=columns, rows=None, bools=None, by=by, sort=None, exclude=exclude, target=target,
                                    api_name=api_name, caller=caller.op_id, argv=None, keyword_args=None)
            dfl_op.set_op_id(self.op_id)
            self.op_table[self.op_id] = dfl_op
            self.op_id += 1
            self.ops.append(dfl_op)
            return dfl_op
        else:
            return DFLConstant(TYPE_STRING, self._render_expression(node))
    

    ##===----------------------------------------------------------------------===##
    ## Visit ast.Subscript(value, slice, ctx)
    ## FIELD:
    ## - value, slice
    ##===----------------------------------------------------------------------===## 
    def visit_Subscript(self, node):
        value = node.value
        slice_expr = node.slice
        api_name = None
        caller = None
        ##===----------------------------------------------------------------------===##
        ## Select Operator
        ## Set predicate, columns, rows, bools, by, sort, exclude
        ##===----------------------------------------------------------------------===##
        # Determine the caller (DataFrame)
        if self.is_ast_name(value) and self.is_in_sym_tab(node.value.id):
            caller = self.symbol_table[node.value.id]
        elif self.is_ast_name(value):
            # Handle case where the DataFrame might be the result of a previous operation
            caller = node.value.id
        elif self.is_ast_attribute(value) and self.is_ast_name(value.value) and self.is_in_sym_tab(value.value.id):
            caller = self.symbol_table[value.value.id]
            api_name = value.attr
        elif self.is_ast_attribute(value) and self.is_ast_name(value.value):
            # Handle case where the DataFrame might be the result of a previous operation
            caller = value.value.id
            api_name = value.attr
        elif self.is_ast_call(value):
            caller =self.visit(value)
        
        # Handle case where caller is a DFLNode (result of previous operation)
        if isinstance(caller, DFLNode):
            caller = caller.op_id
        
        if caller is not None and api_name is None:
            if self.is_ast_constant(slice_expr):
                self.is_df_op = True
                columns = self.make_dfl_constant(slice_expr)
                api_name = "subscript_selection"
                target = TARGET_COL
                by = SELECT_BY_LABEL
                exclude = False
                dfl_op = SelectOperator(predicate=None, columns=columns, rows=None, bools=None, by=by, sort=None, exclude=exclude, target=target,
                                            api_name=api_name, caller=caller, argv=None, keyword_args=None)
                dfl_op.set_op_id(self.op_id)
                self.op_table[self.op_id] = dfl_op
                self.op_id += 1
                self.ops.append(dfl_op)
                return dfl_op
            elif self.is_ast_list(slice_expr):
                self.is_df_op = True
                columns = self.make_dfl_constant(slice_expr)
                api_name = "subscript_selection"
                target = TARGET_COL
                by = SELECT_BY_LABEL
                exclude = False
                dfl_op = SelectOperator(predicate=None, columns=columns, rows=None, bools=None, by=by, sort=None, exclude=exclude, target=target,
                                            api_name=api_name, caller=caller, argv=None, keyword_args=None)
                dfl_op.set_op_id(self.op_id)
                self.op_table[self.op_id] = dfl_op
                self.op_id += 1
                self.ops.append(dfl_op)
                return dfl_op
            elif self.is_ast_compare(slice_expr):
                self.is_df_op = True
                api_name = "subscript_selection"
                target = TARGET_ROW
                by = SELECT_BY_BOOL
                bools = self.visit(slice_expr)
                LOGGER.debug("Boolean subscript resolved to %s", bools)
                exclude = False
                dfl_op = SelectOperator(predicate=None, columns=None, rows=None, bools=bools.op_id, by=by, sort=None, exclude=exclude, target=target,
                                            api_name=api_name, caller=caller, argv=None, keyword_args=None)
                dfl_op.set_op_id(self.op_id)
                self.op_table[self.op_id] = dfl_op
                self.op_id += 1
                self.ops.append(dfl_op)
                return dfl_op
            elif self.is_ast_call(slice_expr):
                self.is_df_op = True
                api_name = "subscript_selection"
                target = TARGET_ROW
                by = SELECT_BY_BOOL
                bools = self.visit(slice_expr)
                exclude = False
                dfl_op = SelectOperator(predicate=None, columns=None, rows=None, bools=bools.op_id, by=by, sort=None, exclude=exclude, target=target,
                                            api_name=api_name, caller=caller, argv=None, keyword_args=None)
                dfl_op.set_op_id(self.op_id)
                self.op_table[self.op_id] = dfl_op
                self.op_id += 1
                self.ops.append(dfl_op)
                return dfl_op
            elif self.is_ast_unary_op(slice_expr):
                self.is_df_op = True
                api_name = "subscript_selection"
                target = TARGET_ROW
                by = SELECT_BY_BOOL
                bools = self.visit(slice_expr)
                exclude = False
                dfl_op = SelectOperator(predicate=None, columns=None, rows=None, bools=bools.op_id, by=by, sort=None, exclude=exclude, target=target,
                                            api_name=api_name, caller=caller, argv=None, keyword_args=None)
                dfl_op.set_op_id(self.op_id)
                self.op_table[self.op_id] = dfl_op
                self.op_id += 1
                self.ops.append(dfl_op)
                return dfl_op
            elif self.is_ast_bin_op(slice_expr):
                self.is_df_op = True
                api_name = "subscript_selection"
                target = TARGET_ROW
                by = SELECT_BY_BOOL
                bools = self.visit(slice_expr)
                exclude = False
                dfl_op = SelectOperator(predicate=None, columns=None, rows=None, bools=bools.op_id, by=by, sort=None, exclude=exclude, target=target,
                                            api_name=api_name, caller=caller, argv=None, keyword_args=None)
                dfl_op.set_op_id(self.op_id)
                self.op_table[self.op_id] = dfl_op
                self.op_id += 1
                self.ops.append(dfl_op)
                return dfl_op
            
            elif self.is_ast_attribute(slice_expr):
                raise NotImplementedError("attribute in subscription e.g., df = df[df.columns] is not implemented yet")
            elif self.is_ast_subscript(slice_expr):
                if self.is_ast_attribute(slice_expr.value):
                    return self.visit(slice_expr.value)
                    
            elif self.is_ast_name(slice_expr) and self.is_in_sym_tab(slice_expr.id):
                self.is_df_op = True
                api_name = "subscript_selection"
                target = TARGET_COL
                LOGGER.debug("Resolving subscript via symbol table entry %s", self.symbol_table[slice_expr.id])
                if isinstance(self.op_table[self.symbol_table[slice_expr.id]], UpdateOperator):
                    bools = self.op_table[self.symbol_table[slice_expr.id]].op_id
                    by = SELECT_BY_BOOL
                exclude = False
                dfl_op = SelectOperator(predicate=None, columns=None, rows=None, bools=bools, by=by, sort=None, exclude=exclude, target=target,
                                            api_name=api_name, caller=caller, argv=None, keyword_args=None)
                dfl_op.set_op_id(self.op_id)
                self.op_table[self.op_id] = dfl_op
                self.op_id += 1
                self.ops.append(dfl_op)
                return dfl_op
        elif caller is not None:
            if api_name in polars_attribute_apis and self.is_ast_constant(slice_expr):
                if slice_expr.value == 0:
                    target = TARGET_ROW
                elif slice_expr.value == 1:
                    target = TARGET_COL
                else:
                    raise ValueError("Incorrect target for attribute operator: expected 0 or 1")
                dfl_op = AttributeOperator(target=target, api_name=api_name, caller=caller)
                dfl_op.set_op_id(self.op_id)
                self.op_table[self.op_id] = dfl_op
                self.op_id += 1
                self.ops.append(dfl_op)

            if self.is_ast_tuple(slice_expr) and api_name == "iloc":
                row_slice = slice_expr.elts[0]
                col_slice = slice_expr.elts[1]
                by = SELECT_BY_POS
                target = TARGET_DF
                row_slice_lower = None
                row_slice_upper = None
                col_slice_lower = None
                col_slice_upper = None
                if row_slice.lower:
                    if self.is_ast_constant(row_slice.lower):
                        row_slice_lower = self.make_dfl_constant(row_slice.lower)
                    elif self.is_ast_unary_op(row_slice.lower):
                        row_slice_lower = self.make_dfl_constant(row_slice.lower)
                if row_slice.upper:
                    if self.is_ast_constant(row_slice.upper):
                        row_slice_upper = self.make_dfl_constant(row_slice.upper)
                    elif self.is_ast_unary_op(row_slice.upper):
                        row_slice_upper = self.make_dfl_constant(row_slice.upper)
                if col_slice.lower:
                    if self.is_ast_constant(col_slice.lower):
                        col_slice_lower = self.make_dfl_constant(col_slice.lower)
                    elif self.is_ast_unary_op(col_slice.lower):
                        col_slice_lower = self.make_dfl_constant(col_slice.lower)
                if col_slice.upper:
                    if self.is_ast_constant(col_slice.upper):
                        col_slice_upper = self.make_dfl_constant(col_slice.upper)
                    elif self.is_ast_unary_op(col_slice.upper):
                        col_slice_upper = self.make_dfl_constant(col_slice.upper)
                exclude = False
                dfl_op = SelectOperator(predicate=None, columns=(col_slice_lower, col_slice_upper), rows=(row_slice_lower, row_slice_upper), bools=None, by=by, sort=None, exclude=exclude, target=target,
                                            api_name=api_name, caller=caller, argv=None, keyword_args=None)
                dfl_op.set_op_id(self.op_id)
                self.op_table[self.op_id] = dfl_op
                self.op_id += 1
                self.ops.append(dfl_op)
                return dfl_op
            if self.is_ast_tuple(slice_expr):
                self.is_df_op = True
                target = None
                by = SELECT_BY_LABEL
                exclude = False
                
                # Extract row and column selectors from the tuple
                row_selector = slice_expr.elts[0]  # First element (usually :)
                col_selector = slice_expr.elts[1]  # Second element (column list)
                
                # Process row selector
                rows = None
                if self.is_ast_constant(row_selector):
                    rows = self.make_dfl_constant(row_selector)
                    target = TARGET_ROW
                
                # Process column selector
                columns = None
                if self.is_ast_list(col_selector) or self.is_ast_constant(col_selector):
                    columns = self.make_dfl_constant(col_selector)
                    if target is not None:
                        target = TARGET_VALUE
                    else:
                        target = TARGET_COL
                
                dfl_op = SelectOperator(predicate=None, columns=columns, rows=rows, bools=None, by=by, sort=None, exclude=exclude, target=target,
                                            api_name=api_name, caller=caller, argv=None, keyword_args=None)
                dfl_op.set_op_id(self.op_id)
                self.op_table[self.op_id] = dfl_op
                self.op_id += 1
                self.ops.append(dfl_op)
                return dfl_op

    def visit_Assign(self, node):
        rhs = node.value
        self.visit(rhs)
        lhs = [target for target in node.targets]
        if len(lhs) == 1:
            lhs = lhs[0]
            if not self.ops:
                if isinstance(lhs, ast.Name):
                    self.var_mapping[lhs.id] = DFLVar(lhs.id)
                elif self.is_ast_attribute(lhs):
                    if self.is_ast_name(lhs.value) and self.is_in_sym_tab(lhs.value.id) and lhs.attr == "columns":
                        caller = self.symbol_table[lhs.value.id]
                        target = TARGET_COL_NAME
                        updated_by = UPDATE_BY_EXTERNAL
                        if self.is_ast_list(rhs):
                            update = self.make_dfl_constant(rhs)
                        dfl_op = UpdateOperator(update=update, updated_by= updated_by,target=target, api_name="attribute_column_rename", caller=caller)
                        dfl_op.set_op_id(self.op_id-1)
                        self.op_table[self.op_id-1] = dfl_op
                        if self.ops:
                            self.ops[-1] = dfl_op
                        else:
                            self.ops.append(dfl_op)
                        self.symbol_table[self.lhs_name] = self.op_id-1
            else:
                if isinstance(lhs, ast.Name):
                    self.lhs_name = lhs.id
                    self.symbol_table[self.lhs_name] = self.op_id - 1
                elif self.is_ast_subscript(lhs):
                    lhs_op = self.visit(lhs)
                    if self.is_ast_name(lhs.value) and self.is_ast_constant(lhs.slice):
                        self.lhs_name = lhs.value.id
                        if lhs_op is not None and self.is_select_column(lhs_op):
                            updated_columns = set()
                            for op in self.update_targets:
                                if self.is_dfl_constant(op.columns):
                                    updated_columns.add(op.columns._value)

                            if len(updated_columns) == 1:
                                if self.is_dfl_constant(lhs_op.columns) and lhs_op.columns._value == updated_columns.pop():
                                    dfl_op = UpdateOperator(update=op.columns, updated_by=self.op_id-2, target=TARGET_COL, api_name="subscript_update", caller=op.caller, argv=None, keyword_args=None)
                                    dfl_op.set_op_id(self.op_id - 1)
                                    self.op_table[self.op_id] = dfl_op
                                    self.ops[-1] = dfl_op
                                    self.symbol_table[self.lhs_name] = self.op_id -1
                                else:
                                    dfl_op = InsertOperator(col_name=self.make_dfl_constant(lhs_op.columns._value), insert=self.ops[-2].op_id, api_name="subscript_insert", caller=lhs_op.caller, argv=None, keyword_args=None)
                                    dfl_op.set_op_id(self.op_id - 1)
                                    self.op_table[self.op_id] = dfl_op
                                    self.ops[-1] = dfl_op
                                    self.symbol_table[self.lhs_name] = self.op_id -1
                            else:
                                if lhs_op.columns._value in updated_columns:
                                    dfl_op = UpdateOperator(update=op.columns, updated_by=self.op_id-2, target=TARGET_COL, api_name="subscript_update", caller=op.caller, argv=None, keyword_args=None)
                                    dfl_op.set_op_id(self.op_id - 1)
                                    self.op_table[self.op_id] = dfl_op
                                    self.ops[-1] = dfl_op
                                    self.symbol_table[self.lhs_name] = self.op_id -1
                                else:
                                    dfl_op = InsertOperator(col_name=self.make_dfl_constant(lhs_op.columns._value), insert=self.ops[-2].op_id, api_name="subscript_insert", caller=lhs_op.caller, argv=None, keyword_args=None)
                                    dfl_op.set_op_id(self.op_id - 1)
                                    self.op_table[self.op_id] = dfl_op
                                    self.ops[-1] = dfl_op
                                    self.symbol_table[self.lhs_name] = self.op_id -1
                    elif lhs_op is not None and lhs_op.api_name in ["iloc", "loc"]:
                        self.lhs_name = lhs.value.value.id
                        
                        rhs_updated_rows = set()
                        rhs_updated_cols = set()
                        lhs_updated_rows = set()
                        lhs_updated_cols = set()
                        for op in self.ops:
                            if op.api_name in ["iloc", "loc"]:
                                if self.is_dfl_constant(op.columns):
                                    rhs_updated_cols.add(op.columns[0])
                                    rhs_updated_cols.add(op.columns[1])
                                if self.is_dfl_constant(op.rows):
                                    rhs_updated_rows.add(op.rows[0])
                                    rhs_updated_rows.add(op.rows[1])
                            break
                        for op in self.update_targets:
                            if self.is_dfl_constant(op.columns):
                                lhs_updated_cols.add(op.columns[0])
                                lhs_updated_cols.add(op.columns[1])
                            if self.is_dfl_constant(op.rows):
                                lhs_updated_rows.add(op.rows[0])
                                lhs_updated_rows.add(op.rows[1])
                        if rhs_updated_rows == lhs_updated_rows and rhs_updated_cols == lhs_updated_cols:
                            dfl_op = UpdateOperator(updated_by=self.ops[-1].op_id, target=TARGET_VALUE, api_name=lhs_op.api_name, caller=lhs_op.caller, argv=None, keyword_args=None)
                            dfl_op.set_op_id(self.op_id - 1)
                            self.op_table[self.op_id - 1] = dfl_op
                            self.ops[-1] = dfl_op
                            self.symbol_table[self.lhs_name] = self.op_id -1
                        else:
                            dfl_op = InsertOperator(col_name=self.make_dfl_constant(lhs_op.columns._value), insert=self.ops[-1].op_id, api_name="subscript_insert", caller=lhs_op.caller, argv=None, keyword_args=None)
                            dfl_op.set_op_id(self.op_id - 1)
                            self.op_table[self.op_id-1] = dfl_op
                            self.ops[-1] = dfl_op
                            self.symbol_table[self.lhs_name] = self.op_id -1

                    self.update_targets.clear()

    def visit_Expr(self, node):
        if self.is_ast_call(node.value) and self.is_ast_name(node.value.func) and node.value.func.id == "print":
            for i, arg in enumerate(node.value.args):
                if self.is_ast_name(arg) and self.is_in_sym_tab(arg.id):
                    node.value.args[i] = DFLDFInstance(self.symbol_table[arg.id])
                    LOGGER.debug(type(node.value.args[i]))
        LOGGER.debug("AST dump:\n%s", ast.dump(node, indent=4))

    def visit_Delete(self, node):
        del_targets = node.targets
        df_ops = []
        for del_target in del_targets:
            tmp_op = self.visit(del_target)
            if isinstance(tmp_op, DFLNode):
                df_ops.append(tmp_op)
        LOGGER.debug("Delete targets resolved to %s", df_ops)
        if df_ops:
            if len(df_ops) == 1:
                target = df_ops[0].target
                if df_ops[0].target == TARGET_COL:
                    select_by = SELECT_BY_LABEL
                exclude = True
                kwargs = None
                columns = df_ops[0].columns
                api_name = "py_del"
                caller = df_ops[0].caller
                args = None
                dfl_op = SelectOperator(predicate=None, columns=columns, rows=None, bools=None, by=select_by, sort=None, exclude=exclude, target=target,
                                        api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                dfl_op.set_op_id(self.op_id)
                self.op_table[self.op_id] = dfl_op
                self.op_id += 1
                self.ops.append(dfl_op)
                return dfl_op
