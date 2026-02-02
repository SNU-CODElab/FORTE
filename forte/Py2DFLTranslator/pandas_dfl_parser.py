import ast

from IR.DFL import (
    AggregateOperator,
    ApplyOperator,
    AttributeOperator,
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
from .pandas_dfl_mapping import (
    AGG_OP,
    APPLY_OP,
    ATTRIBUTE_OP,
    CONSTRUCT_OP,
    GROUPBY_OP,
    INSERT_OP,
    JOIN_OP,
    READ_OP,
    RESHAPE_OP,
    SELECT_OP,
    SORT_OP,
    UPDATE_OP,
)

pandas_read_apis = READ_OP
pandas_update_apis = UPDATE_OP
pandas_construct_apis = CONSTRUCT_OP
pandas_groupby_apis = GROUPBY_OP
pandas_aggregate_apis = AGG_OP
pandas_sort_apis = SORT_OP
pandas_join_apis = JOIN_OP
pandas_select_apis = SELECT_OP
pandas_attribute_apis = ATTRIBUTE_OP
pandas_apply_apis = APPLY_OP
pandas_reshape_apis = RESHAPE_OP
pandas_insert_apis = INSERT_OP

class PandasStmtExprVisitor(BaseStmtExprVisitor):
    IO_FUNCTION_IDS = {"print", "input", "open"}

    def __init__(self, library):
        super().__init__(library)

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

    def _normalize_column_names(self, value):
        """Return a flat list of column-name strings gathered from a value."""
        names = []

        def add(val):
            if val is None:
                return
            # Resolve integer op identifiers back to nodes when possible
            if isinstance(val, int) and val in self.op_table:
                val = self.op_table[val]
            if isinstance(val, DFLNode):
                add(getattr(val, "columns", None))
                return
            if isinstance(val, DFLConstant):
                add(getattr(val, "_value", None))
                return
            if isinstance(val, str):
                names.append(val)
                return
            if isinstance(val, (list, tuple, set)):
                for entry in val:
                    add(entry)

        add(value)
        # Preserve insertion order while dropping duplicates
        seen = set()
        ordered = []
        for name in names:
            if name in seen:
                continue
            seen.add(name)
            ordered.append(name)
        return ordered

    def _columns_to_constant(self, names):
        """Convert a list of column names to a DFLConstant."""
        if not names:
            return None
        if len(names) == 1:
            return self.make_dfl_constant(names[0])
        return DFLConstant(TYPE_LIST, [self.make_dfl_constant(name) for name in names])

    def _record_columns(self, dfl_op, *sources):
        """Attach referenced column names to an operator if not already set."""
        if getattr(dfl_op, "columns", None) is not None:
            return
        names = []
        for source in sources:
            names.extend(self._normalize_column_names(source))
        const = self._columns_to_constant(names)
        if const is not None:
            dfl_op.columns = const

    def _inherit_bool_columns(self, dfl_op, bools):
        """Copy columns from a boolean-producing node into a SelectOperator when available."""
        if getattr(dfl_op, "columns", None) is not None:
            return
        source = None
        if isinstance(bools, DFLNode):
            source = bools
        elif isinstance(bools, int) and bools in self.op_table:
            source = self.op_table[bools]
        if source is not None:
            cols = getattr(source, "columns", None)
            if cols is not None:
                dfl_op.columns = cols

    def _call_name_from_node(self, node):
        """Return dotted name for a callable AST node."""
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            base = self._call_name_from_node(node.value)
            return f"{base}.{node.attr}" if base else node.attr
        return None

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

    def _build_aggregate_entry(self, func_node, on, as_name, caller):
        """Create a (func, on, as_name) tuple resolving python functions to FunctionOperator."""
        if func_node is None:
            return None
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
        # instance function call
        if isinstance(node.func, ast.Attribute):
            # when caller is pandas library,
            # Set api_name, caller, argv, keyword_args
            if self.is_ast_name(node.func.value) and node.func.value.id == self.library:
                self.is_df_op = True
                api_name = node.func.attr
                args, kwargs = self._clone_call_args(node)
                caller = self.library

                ##===----------------------------------------------------------------------===##
                ## Read Operator
                ## Set path, all_columns, used_columns, column_names, target
                ##===----------------------------------------------------------------------===##
                if api_name in pandas_read_apis:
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
                if api_name in pandas_construct_apis:
                    value = None
                    all_columns = None
                    used_columns = None
                    column_names = None
                    target = None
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
                            for val in args[0].values:
                                if self.is_ast_list(val):
                                    for v in val.elts:
                                        if self.is_ast_name(v):
                                            if v.id in self.symbol_table:
                                                values.append(self.symbol_table[v.id])
                                            else:
                                                tmp_res = self.visit(v)
                                                if tmp_res is not None:
                                                    values.append(tmp_res)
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
                    if value is not None and target is not None:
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
                if api_name in pandas_update_apis:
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
                        self._record_columns(dfl_op, update)
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                    
                ##===----------------------------------------------------------------------===##
                ## Join Operator
                ## Set left, right, on, how, target, api_name, caller, argv, keyword_args
                ##===----------------------------------------------------------------------===##
                if api_name in pandas_join_apis:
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
                                        elif arg.id in self.var_mapping:
                                            tmp_args.append(self.var_mapping[arg.id])
                                        else:
                                            # Fix: Preserve variable reference as DFLVar for variables
                                            # not in symbol_table (e.g., function call results)
                                            tmp_args.append(DFLVar(arg.id))
                                    elif self.is_ast_constant(arg):
                                        tmp_args.append(self.make_dfl_constant(arg))
                                    else:
                                        visited = self.visit(arg)
                                        if visited is not None:
                                            tmp_args.append(visited)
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
            # when caller is df instance,
            # Set api_name, caller, argv, keyword_args
            elif self.is_ast_name(node.func.value) and node.func.value.id in self.symbol_table:
                self.is_df_op = True
                api_name = node.func.attr
                args, kwargs = self._clone_call_args(node)
                caller = self.symbol_table[node.func.value.id]
            elif self.is_ast_call(node.func.value):
                inner_result = self.visit(node.func.value)
                if inner_result is not None and isinstance(inner_result, DFLNode):
                    self.is_df_op = True
                    api_name = node.func.attr
                    args, kwargs = self._clone_call_args(node)
                    caller = inner_result.op_id
                else:
                    return None
            elif self.is_ast_attribute(node.func.value):
                if f"{node.func.value.attr}.{node.func.attr}" in pandas_update_apis or f"{node.func.value.attr}.{node.func.attr}" in pandas_attribute_apis:
                    inner_result = self.visit(node.func.value.value)
                    if inner_result is not None and isinstance(inner_result, DFLNode):
                        self.is_df_op = True
                        api_name = f"{node.func.value.attr}.{node.func.attr}"
                        args, kwargs = self._clone_call_args(node)
                        if isinstance(node.args, ast.List):
                            args = self.make_dfl_constant(node.args)
                        else:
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
                    if inner_result is not None and isinstance(inner_result, DFLNode):
                        self.is_df_op = True
                        api_name = node.func.attr
                        args = self.make_dfl_constant(node.args)
                        kwargs = list(node.keywords)
                        caller = inner_result.op_id

            elif self.is_ast_subscript(node.func.value):
                inner_result = self.visit(node.func.value)
                if inner_result is not None and isinstance(inner_result, DFLNode):
                    self.is_df_op = True
                    api_name = node.func.attr
                    # Fix: Properly resolve variable references in arguments (e.g., isin(var_name))
                    args, kwargs = self._clone_call_args(node)
                    resolved_args = []
                    for arg in args:
                        if self.is_ast_name(arg) and arg.id in self.symbol_table:
                            resolved_args.append(self.symbol_table[arg.id])
                        elif self.is_ast_name(arg) and arg.id in self.var_mapping:
                            resolved_args.append(self.var_mapping[arg.id])
                        elif self.is_ast_name(arg):
                            # Variable not in symbol_table or var_mapping - preserve as DFLVar
                            resolved_args.append(DFLVar(arg.id))
                        elif self.is_ast_constant(arg):
                            resolved_args.append(self.make_dfl_constant(arg))
                        elif self.is_ast_list(arg):
                            resolved_args.append(self.make_dfl_constant(arg))
                        else:
                            visited = self.visit(arg)
                            if visited is not None:
                                resolved_args.append(visited)
                            else:
                                resolved_args.append(arg)
                    args = resolved_args if resolved_args else self.make_dfl_constant(node.args)
                    caller = inner_result.op_id
            elif self.is_ast_bin_op(node.func.value):
                inner_result = self.visit(node.func.value)
                if inner_result is not None and isinstance(inner_result, DFLNode):
                    self.is_df_op = True
                    api_name = node.func.attr
                    args, kwargs = self._clone_call_args(node)
                    caller = inner_result.op_id

            if 'api_name' in locals() and 'caller' in locals():
                ##===----------------------------------------------------------------------===##
                ## Groupby Operator
                ## Set groupby, sort, api_name, caller, target, argv, keyword_args
                ##===----------------------------------------------------------------------===##
                if api_name in pandas_groupby_apis:
                    sort = None
                    for kwarg in kwargs:
                        if kwarg.arg == "sort":
                            if self.is_ast_constant(kwarg.value):
                                sort = self.make_dfl_constant(kwarg.value)
                    if isinstance(args, DFLConstant):
                        groupby = args
                        dfl_op = GroupByOperator(groupby=groupby, sort=sort, target=TARGET_ROW, 
                                                       api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                        self._record_columns(dfl_op, groupby)
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                    elif self.is_ast_list(args[0]):
                        groupby = self.visit(args[0])
                        dfl_op = GroupByOperator(groupby=groupby, sort=sort, target=TARGET_ROW, 
                                                       api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                        self._record_columns(dfl_op, groupby)
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                    elif self.is_ast_constant(args[0]):
                        groupby = self.make_dfl_constant(args[0])
                        dfl_op = GroupByOperator(groupby=groupby, sort=sort, target=TARGET_ROW, 
                                                       api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                        self._record_columns(dfl_op, groupby)
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                ##===----------------------------------------------------------------------===##
                ## Aggregate Operator
                ## Set func_on_as, multi_func, api_name, caller, target, argv, keyword_args
                ##===----------------------------------------------------------------------===##
                if api_name in pandas_aggregate_apis:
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
                            entry = self._build_aggregate_entry(arg, caller, None, caller)
                            if entry:
                                func_on_as.append(entry)
                    elif len(args) == 0:
                        # Check if any kwargs contain NamedAgg calls
                        has_named_agg = any(
                            self.is_ast_call(kw.value) and
                            self.is_ast_attribute(kw.value.func) and
                            kw.value.func.attr == "NamedAgg"
                            for kw in kwargs if kw.arg != "axis"
                        )
                        if has_named_agg or len(kwargs) > 1:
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
                    if len(func_on_as) > 1:
                        multi_func = True

                    dfl_op = AggregateOperator(func_on_as=func_on_as, multi_func=multi_func, target=target, 
                                                    api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                    ons = []
                    for entry in func_on_as:
                        try:
                            _, on_val, _ = entry
                            ons.append(on_val)
                        except Exception:
                            continue
                    self._record_columns(dfl_op, ons)
                    dfl_op.set_op_id(self.op_id)
                    self.op_table[self.op_id] = dfl_op
                    self.op_id += 1
                    self.ops.append(dfl_op)
                    return dfl_op
                
                ##===----------------------------------------------------------------------===##
                ## Sort Operator
                ## Set sort_by, order, api_name, caller, target, argv, keyword_args
                ##===----------------------------------------------------------------------===##
                if api_name in pandas_sort_apis:
                    sort_by = None
                    order = None
                    target = None

                    if args:
                        first_arg = args[0]
                        if self.is_ast_list(first_arg):
                            sort_by = self.visit(first_arg)
                        elif self.is_ast_constant(first_arg):
                            sort_by = self.make_dfl_constant(first_arg)

                    by_kw = self._consume_keyword(kwargs, "by")
                    if by_kw:
                        sort_by = by_kw.value
                        if self.is_ast_constant(sort_by) or self.is_ast_list(sort_by):
                            sort_by = self.make_dfl_constant(sort_by)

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
                    self._record_columns(dfl_op, sort_by)
                    dfl_op.set_op_id(self.op_id)
                    self.op_table[self.op_id] = dfl_op
                    self.op_id += 1
                    self.ops.append(dfl_op)
                    return dfl_op
                
                ##===----------------------------------------------------------------------===##
                ## Join Operator
                ## Set left, right, on, how, target, api_name, caller, argv, keyword_args
                ##===----------------------------------------------------------------------===##
                if api_name in pandas_join_apis:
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
                        self._record_columns(dfl_op, on, l_on, r_on)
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
                if api_name in pandas_update_apis:
                    target = TARGET_COL
                    update_by = UPDATE_BY_INTERNAL
                    new_names = None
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
                    elif api_name == "fillna":
                        if len(args) == 1:
                            update_by = UPDATE_BY_EXTERNAL
                            new_names = self.visit(args[0])
                        updates = caller
                    else:
                        updates = args

                    dfl_op = UpdateOperator(update=updates, updated_by=update_by, target=target, col_names = new_names,
                                                        api_name=api_name, caller=caller, argv=args, keyword_args=kwargs)
                    self._record_columns(dfl_op, updates, new_names)
                    dfl_op.set_op_id(self.op_id)
                    self.op_table[self.op_id] = dfl_op
                    self.op_id += 1
                    self.ops.append(dfl_op)
                    return dfl_op
            
                ##===----------------------------------------------------------------------===##
                ## Select Operator
                ## 
                ##===----------------------------------------------------------------------===##
                if api_name in pandas_select_apis:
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
                    elif api_name == "dropna":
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
                if api_name in pandas_apply_apis:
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
                if api_name in pandas_reshape_apis:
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
                if api_name in pandas_insert_apis:
                    target = TARGET_COL
                    kwargs = list(node.keywords)
                    col_name = []
                    insert = []
                    for kwarg in kwargs:
                        key = kwarg.arg
                        value = kwarg.value
                        col_name.append(self.make_dfl_constant(key))
                        tmp_insert = self.visit(value)
                        insert.append(tmp_insert)
                    col_name = self.make_dfl_constant(col_name)
                    argv = list(node.args)
                    dfl_op = InsertOperator(col_name=col_name, insert=insert, api_name=api_name, caller=caller, argv=argv, keyword_args=kwargs)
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
                caller = None
                for arg in argv:
                    if isinstance(arg, DFLNode):
                        caller = arg.op_id
                if caller is None:
                    return None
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
                if not isinstance(left, DFLNode) or not hasattr(left, 'op_id'):
                    return None
                if self.is_ast_name(rhs):
                    rhs_id = self.get_ast_name_id(rhs)
                    if self.is_in_sym_tab(rhs_id):
                        right = self.symbol_table[rhs_id]
                        dfl_op = UpdateOperator(left=left.op_id, right=right, op=UPDATE_OP_BUILTIN, api_name=api_name, caller=left.op_id)
                        self._record_columns(dfl_op, left)
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                    elif self.is_in_var_mapping(rhs_id):
                        rhs = self.var_mapping[rhs_id]
                        dfl_op = UpdateOperator(left=left.op_id, right=rhs, op=UPDATE_OP_BUILTIN, api_name=api_name, caller=left.op_id)
                        self._record_columns(dfl_op, left)
                        dfl_op.set_op_id(self.op_id)
                        self.op_table[self.op_id] = dfl_op
                        self.op_id += 1
                        self.ops.append(dfl_op)
                        return dfl_op
                elif self.is_ast_constant(rhs):
                    rhs = self.make_dfl_constant(rhs)
                    dfl_op = UpdateOperator(left=left.op_id, right=rhs, op=UPDATE_OP_BUILTIN, api_name=api_name, caller=left.op_id)
                    self._record_columns(dfl_op, left)
                    dfl_op.set_op_id(self.op_id)
                    self.op_table[self.op_id] = dfl_op
                    self.op_id += 1
                    self.ops.append(dfl_op)
                    return dfl_op
                elif self.is_ast_subscript(rhs):
                    rhs = self.visit(rhs)
                    if not isinstance(rhs, DFLNode) or not hasattr(rhs, 'op_id'):
                        return None
                    dfl_op = UpdateOperator(left=left.op_id, right=rhs.op_id, op=UPDATE_OP_BUILTIN, api_name=api_name, caller=left.op_id)
                    self._record_columns(dfl_op, left, rhs)
                    dfl_op.set_op_id(self.op_id)
                    self.op_table[self.op_id] = dfl_op
                    self.op_id += 1
                    self.ops.append(dfl_op)
                    return dfl_op
                elif self.is_ast_attribute(rhs):
                    rhs = self.visit(rhs)
                    if not isinstance(rhs, DFLNode) or not hasattr(rhs, 'op_id'):
                        return None
                    dfl_op = UpdateOperator(left=left.op_id, right=rhs.op_id, op=UPDATE_OP_BUILTIN, api_name=api_name, caller=left.op_id)
                    self._record_columns(dfl_op, left, rhs)
                    dfl_op.set_op_id(self.op_id)
                    self.op_table[self.op_id] = dfl_op
                    self.op_id += 1
                    self.ops.append(dfl_op)
                    return dfl_op
                elif self.is_ast_bin_op(rhs):
                    rhs = self.visit(rhs)
                    if not isinstance(rhs, DFLNode) or not hasattr(rhs, 'op_id'):
                        return None
                    dfl_op = UpdateOperator(left=left.op_id, right=rhs.op_id, op=UPDATE_OP_BUILTIN, api_name=api_name, caller=left.op_id)
                    self._record_columns(dfl_op, left, rhs)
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
            self._record_columns(dfl_op, operand)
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
            left = left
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
            right = right
        elif isinstance(right, (int, float, str, bool, type(None))):
            right = self._primitive_to_constant(right)
        else:
            right = self.visit(right)
            if isinstance(right, (int, float, str, bool, type(None))):
                right = self._primitive_to_constant(right)
            elif self.is_select_column(right):
                self.update_targets.append(right)
        
        if isinstance(left, DFLNode) and isinstance(right, DFLNode) and api_name:
            if self.is_in_op_tab(left.op_id):
                dfl_op = UpdateOperator(updated_by=UPDATE_BY_EXTERNAL, left=left.op_id, right=right.op_id, op=UPDATE_OP_BUILTIN, api_name=api_name, caller=left.op_id)
                self._record_columns(dfl_op, left, right)
                dfl_op.set_op_id(self.op_id)
                self.op_table[self.op_id] = dfl_op
                self.op_id += 1
                self.ops.append(dfl_op)
                return dfl_op
        elif isinstance(right, DFLNode) and api_name:
            if self.is_in_op_tab(right.op_id):
                api_name = self.reverse_bin_op(api_name)
                dfl_op = UpdateOperator(updated_by=UPDATE_BY_EXTERNAL, left=left, right=right.op_id, op=UPDATE_OP_BUILTIN, api_name=api_name, caller=right.op_id)
                self._record_columns(dfl_op, left, right)
                dfl_op.set_op_id(self.op_id)                
                self.op_table[self.op_id] = dfl_op
                self.op_id += 1
                self.ops.append(dfl_op)
                return dfl_op
        elif isinstance(left, DFLNode) and api_name:
            if self.is_in_op_tab(left.op_id):
                dfl_op = UpdateOperator(updated_by=UPDATE_BY_EXTERNAL, left=left.op_id, right=right, op=UPDATE_OP_BUILTIN, api_name=api_name, caller=left.op_id)
                self._record_columns(dfl_op, left, right)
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
            if attribute in pandas_attribute_apis:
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
        elif self.is_ast_attribute(value) and f"{value.attr}.{attribute}" in pandas_attribute_apis:
            self.is_df_op = True
            api_name = f"{value.attr}.{attribute}"
            target = TARGET_VALUE
            caller = self.visit(value.value)
            if caller is None or not isinstance(caller, DFLNode):
                return None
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
            if caller is None or not isinstance(caller, DFLNode):
                return None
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
            if self.is_ast_name(value):
                return f"{value.id}.{attribute}"
            elif self.is_ast_attribute(value):
                inner = self.visit(value)
                if inner is not None:
                    return f"{inner}.{attribute}" if isinstance(inner, str) else inner
                return None
            elif self.is_ast_call(value):
                inner = self.visit(value)
                if inner is not None and isinstance(inner, DFLNode):
                    return inner
                return None
            return None
    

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
                if bools is None or not isinstance(bools, DFLNode):
                    return None
                exclude = False
                dfl_op = SelectOperator(predicate=None, columns=None, rows=None, bools=bools.op_id, by=by, sort=None, exclude=exclude, target=target,
                                            api_name=api_name, caller=caller, argv=None, keyword_args=None)
                self._inherit_bool_columns(dfl_op, bools)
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
                if bools is None or not isinstance(bools, DFLNode):
                    return None
                exclude = False
                dfl_op = SelectOperator(predicate=None, columns=None, rows=None, bools=bools.op_id, by=by, sort=None, exclude=exclude, target=target,
                                            api_name=api_name, caller=caller, argv=None, keyword_args=None)
                self._inherit_bool_columns(dfl_op, bools)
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
                self._inherit_bool_columns(dfl_op, bools)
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
                if bools is None or not isinstance(bools, DFLNode):
                    return None
                exclude = False
                dfl_op = SelectOperator(predicate=None, columns=None, rows=None, bools=bools.op_id, by=by, sort=None, exclude=exclude, target=target,
                                            api_name=api_name, caller=caller, argv=None, keyword_args=None)
                self._inherit_bool_columns(dfl_op, bools)
                dfl_op.set_op_id(self.op_id)
                self.op_table[self.op_id] = dfl_op
                self.op_id += 1
                self.ops.append(dfl_op)
                return dfl_op
            
            elif self.is_ast_attribute(slice_expr):
                LOGGER.debug("attribute in subscription e.g., df = df[df.columns] is not fully supported yet")
                return None
            elif self.is_ast_subscript(slice_expr):
                if self.is_ast_attribute(slice_expr.value):
                    return self.visit(slice_expr.value)
                    
            elif self.is_ast_name(slice_expr) and self.is_in_sym_tab(slice_expr.id):
                self.is_df_op = True
                api_name = "subscript_selection"
                target = TARGET_COL
                LOGGER.debug("Resolving subscript via symbol table entry %s", self.symbol_table[slice_expr.id])
                bools = None
                by = SELECT_BY_LABEL
                if isinstance(self.op_table[self.symbol_table[slice_expr.id]], UpdateOperator):
                    bools = self.op_table[self.symbol_table[slice_expr.id]].op_id
                    by = SELECT_BY_BOOL
                exclude = False
                dfl_op = SelectOperator(predicate=None, columns=None, rows=None, bools=bools, by=by, sort=None, exclude=exclude, target=target,
                                            api_name=api_name, caller=caller, argv=None, keyword_args=None)
                if by != SELECT_BY_BOOL:
                    self._record_columns(dfl_op, bools if bools is not None else self.op_table[self.symbol_table[slice_expr.id]])
                dfl_op.set_op_id(self.op_id)
                self.op_table[self.op_id] = dfl_op
                self.op_id += 1
                self.ops.append(dfl_op)
                return dfl_op
        elif caller is not None:
            if api_name in pandas_attribute_apis and self.is_ast_constant(slice_expr):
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
        # Track ops count before visiting RHS to know if new ops were created
        ops_before = len(self.ops)
        self.visit(rhs)
        ops_after = len(self.ops)
        new_ops_created = ops_after > ops_before
        lhs = [target for target in node.targets]
        if len(lhs) == 1:
            lhs = lhs[0]
            if not new_ops_created:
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
                        self._record_columns(dfl_op, locals().get("update"))
                        dfl_op.set_op_id(self.op_id-1)
                        self.op_table[self.op_id-1] = dfl_op
                        if self.ops:
                            self.ops[-1] = dfl_op
                        else:
                            self.ops.append(dfl_op)
                        self.symbol_table[self.lhs_name] = self.op_id-1
                        dfl_op.set_assign_to(self.lhs_name)
            else:
                if isinstance(lhs, ast.Name):
                    self.lhs_name = lhs.id
                    self.symbol_table[self.lhs_name] = self.op_id - 1
                    # Set assign_to so unparser can output alias assignment
                    if self.ops:
                        self.ops[-1].set_assign_to(self.lhs_name)
                elif self.is_ast_subscript(lhs):
                    # Fix: Handle multi-column assignment like df[["col1", "col2"]] = expr
                    # Check if lhs.slice is a list BEFORE visiting lhs (which would create a SELECT)
                    if self.is_ast_name(lhs.value) and self.is_ast_list(lhs.slice):
                        self.lhs_name = lhs.value.id
                        # Get the caller op_id from symbol table
                        if self.is_in_sym_tab(self.lhs_name):
                            caller_op_id = self.symbol_table[self.lhs_name]
                        else:
                            caller_op_id = None
                        # Get column names from the list
                        col_names = [elt.value if self.is_ast_constant(elt) else elt.id if self.is_ast_name(elt) else str(elt) for elt in lhs.slice.elts]
                        # The RHS should have already been visited and created ops
                        if self.ops:
                            # Create an InsertOperator for multi-column insert
                            dfl_op = InsertOperator(
                                col_name=self.make_dfl_constant(col_names),
                                insert=self.ops[-1].op_id,
                                api_name="subscript_insert_multi",
                                caller=caller_op_id,
                                argv=None,
                                keyword_args=None
                            )
                            dfl_op.set_op_id(self.op_id)
                            self.op_table[self.op_id] = dfl_op
                            self.op_id += 1
                            self.ops.append(dfl_op)
                            self.symbol_table[self.lhs_name] = dfl_op.op_id
                            dfl_op.set_assign_to(self.lhs_name)
                        self.update_targets.clear()
                        return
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
                                    self._record_columns(dfl_op, op.columns, lhs_op.columns)
                                    dfl_op.set_op_id(self.op_id - 1)
                                    self.op_table[self.op_id] = dfl_op
                                    self.ops[-1] = dfl_op
                                    self.symbol_table[self.lhs_name] = self.op_id -1
                                    dfl_op.set_assign_to(self.lhs_name)
                                else:
                                    dfl_op = InsertOperator(col_name=self.make_dfl_constant(lhs_op.columns._value), insert=self.ops[-2].op_id, api_name="subscript_insert", caller=lhs_op.caller, argv=None, keyword_args=None)
                                    dfl_op.set_op_id(self.op_id - 1)
                                    self.op_table[self.op_id] = dfl_op
                                    self.ops[-1] = dfl_op
                                    self.symbol_table[self.lhs_name] = self.op_id -1
                                    dfl_op.set_assign_to(self.lhs_name)
                            else:
                                if lhs_op.columns._value in updated_columns:
                                    dfl_op = UpdateOperator(update=op.columns, updated_by=self.op_id-2, target=TARGET_COL, api_name="subscript_update", caller=op.caller, argv=None, keyword_args=None)
                                    self._record_columns(dfl_op, op.columns, lhs_op.columns)
                                    dfl_op.set_op_id(self.op_id - 1)
                                    self.op_table[self.op_id] = dfl_op
                                    self.ops[-1] = dfl_op
                                    self.symbol_table[self.lhs_name] = self.op_id -1
                                    dfl_op.set_assign_to(self.lhs_name)
                                else:
                                    dfl_op = InsertOperator(col_name=self.make_dfl_constant(lhs_op.columns._value), insert=self.ops[-2].op_id, api_name="subscript_insert", caller=lhs_op.caller, argv=None, keyword_args=None)
                                    dfl_op.set_op_id(self.op_id - 1)
                                    self.op_table[self.op_id] = dfl_op
                                    self.ops[-1] = dfl_op
                                    self.symbol_table[self.lhs_name] = self.op_id -1
                                    dfl_op.set_assign_to(self.lhs_name)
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
                            self._record_columns(dfl_op, lhs_op.columns)
                            dfl_op.set_op_id(self.op_id - 1)
                            self.op_table[self.op_id - 1] = dfl_op
                            self.ops[-1] = dfl_op
                            self.symbol_table[self.lhs_name] = self.op_id -1
                            dfl_op.set_assign_to(self.lhs_name)
                        else:
                            dfl_op = InsertOperator(col_name=self.make_dfl_constant(lhs_op.columns._value), insert=self.ops[-1].op_id, api_name="subscript_insert", caller=lhs_op.caller, argv=None, keyword_args=None)
                            dfl_op.set_op_id(self.op_id - 1)
                            self.op_table[self.op_id-1] = dfl_op
                            self.ops[-1] = dfl_op
                            self.symbol_table[self.lhs_name] = self.op_id -1
                            dfl_op.set_assign_to(self.lhs_name)

                    self.update_targets.clear()

    def visit_Expr(self, node):
        if self.is_ast_call(node.value) and self.is_ast_name(node.value.func) and node.value.func.id == "print":
            for i, arg in enumerate(node.value.args):
                if self.is_ast_name(arg) and self.is_in_sym_tab(arg.id):
                    node.value.args[i] = DFLDFInstance(self.symbol_table[arg.id])
                    LOGGER.debug(type(node.value.args[i]))
        elif self.is_ast_call(node.value) and self.is_ast_attribute(node.value.func):
            call_node = node.value
            if self.is_ast_name(call_node.func.value) and self.is_in_sym_tab(call_node.func.value.id):
                has_inplace = False
                for kw in call_node.keywords:
                    if kw.arg == "inplace" and self.is_ast_constant(kw.value) and kw.value.value == True:
                        has_inplace = True
                        break
                
                if has_inplace:
                    df_name = call_node.func.value.id
                    result = self.visit(call_node)
                    if result is not None and isinstance(result, DFLNode):
                        self.symbol_table[df_name] = result.op_id
                        result.set_assign_to(df_name)
                        LOGGER.debug("Inplace operation on %s: %s -> op_id %d", df_name, call_node.func.attr, result.op_id)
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
