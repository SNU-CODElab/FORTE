import ast

from IR.DFL import (
    BranchOperator,
    DFLConstant,
    DFLNode,
    DFLVar,
    FunctionOperator,
    JOIN_TYPE_HORIZONTAL,
    JOIN_TYPE_VERTICAL,
    TARGET_COL_NAME,
    TYPE_BOOL,
    TYPE_FLOAT,
    TYPE_INT,
    TYPE_LIST,
    TYPE_STRING,
    TYPE_TUPLE,
)

import re


class DFLPandasUnParser(ast._Unparser):
    def __init__(self, library, symbol_table=None):
        super().__init__()
        self.library = library
        self.symbol_table = symbol_table or {}
        self._indent_level = 0  # Track indentation for nested blocks

    def _write_alias(self, node):
        """Write alias assignment if node has assign_to set: original_name = df_N"""
        if hasattr(node, 'assign_to') and node.assign_to and hasattr(node, 'get_op_id'):
            # Write newline and alias assignment with proper indentation
            indent = "    " * self._indent_level
            self.write(f"\n{indent}{node.assign_to} = df_{node.get_op_id()}")

    def _rename_variables(self, code: str) -> str:
        """Replace variable names in code string using symbol_table mapping.
        NOTE: This is now disabled to allow raw AST statements to use original variable names.
        Alias assignments are output after DFL operators instead.
        """
        # Disabled - raw AST statements should keep original variable names
        # Alias assignments handle the variable name mapping
        return code

    def visit(self, node):
        # For AST nodes, ensure they have location info (required by ast._Unparser)
        if isinstance(node, ast.AST) and not isinstance(node, DFLNode):
            if not hasattr(node, 'lineno'):
                ast.fix_missing_locations(node)
        # Let parent class handle everything - it knows about DFL objects
        result = super().visit(node)
        return result

    def _write_keyword_args(self, keyword_args, first=False):
        """Write keyword arguments for DFL operators. If first=True, skip leading comma for first arg."""
        if isinstance(keyword_args, ast.keyword):
            prefix = "" if first else ","
            self.write(f"{prefix}{ast.unparse(keyword_args)}")
        else:
            for i, keyword in enumerate(keyword_args):
                prefix = "" if (first and i == 0) else ","
                if isinstance(keyword.value, DFLConstant):
                    self.write(f"{prefix}{keyword.arg}=")
                    self.visit_DFLConstant(keyword.value)
                else:
                    self.write(f"{prefix}{ast.unparse(keyword)}")
    
    def visit_DFLConstant(self, constant):
        if constant._type == TYPE_LIST and len(constant._value) > 0:
            self.write("[")
            for val in constant._value:
                if isinstance(val, DFLConstant):
                    self.visit_DFLConstant(val)
                elif isinstance(val, ast.AST):
                    # Handle AST objects stored in list
                    self.write(ast.unparse(val))
                else:
                    # Handle plain literals stored inside the list
                    if isinstance(val, str):
                        self.write(f"\"{val}\"")
                    else:
                        self.write(f"{val}")
                self.write(",")
            self.write("]")
        elif constant._type == TYPE_LIST and len(constant._value) == 0:
            pass
        elif constant._type == TYPE_STRING:
            self.write(f"\"{constant._value}\"")
        elif constant._type == TYPE_BOOL:
            self.write(f"{constant._value}")
        elif constant._type == TYPE_INT:
            self.write(f"{constant._value}")
        elif constant._type == TYPE_FLOAT:
            self.write(f"{constant._value}")
        else:
            self.write(f"df_{constant._value}")
    
    def visit_JoinedStr(self, node):
        # Handle f-strings (JoinedStr nodes)
        # This will reconstruct the f-string by visiting each value and formatted value
        self.write("f'")
        for value in node.values:
            if isinstance(value, ast.FormattedValue):
                self.write("{")
                # Use ast.unparse to handle any expression (Name, BinOp, Call, etc.)
                self.write(ast.unparse(value.value))
                self.write("}")
            elif isinstance(value, ast.Constant):
                # ast.Constant.value is the literal string part
                self.write(value.value.replace("'", "\\'"))
        self.write("'")

    def _format_function_args(self, argv):
        if not argv:
            return ""
        formatted = []
        for arg in argv:
            if hasattr(arg, "arg"):
                formatted.append(arg.arg)
            else:
                formatted.append(str(arg))
        return ", ".join(formatted)

    def _write_function_body(self, body):
        if body is None:
            self.write("None")
            return
        if isinstance(body, ast.AST):
            self.write(ast.unparse(body))
            return
        if isinstance(body, list):
            rendered = []
            for stmt in body:
                if isinstance(stmt, ast.AST):
                    rendered.append(ast.unparse(stmt))
                else:
                    rendered.append(str(stmt))
            self.write("; ".join(rendered))
            return
        if isinstance(body, FunctionOperator):
            self.visit_FunctionOperator(body)
            return
        if isinstance(body, DFLNode):
            self.write(f"df_{body.get_op_id()}")
            return
        if isinstance(body, DFLConstant):
            self.visit_DFLConstant(body)
            return
        self.write(str(body))

    
    def visit_DFLDFInstance(self, node):
        self.write(f"df_{node.df_name}")
    
    def visit_ReadOperator(self, node):
        self.write(f"df_{node.get_op_id()}=")
        self.write(f"{node.caller}.{node.api_name}(")
        if isinstance(node.path, DFLConstant):
            self.visit_DFLConstant(node.path)
        elif isinstance(node.path, ast.JoinedStr):
            self.visit_JoinedStr(node.path)
        elif isinstance(node.path, ast.AST):
            # Handle other AST types like ast.Name, ast.BinOp, etc.
            self.write(ast.unparse(node.path))
        if node.used_columns:
            # Skip explicit 'all' sentinel.
            if isinstance(node.used_columns, DFLConstant):
                if getattr(node.used_columns, "_type", None) == TYPE_STRING and getattr(node.used_columns, "_value", None) == "all":
                    pass
                else:
                    self.write(", usecols=")
                    self.visit_DFLConstant(node.used_columns)
            else:
                if node.used_columns == "all":
                    pass
                else:
                    self.write(", usecols=")
                    # Fallback for plain Python containers/strings
                    self.write(str(node.used_columns))
        if node.keyword_args:
            self._write_keyword_args(node.keyword_args)
        self.write(f")")
        self._write_alias(node)
    
    def visit_SelectOperator(self, node):
        # Check if this is an inplace operation
        has_inplace = False
        if node.keyword_args:
            for kw in node.keyword_args:
                if kw.arg == "inplace":
                    val = kw.value
                    if isinstance(val, ast.Constant) and val.value == True:
                        has_inplace = True
                    elif isinstance(val, ast.NameConstant) and val.value == True:
                        has_inplace = True
                    break

        # For inplace operations, don't assign result (it's None)
        if not has_inplace:
            self.write(f"df_{node.get_op_id()}=")
        self.write(f"df_{node.caller}")

        if node.api_name == "subscript_selection" or node.api_name == "attribute_selection":
            self.write("[")
            if node.bools is not None:
                # Prefer boolean masking when present, even if columns metadata exists
                if isinstance(node.bools, DFLConstant):
                    self.visit_DFLConstant(node.bools)
                else:
                    self.write(f"df_{node.bools}")
            elif node.columns and isinstance(node.columns, DFLConstant):
                self.visit_DFLConstant(node.columns)
            elif node.columns:
                self.write(f"{node.columns}")
            self.write("]")
        elif node.api_name == "loc":
            self.write(f".loc")
            self.write("[")
            # Handle row selection
            if node.rows:
                if isinstance(node.rows, DFLConstant):
                    self.visit_DFLConstant(node.rows)
                elif isinstance(node.rows, int):
                    # op_id reference
                    self.write(f"df_{node.rows}")
                else:
                    self.write(f"{node.rows}")
            elif node.bools:
                # Boolean row selection
                if isinstance(node.bools, DFLConstant):
                    self.visit_DFLConstant(node.bools)
                else:
                    self.write(f"df_{node.bools}")
            else:
                # All rows (slice :)
                self.write(":")
            # Handle column selection - need comma separator if we have columns
            if node.columns and isinstance(node.columns, DFLConstant) and node.columns._type == TYPE_LIST:
                self.write(",")  # Add comma between row and column selectors
                self.write("[")
                for e in node.columns._value:
                    if isinstance(e, DFLConstant):
                        self.visit_DFLConstant(e)
                    else:
                        self.write(f"{e}")
                    self.write(",")
                self.write("]")
            self.write("]")
        elif node.api_name in ["head"]:
            self.write(f".{node.api_name}(")
            if node.rows:
                if isinstance(node.rows, DFLConstant):
                    self.visit_DFLConstant(node.rows)
                else:
                    self.write(f"{node.rows}")
            self.write(f")")
        elif node.api_name == "drop_duplicates":
            self.write(f".{node.api_name}(")
            if node.columns:
                if isinstance(node.columns, DFLConstant):
                    self.write(f"subset=")
                    self.visit_DFLConstant(node.columns)
                else:
                    self.write(f"subset={node.columns}")
            self.write(f")")
        elif node.api_name == "drop":
            self.write(f".drop(")
            # Handle positional arguments (labels to drop)
            first = True
            if hasattr(node, 'argv') and node.argv:
                for arg in node.argv:
                    if not first:
                        self.write(",")
                    first = False
                    if isinstance(arg, ast.AST):
                        self.write(ast.unparse(arg))
                    elif isinstance(arg, DFLConstant):
                        self.visit_DFLConstant(arg)
                    elif isinstance(arg, int):
                        self.write(f"df_{arg}")
                    else:
                        self.write(str(arg))
            # Handle keyword arguments
            if node.keyword_args:
                self._write_keyword_args(node.keyword_args, first=first)
            self.write(f")")
        elif node.api_name == "dropna":
            self.write(f".dropna(")
            # Handle keyword arguments (axis, how, thresh, subset, inplace)
            if node.keyword_args:
                self._write_keyword_args(node.keyword_args, first=True)
            self.write(f")")

        # For inplace operations, assign the original caller to the new op_id
        if has_inplace:
            self.write(f"\ndf_{node.get_op_id()}=df_{node.caller}")

        self._write_alias(node)

    def visit_ReshapeOperator(self, node):
        # Check if this is an inplace operation
        has_inplace = False
        if node.keyword_args:
            for kw in node.keyword_args:
                if kw.arg == "inplace":
                    val = kw.value
                    if isinstance(val, ast.Constant) and val.value == True:
                        has_inplace = True
                    elif isinstance(val, ast.NameConstant) and val.value == True:
                        has_inplace = True
                    break

        # For inplace operations, don't assign result (it's None)
        if not has_inplace:
            self.write(f"df_{node.get_op_id()}=")

        self.write(f"df_{node.caller}")
        self.write(f".{node.api_name}(")
        # Handle positional arguments
        first = True
        # Skip empty list DFLConstants
        has_meaningful_argv = node.argv
        if isinstance(node.argv, DFLConstant) and node.argv._type == TYPE_LIST and len(node.argv._value) == 0:
            has_meaningful_argv = False
        if has_meaningful_argv:
            for arg in (node.argv if isinstance(node.argv, list) else [node.argv]):
                if not first:
                    self.write(",")
                first = False
                if isinstance(arg, DFLConstant):
                    self.visit_DFLConstant(arg)
                elif isinstance(arg, ast.AST):
                    self.write(ast.unparse(arg))
                else:
                    self.write(str(arg))
        if node.keyword_args:
            self._write_keyword_args(node.keyword_args, first=first)
        self.write(f")")

        # For inplace operations, assign the original caller to the new op_id
        if has_inplace:
            self.write(f"\ndf_{node.get_op_id()}=df_{node.caller}")

        self._write_alias(node)

    
    def visit_UpdateOperator(self, node):
        # Check if this is an inplace operation
        has_inplace = False
        if node.keyword_args:
            for kw in node.keyword_args:
                if kw.arg == "inplace":
                    val = kw.value
                    if isinstance(val, ast.Constant) and val.value == True:
                        has_inplace = True
                    elif hasattr(val, 'value') and val.value == True:
                        has_inplace = True
                    break

        # LHS - skip assignment for inplace operations
        if node.api_name != "subscript_update" and node.api_name != "attribute_column_rename":
            if not has_inplace:
                self.write(f"df_{node.get_op_id()}=")
        elif node.api_name == "attribute_column_rename":
            self.write(f"df_{node.get_op_id()}.columns=")

        # RHS-caller
        # library call
        if node.caller == self.library:
            self.write(f"{node.caller}.")
        # subscript update
        elif node.api_name == "subscript_update":
            self.write(f"df_{node.caller}[")
        # function call
        elif node.api_name == "&" or node.api_name == "|":
            self.write(f"df_{node.caller}")
        elif node.api_name == "~":
            self.write(f"{node.api_name}df_{node.caller}")
        elif node.api_name == "attribute_column_rename":
            self.write("")
        else:
            # Check if we should use operator form (no trailing dot)
            # For div/truediv, always use operator form since scalars don't have .div()
            op_map = {"mul": "*", "div": "/", "truediv": "/", "add": "+", "sub": "-"}
            use_operator_form = False
            if node.api_name in op_map:
                if isinstance(node.right, DFLConstant) and node.right._type in [TYPE_INT, TYPE_FLOAT]:
                    use_operator_form = True
                elif node.api_name in ["div", "truediv"]:
                    # Always use operator form for division since scalars don't have .div()
                    use_operator_form = True
            if use_operator_form:
                self.write(f"df_{node.caller}")  # No trailing dot
            else:
                self.write(f"df_{node.caller}.")
        
        # RHS-api call
        if node.api_name == "subscript_update":
            if isinstance(node.update, DFLConstant):
                self.visit_DFLConstant(node.update)
            self.write("]=")
            self.write(f"df_{node.updated_by}")
        elif node.api_name == "&" or node.api_name == "|":
            self.write(f"{node.api_name}")
            if isinstance(node.right, DFLConstant):
                self.visit_DFLConstant(node.right)
            elif isinstance(node.right, DFLNode):
                self.write(f"df_{node.right.get_op_id()}")
            else:
                self.write(f"df_{node.right}")
        elif node.api_name == "attribute_column_rename":
            if isinstance(node.update, DFLConstant):
                    self.visit_DFLConstant(node.update)
            else:
                self.write(f"df_{node.update}")
        elif node.api_name == "~":
            pass
        elif node.api_name == "alias":
            self.write(f"{node.api_name}(")
            alias_value = None
            if isinstance(node.argv, list) and node.argv:
                alias_value = node.argv[0]
            elif isinstance(node.argv, DFLConstant):
                alias_value = node.argv
            if isinstance(alias_value, DFLConstant):
                self.visit_DFLConstant(alias_value)
            elif alias_value is not None:
                self.write(str(alias_value))
            self.write(")")
            if node.keyword_args:
                self._write_keyword_args(node.keyword_args)
            self._write_alias(node)
            return
        else:
            # Check if we should use operator form instead of method form
            # This is needed when the caller might be a scalar (e.g., result of .sum())
            op_map = {"mul": "*", "div": "/", "truediv": "/", "add": "+", "sub": "-"}
            use_operator_form = False
            if node.api_name in op_map:
                if isinstance(node.right, DFLConstant) and node.right._type in [TYPE_INT, TYPE_FLOAT]:
                    use_operator_form = True
                elif node.api_name in ["div", "truediv"]:
                    # Always use operator form for division since scalars don't have .div()
                    use_operator_form = True

            if use_operator_form:
                # Use operator form: df_X op value
                self.write(f" {op_map[node.api_name]} ")
                if isinstance(node.right, DFLConstant):
                    self.visit_DFLConstant(node.right)
                elif isinstance(node.right, DFLVar):
                    self.write(f"{node.right.name}")
                else:
                    self.write(f"df_{node.right}")
                if node.keyword_args:
                    self._write_keyword_args(node.keyword_args)
                self._write_alias(node)
                return

            self.write(f"{node.api_name}(")
            # RHS-args
            if node.api_name in ["rsub", "radd", "rmul"] and node.left and isinstance(node.left, DFLConstant):
                if node.left._type == TYPE_STRING:
                    self.write(f"\"{node.left._value}\"")
                else:
                    self.write(f"{node.left._value}")
            elif node.api_name == "to_datetime":
                self.write(f"df_{node.update}")
            elif node.target == TARGET_COL_NAME:
                self.write("columns={")
                if isinstance(node.update, DFLConstant):
                    self.visit_DFLConstant(node.update)
                elif isinstance(node.update, list) and len(node.update) > 0:
                    # Handle list of DFLConstants (e.g., rename with column list)
                    if isinstance(node.update[0], DFLConstant):
                        self.visit_DFLConstant(node.update[0])
                    else:
                        self.write(f"{node.update[0]}")
                else:
                    self.write(f"{node.update}")
                self.write(":")
                if isinstance(node.col_names, DFLConstant):
                    self.visit_DFLConstant(node.col_names)
                else:
                    self.write(f"{node.col_names}")
                self.write("}")
            elif node.right:
                if isinstance(node.right, DFLConstant):
                    self.visit_DFLConstant(node.right)
                elif isinstance(node.right, DFLVar):
                    self.write(f"{node.right.name}")
                else:
                    self.write(f"df_{node.right}")
            elif node.left is None and node.right is None:
                if isinstance(node.argv, DFLConstant):
                    self.visit_DFLConstant(node.argv)
                elif isinstance(node.argv, list) and node.argv:
                    # Fix: Handle argv as a list containing DFLVar, DFLConstant, int (op_id), or AST nodes
                    for i, arg in enumerate(node.argv):
                        if isinstance(arg, DFLVar):
                            self.write(f"{arg.name}")
                        elif isinstance(arg, DFLConstant):
                            self.visit_DFLConstant(arg)
                        elif isinstance(arg, int):
                            self.write(f"df_{arg}")
                        elif isinstance(arg, ast.AST):
                            self.write(ast.unparse(arg))
                        else:
                            self.write(f"{arg}")
                        if i < len(node.argv) - 1:
                            self.write(",")
                elif node.update and isinstance(node.update, DFLVar):
                    self.write(f"df_{node.update.name}")
                elif type(node.update) == list:
                    if len(node.update) == 1:
                        if isinstance(node.update[0], DFLConstant):
                            self.visit_DFLConstant(node.update[0])
                        elif hasattr(node.update[0], "name"):
                            self.write(f"{node.update[0].name}")
                        elif isinstance(node.update[0], ast.AST):
                            self.write(ast.unparse(node.update[0]))
                        else:
                            self.write(f"{node.update[0]}")
                    else:
                        for i, u in enumerate(node.update):
                            if isinstance(u, DFLVar):
                                self.write(f"{u.name}")
                            elif isinstance(u, DFLConstant):
                                self.visit_DFLConstant(u)
                            elif isinstance(u, ast.AST):
                                self.write(ast.unparse(u))
                            else:
                                self.write(f"{u}")
                            if i < len(node.update) - 1:
                                self.write(",")
                else:
                    if node.argv is not None:
                        self.write(f"df_{node.argv}")
            else:
                self.write(f"df_{node.update}")
            
        if node.keyword_args:
            self._write_keyword_args(node.keyword_args)
            
        if node.api_name == "subscript_update":
            self.write(f"\ndf_{node.get_op_id()}=")
            self.write(f"df_{node.caller}")

        elif node.api_name != "&" and node.api_name != "|" and node.api_name != "attribute_column_rename" and node.api_name != "~":
            self.write(f")")

        # For inplace operations, assign the original caller to the new op_id
        if has_inplace:
            self.write(f"\ndf_{node.get_op_id()}=df_{node.caller}")

        self._write_alias(node)

    def visit_ConstructOperator(self, node):
        self.write(f"df_{node.get_op_id()}=")
        self.write(f"{node.caller}.")
        self.write(f"{node.api_name}(")

        # Check if we have column names - reconstruct dict format for DataFrame
        if node.api_name == "DataFrame" and node.column_names and isinstance(node.column_names, DFLConstant):
            col_name = node.column_names._value
            # Reconstruct dict format: {"col_name": [value]}
            self.write("{")
            if isinstance(col_name, list):
                # Multiple columns
                for i, c in enumerate(col_name):
                    c_name = c._value if isinstance(c, DFLConstant) else c
                    self.write(f"\"{c_name}\": [")
                    self._write_construct_value(node.value)
                    self.write("]")
                    if i < len(col_name) - 1:
                        self.write(", ")
            else:
                # Single column name (string)
                self.write(f"\"{col_name}\": [")
                self._write_construct_value(node.value)
                self.write("]")
            self.write("}")
        elif isinstance(node.value, DFLConstant):
            self.visit_DFLConstant(node.value)
        else:
            self.write(f"df_{node.value}")
        self.write(f")")
        self._write_alias(node)

    def _write_construct_value(self, value):
        """Helper to write DataFrame constructor value, handling op_id references."""
        if isinstance(value, DFLConstant):
            if value._type == TYPE_INT:
                # Value is an op_id reference
                self.write(f"df_{value._value}")
            else:
                self.visit_DFLConstant(value)
        elif isinstance(value, int):
            # value is an op_id reference
            self.write(f"df_{value}")
        else:
            self.write(f"df_{value}")

    def visit_CopyOperator(self, node):
        self.write(f"df_{node.get_op_id()}=")
        self.write(f"df_{node.caller}.copy(")
        if node.deep is not None:
            self.write(f"deep={node.deep}")
        if node.keyword_args:
            self._write_keyword_args(node.keyword_args)
        self.write(")")
        self._write_alias(node)

    def visit_InsertOperator(self, node):
        if node.api_name not in ["subscript_insert", "subscript_insert_multi"]:
            self.write(f"df_{node.get_op_id()}=")

        self.write(f"df_{node.caller}[")
        if isinstance(node.col_name, DFLConstant):
            # For multi-column insert, col_name is a list of column names
            if node.api_name == "subscript_insert_multi" and node.col_name._type == TYPE_LIST:
                self.write("[")
                for i, col in enumerate(node.col_name._value):
                    if i > 0:
                        self.write(",")
                    self.write(f'"{col}"')
                self.write("]")
            else:
                self.visit_DFLConstant(node.col_name)
        self.write("]=")
        self.write(f"df_{node.insert}")
        if node.api_name in ["subscript_insert", "subscript_insert_multi"]:
            self.write(f"\ndf_{node.get_op_id()}=")
            self.write(f"df_{node.caller}")
        self._write_alias(node)
    
    def visit_GroupByOperator(self, node):
        self.write(f"df_{node.get_op_id()}=")
        self.write(f"df_{node.caller}")
        self.write(f".groupby(")
        if node.groupby and isinstance(node.groupby, DFLConstant):
            self.visit_DFLConstant(node.groupby)
        if node.keyword_args:
            self._write_keyword_args(node.keyword_args)
        self.write(f")")
        self._write_alias(node)
    
    def visit_AggregateOperator(self, node):
        self.write(f"df_{node.get_op_id()}=")
        self.write(f"df_{node.caller}")
        if node.api_name == "agg" or node.api_name == "aggregate":
            self.write(f".agg(")
            if node.func_on_as:
                if len(node.func_on_as) == 1 and isinstance(node.func_on_as[0][0], DFLConstant) and node.func_on_as[0][1] is None and node.func_on_as[0][2] is None:
                    if node.func_on_as[0][0]._type == TYPE_TUPLE:
                        self.write(f"{node.func_on_as[0][0]._value}")
                else:
                    # Check if this is a tuple of function references (like .agg((g1, g2)))
                    # In this case, func is a FunctionOperator with api_name and on is an integer (op_id)
                    all_func_refs = all(
                        (isinstance(func, FunctionOperator) and func.api_name and isinstance(on, int) and as_name is None)
                        or (isinstance(func, str) and isinstance(on, int) and as_name is None)
                        for func, on, as_name in node.func_on_as
                    )
                    if all_func_refs and len(node.func_on_as) > 1:
                        # Output as tuple of functions: (g1, g2)
                        self.write("(")
                        for i, (func, on, as_name) in enumerate(node.func_on_as):
                            if isinstance(func, FunctionOperator):
                                self.write(func.api_name)
                            else:
                                self.write(func)
                            if i < len(node.func_on_as) - 1:
                                self.write(", ")
                        self.write(")")
                    else:
                        for func, on, as_name in node.func_on_as:
                            if as_name:
                                self.write(f"{as_name}=")
                            elif isinstance(on, DFLConstant):
                                self.visit_DFLConstant(on)
                                self.write("=")
                            else:
                                # Invalid case - skip or use default
                                self.write(f"agg_{node.get_op_id()}=")
                            self.write(f"{self.library}.NamedAgg(")
                            self.write(f"column=")
                            if isinstance(on, DFLConstant):
                                self.visit_DFLConstant(on)
                            self.write(",aggfunc=")
                            if isinstance(func, DFLConstant):
                                self.visit_DFLConstant(func)
                            elif isinstance(func, FunctionOperator):
                                self.visit_FunctionOperator(func)
                            elif isinstance(func, str):
                                self.write(f"\"{func}\"")
                            self.write("),")
            self.write(f")")
        else:
            self.write(f".{node.api_name}()")
        self._write_alias(node)

    def visit_SortOperator(self, node):
        self.write(f"df_{node.get_op_id()}=")
        self.write(f"df_{node.caller}")
        self.write(f".sort_values(")
        if node.sort_by and isinstance(node.sort_by, DFLConstant):
            self.visit_DFLConstant(node.sort_by)
        if node.order and isinstance(node.order, DFLConstant):
            self.write(f",ascending=")
            self.visit_DFLConstant(node.order)
        self.write(f")")
        self._write_alias(node)
    
    def visit_JoinOperator(self, node):
        self.write(f"df_{node.get_op_id()}=")
        if node.api_name == "concat":
            self.write(f"{self.library}.concat(")
            if isinstance(node.right, DFLConstant) and node.right._type == TYPE_LIST:
                self.write("[")
                for v in node.right._value:
                    if isinstance(v, DFLConstant):
                        self.visit_DFLConstant(v)
                    elif isinstance(v, DFLVar):
                        # Fix: Handle DFLVar (variable references like result_m, result_w)
                        self.write(f"{v.name}")
                    elif isinstance(v, int):
                        self.write(f"df_{v}")
                    elif isinstance(v, DFLNode):
                        # Handle DFLNode objects (e.g., SelectOperator) by using their op_id
                        self.write(f"df_{v.get_op_id()}")
                    else:
                        self.write(f"{v}")
                    self.write(",")
                self.write("]")
            elif isinstance(node.right, DFLConstant):
                self.visit_DFLConstant(node.right)
            else:
                self.write(str(node.right))
        else:
            self.write(f"df_{node.left}")
            self.write(f".{node.api_name}(")
            self.write(f"df_{node.right}")
        
        if node.api_name != "concat" and node.on is not None:
            if isinstance(node.on, DFLConstant) and node.on._type == TYPE_TUPLE:
                l_on, r_on = node.on._value
                if l_on is not None and r_on is not None:
                    self.write(f",left_on=")
                    if isinstance(l_on, DFLConstant):
                        self.visit_DFLConstant(l_on)
                    else:
                        self.write(str(l_on))
                    self.write(f",right_on=")
                    if isinstance(r_on, DFLConstant):
                        self.visit_DFLConstant(r_on)
                    else:
                        self.write(str(r_on))
                    args_written = True
                elif l_on is not None:
                    self.write(f",left_on=")
                    if isinstance(l_on, DFLConstant):
                        self.visit_DFLConstant(l_on)
                    else:
                        self.write(str(l_on))
                    args_written = True
                elif r_on is not None:
                    self.write(f",right_on=")
                    if isinstance(r_on, DFLConstant):
                        self.visit_DFLConstant(r_on)
                    else:
                        self.write(str(r_on))
                    args_written = True
            else:
                self.write(f",on=")
                if isinstance(node.on, DFLConstant):
                    self.visit_DFLConstant(node.on)
                else:
                    self.write(str(node.on))
                args_written = True
        if node.api_name != "concat" and node.how is not None:
            self.write(f",how=")
            if isinstance(node.how, DFLConstant):
                self.visit_DFLConstant(node.how)
            elif isinstance(node.how, str):
                self.write(f"\"{node.how}\"")
            else:
                self.write(str(node.how))
        elif node.api_name == "concat" and node.how is not None:
            self.write(f",axis=")
            if node.how == JOIN_TYPE_HORIZONTAL:
                self.write("1")
            elif node.how == JOIN_TYPE_VERTICAL:
                self.write("0")
            else:
                self.write(f"\"{node.how}\"")
        if node.keyword_args:
            self._write_keyword_args(node.keyword_args)
        self.write(")")
        self._write_alias(node)

    def visit_AttributeOperator(self, node):
        self.write(f"df_{node.get_op_id()}=")
        self.write(f"df_{node.caller}")
        self.write(f".{node.api_name}")
        if node.keyword_args:
            self._write_keyword_args(node.keyword_args)
        self._write_alias(node)
    
    def visit_ApplyOperator(self, node):
        self.write(f"df_{node.get_op_id()}=")
        self.write(f"df_{node.caller}")
        self.write(f".{node.api_name}(")
        if isinstance(node.func, FunctionOperator):
            self.visit_FunctionOperator(node.func)
        elif isinstance(node.func, DFLConstant):
            self.visit_DFLConstant(node.func)
        elif isinstance(node.func, ast.AST):
            self.write(ast.unparse(node.func))
        else:
            self.write(f"{node.func}")
        if node.keyword_args:
            self._write_keyword_args(node.keyword_args)
        self.write(f")")
        self._write_alias(node)

    def visit_FunctionOperator(self, node):
        if node.api_name and node.api_name != "lambda":
            # Output the function name directly (for use in .apply() etc.)
            self.write(f"{node.api_name}")
            return
        args = self._format_function_args(getattr(node, "argv", None))
        self.write("lambda ")
        self.write(args if args else "_")
        self.write(": ")
        self._write_function_body(node.body)

    def visit_LazyOperator(self, node):
        self.write(f"df_{node.get_op_id()} = lazy(")
        if isinstance(node.plan, DFLConstant):
            self.visit_DFLConstant(node.plan)
        else:
            self.write(str(node.plan))
        if node.execute is not None:
            self.write(f", execute={node.execute}")
        self.write(")")
        self._write_alias(node)

    def visit_IterOperator(self, node):
        self.write(f"df_{node.get_op_id()} = iter(")
        if isinstance(node.iterable, DFLConstant):
            self.visit_DFLConstant(node.iterable)
        else:
            self.write(str(node.iterable))
        self.write(")")
        self._write_alias(node)

    def visit_BranchOperator(self, node):
        # Check if we have the branch ops stored
        true_ops = getattr(node, '_true_branch_ops', [])
        false_ops = getattr(node, '_false_branch_ops', [])
        ast_node = getattr(node, '_ast_node', None)

        if ast_node is not None:
            # Write the if condition
            self.write("if ")
            self.write(ast.unparse(ast_node.test))
            self.write(":\n")

            # Increase indent level for branch body
            self._indent_level += 1
            indent = "    " * self._indent_level

            # Write true branch operations
            if true_ops:
                for op in true_ops:
                    self.write(indent)
                    self.traverse(op)
                    self.write("\n")
            else:
                self.write(f"{indent}pass\n")

            # Reset indent for else keyword
            self._indent_level -= 1

            # Write else branch if present
            if false_ops or ast_node.orelse:
                self.write("else:\n")
                self._indent_level += 1
                indent = "    " * self._indent_level
                if false_ops:
                    for op in false_ops:
                        self.write(indent)
                        self.traverse(op)
                        self.write("\n")
                else:
                    self.write(f"{indent}pass\n")
                self._indent_level -= 1
        else:
            # Fallback to a representation
            self.write(f"# Branch: if {node.predicate} then {node.true_branch} else {node.false_branch}")
