"""
DataFlow Language (DFL) - Intermediate Representation for DataFrame Operations

This module defines the DFL operators that provide cross-library DataFrame
abstractions enabling whole-program optimization and source-to-source compilation.

DFL Operator Categories:
- Constructors: READ, CONSTRUCT, COPY
- Relational/arithmetic/spreadsheet-like: SELECT, JOIN, SORT, GROUPBY, AGGREGATE,
  UPDATE, RESHAPE, INSERT, ATTRIBUTE
- UDF operators: APPLY, FUNC
- Control-flow operators: LAZY, ITER, BRANCH
"""
import ast
import logging

LOGGER = logging.getLogger("FORTE")

TYPE_DATAFRAME = "dataframe"
TYPE_SERIES = "series"
TYPE_STRING = "str"
TYPE_INT = "int"
TYPE_BOOL = "bool"
TYPE_LIST = "list"
TYPE_FLOAT = "float"
TYPE_TUPLE = "tuple"

TARGET_DOM = "dom"
TARGET_COL = "col"
TARGET_ROW = "row"
TARGET_DF = "df"
TARGET_VALUE = "value"
TARGET_INDEX = "index"
TARGET_COL_NAME = "col_name"
TARGET_GROUP = "group"

SELECT_BY_LABEL = "label"
SELECT_BY_INDEX = "index"
SELECT_BY_BOOL = "bool"
SELECT_BY_POS = "pos"
SELECT_BY_VALUE = "value"
SELECT_BY_RANDOM = "random"
SELECT_BY_PREDICATE = "predicate"
SELECT_BY_EXPRESSION = "expression"

UPDATE_BY_INTERNAL = "internal"
UPDATE_BY_EXTERNAL = "external"

UPDATE_OP_BUILTIN = "builtin"
UPDATE_OP_UDF = "udf"

JOIN_TYPE_INNER = "inner"
JOIN_TYPE_LEFT = "left"
JOIN_TYPE_RIGHT = "right"
JOIN_TYPE_OUTER = "outer"
JOIN_TYPE_CROSS = "cross"
JOIN_TYPE_VERTICAL = "vconcat"
JOIN_TYPE_HORIZONTAL = "hconcat"

ALL_COLUMNS = "all"
NO_COLUMNS = None

class DFLVar(ast.AST):
    _fields = ("name",)
    def __init__(self, name):
        self.name = name
    
    def print_op(self):
        return f"DFLVar: {self.name}"

class DFLQuery:
    def __init__(self, root):
        self.root = root

class DFLQueryNode:
    def __init__(self, instruction):
        self.instruction = instruction
        self.children = []
    
    def add_child(self, child):
        self.children.append(child)
    
    def print_inst(self):
        self.instruction.print_op()
        for child in self.children:
            child.print_inst()

class DFLNode(ast.AST):
    _fields = ("api_name", "caller", "target", "argv", "keyword_args", "op_id", "columns")
    def __init__(self, **kwargs):
        self.api_name = kwargs.get('api_name')
        self.caller = kwargs.get('caller')
        self.target = kwargs.get('target')
        self.argv = kwargs.get('argv')
        self.keyword_args = kwargs.get('keyword_args')
        self.op_id = None
        self.columns = None
        self.assign_to = None  # Original variable name this operator is assigned to

    def set_op_id(self, op_id):
        self.op_id = op_id

    def get_op_id(self):
        return self.op_id

    def get_api_id(self):
        return self.api_name

    def get_caller(self):
        return self.caller

    def set_caller(self, caller):
        self.caller = caller

    def set_assign_to(self, var_name):
        """Set the original variable name this operator result is assigned to."""
        self.assign_to = var_name

    def get_assign_to(self):
        return self.assign_to

class DFLDFInstance(ast.AST):
    _fields = ("df_name",)
    def __init__(self, df_name):
        self.df_name = df_name
    
    def print_op(self):
        return f"DFLDFInstance: {self.df_name}"



class DFLConstant(ast.AST):
    _fields = ("_type", "value")
    def __init__(self, _type, _value, referenced_columns=None):
        self._type = _type
        self._value = _value
        self._referenced_columns = referenced_columns

    def print_op(self):
        if self._type == TYPE_LIST:
            elements = []
            for e in self._value:
                if isinstance(e, DFLConstant):
                    elements.append(e.print_op())
                elif isinstance(e, DFLNode):
                    elements.append(f"df_{e.op_id}")
                else:
                    elements.append(str(e))
            elements_str = ", ".join(elements)
            base = f"constant type: {self._type}, constant value: [{elements_str}]"
        else:
            base = f"constant type: {self._type}, constant value: {self._value}"
        if self._referenced_columns:
            base += f", referenced_columns: {self._referenced_columns}"
        return base
        

class ReadOperator(DFLNode):
    _fields = ("path", "usecols", "names")
    def __init__(self, path, all_columns, used_columns, column_names, columns=None, api_name=None, caller=None, target=None ,argv=None, keyword_args=None):
        super().__init__(api_name=api_name, caller=caller, target=target, argv=argv, keyword_args=keyword_args, columns=columns)
        self.path = path
        self.all_columns = all_columns
        self.used_columns = used_columns
        self.column_names = column_names
        self.number_of_column = None
        self.number_of_rows = None
        
    def get_pandas_apis(self):
        return self.pandas_apis

    def set_columns(self, columns):
        self.columns = columns
    
    def set_all_columns(self, all_columns):
        pass

    def set_used_columns(self, used_columns):
        pass
    
    def set_column_names(self, column_names):
        pass
    
    def set_number_of_column(self, number_of_column):
        pass
    
    def set_number_of_rows(self, number_of_rows):
        pass

    def get_api_name(self):
        return self.api_name

    def get_instr_form(self):
        pass

    def print_op(self):
        """Return string representation of the ReadOperator."""
        lines = []
        lines.append(f"ReadOperator ID: {self.op_id}")
        lines.append(f"API Name: {self.api_name}")
        lines.append(f"Caller: {self.caller}")
        lines.append(f"Target: {self.target}")
        
        lines.append(f"Path: {self.path._type}: {self.path._value}" if isinstance(self.path, DFLConstant) else f"Path: {self.path}")
        lines.append(f"All Columns: {self.all_columns._type}: {self.all_columns._value}" if isinstance(self.all_columns, DFLConstant) else f"All Columns: {self.all_columns}")
        lines.append(f"Used Columns: {self.used_columns._type}: {self.used_columns._value}" if isinstance(self.used_columns, DFLConstant) else f"Used Columns: {self.used_columns}")
        lines.append(f"Column Names: {self.column_names._type}: {self.column_names._value}" if isinstance(self.column_names, DFLConstant) else f"Column Names: {self.column_names}")
        
        lines.append(f"Number of Columns: {self.number_of_column}")
        lines.append(f"Number of Rows: {self.number_of_rows}")
        
        if hasattr(self, 'argv') and self.argv:
            lines.append("Arguments:")
            lines.extend(f"  Arg {i}: {arg}" for i, arg in enumerate(self.argv))
                
        if self.keyword_args:
            lines.append("Keyword Arguments:")
            lines.extend(f"  {keyword.arg}: {keyword.value}" for keyword in self.keyword_args)
        return "\n".join(lines)

class GroupByOperator(DFLNode):
    _fields = ("groupby", "sort")
    def __init__(self, groupby=None, sort=None, columns=None, api_name=None, caller=None, target=None ,argv=None, keyword_args=None):
        super().__init__(api_name=api_name, caller=caller, target=target, argv=argv, keyword_args=keyword_args, columns=columns)
        self.groupby = groupby
        self.sort = sort

        self.number_of_column = None
        self.number_of_rows = None
        self.columns = None
    
    def set_columns(self, columns):
        self.columns = columns

    def set_number_of_column(self, number_of_column):
        pass
    
    def set_number_of_rows(self, number_of_rows):
        pass

    def get_api_name(self):
        return self.api_name
    
    def print_op(self):
        """Return string representation of the GroupByOperator."""
        lines = []
        lines.append(f"GroupByOperator ID: {self.op_id}")
        lines.append(f"API Name: {self.api_name}")
        lines.append(f"Caller: {self.caller}")
        lines.append(f"Target: {self.target}")
        
        lines.append("GroupBy Columns:")
        if self.groupby:
            if isinstance(self.groupby, list):
                lines.extend(f"  Column {i}: {col}" for i, col in enumerate(self.groupby))
            elif isinstance(self.groupby, DFLConstant):
                lines.append("  " + self.groupby.print_op())
        else:
            lines.append("  None")
            
        lines.append(f"Sort: {self.sort}")
        
        if hasattr(self, 'columns') and self.columns:
            lines.append("Columns:")
            if isinstance(self.columns, list):
                lines.extend(f"  Column {i}: {col}" for i, col in enumerate(self.columns))
            else:
                lines.append(f"  {self.columns}")
        
        if hasattr(self, 'argv') and self.argv:
            lines.append("Arguments:")
            if isinstance(self.argv, DFLConstant):
                lines.append(f"  Arg: {self.argv._type}: {self.argv._value}")
            else:
                lines.extend(f"  Arg {i}: {arg}" for i, arg in enumerate(self.argv))
                
        if self.keyword_args:
            lines.append("Keyword Arguments:")
            lines.extend(f"  {keyword.arg}: {keyword.value}" for keyword in self.keyword_args)
        
        return "\n".join(lines)


class AggregateOperator(DFLNode):
    _fields = ("func_on_as", "multi_func")
    def __init__(self, func_on_as=None, multi_func=None, columns=None, api_name=None, caller=None, target=None ,argv=None, keyword_args=None):
        super().__init__(api_name=api_name, caller=caller, target=target, argv=argv, keyword_args=keyword_args, columns=columns)
        self.func_on_as = func_on_as
        self.multi_func = multi_func

        self.number_of_column = None
        self.number_of_rows = None
        self.columns = None
    
    def set_columns(self, columns):
        self.columns = columns

    def set_number_of_column(self, number_of_column):
        pass
    
    def set_number_of_rows(self, number_of_rows):
        pass

    def get_api_name(self):
        return self.api_name
    
    def print_op(self):
        """Return string representation of the AggregateOperator."""
        lines = []
        lines.append(f"AggregateOperator ID: {self.op_id}")
        lines.append(f"API Name: {self.api_name}")
        lines.append(f"Caller: {self.caller}")
        lines.append(f"Target: {self.target}")
        
        lines.append("Function-On-As:")
        if self.func_on_as:
            for i, (func, on, as_name) in enumerate(self.func_on_as):
                lines.append(f"  Entry {i}:")
                if isinstance(func, DFLConstant):
                    lines.append(f"    Function: {func._type}: {func._value}")
                else:
                    lines.append(f"    Function: {func}")
                    
                if isinstance(on, DFLConstant):
                    lines.append(f"    On: {on._type}: {on._value}")
                else:
                    lines.append(f"    On: {on}")
                    
                lines.append(f"    As: {as_name}")
        else:
            lines.append("  None")
            
        lines.append(f"Multi Function: {self.multi_func}")
        
        if hasattr(self, 'columns') and self.columns:
            lines.append("Columns:")
            if isinstance(self.columns, list):
                lines.extend(f"  Column {i}: {col}" for i, col in enumerate(self.columns))
            else:
                lines.append(f"  {self.columns}")
        
        if hasattr(self, 'argv') and self.argv:
            lines.append("Arguments:")
            if isinstance(self.argv, ast.Tuple):
                lines.append(f"  Arg: {self.argv.elts}")
            else:
                lines.extend(f"  Arg {i}: {arg}" for i, arg in enumerate(self.argv))
                
        if hasattr(self, 'keyword_args') and self.keyword_args:
            lines.append("Keyword Arguments:")
            lines.extend(f"  Kwarg {i}: {kwarg}" for i, kwarg in enumerate(self.keyword_args))
        
        return "\n".join(lines)

class UpdateOperator(DFLNode):
    _fields = ("update", "updated_by", "left", "right", "op", "regex")
    def __init__(self, update=None, updated_by=None, left=None, right=None, op=None, regex=None, columns=None, api_name=None, caller=None, target=None ,argv=None, keyword_args=None, col_names=None):
        super().__init__(api_name=api_name, caller=caller, target=target, argv=argv, keyword_args=keyword_args, columns=columns)
        self.update = update
        self.updated_by = updated_by
        self.left = left
        self.right = right
        self.op = op
        self.regex = regex
        self.col_names = col_names
        
        self.columns = None
        self.number_of_column = None
        self.number_of_rows = None
        

    def set_update(self, update):
        self.update = update
    
    def set_updated_by(self, updated_by):
        self.updated_by = updated_by
    
    def set_columns(self, columns):
        self.columns = columns

    def set_number_of_column(self, number_of_column):
        pass
    
    def set_number_of_rows(self, number_of_rows):
        pass

    def get_api_name(self):
        return self.api_name
    
    def print_op(self):
        """Return string representation of the UpdateOperator."""
        lines = []
        lines.append(f"UpdateOperator ID: {self.op_id}")
        lines.append(f"API Name: {self.api_name}")
        lines.append(f"Caller: {self.caller}")
        lines.append(f"Target: {self.target}")
        
        if isinstance(self.update, DFLConstant):
            lines.append(f"Update: {self.update._type}: {self.update._value}")
        else:
            lines.append(f"Update: {self.update}")
            
        lines.append(f"Updated By: {self.updated_by}")
        
        if isinstance(self.left, DFLConstant):
            lines.append(f"Left: {self.left._type}: {self.left._value}")
        else:
            lines.append(f"Left: {self.left}")
            
        if isinstance(self.right, DFLConstant):
            lines.append(f"Right: {self.right._type}: {self.right._value}")
        else:
            lines.append(f"Right: {self.right}")
        
        if isinstance(self.col_names, DFLConstant):
            lines.append(f"Column Names: {self.col_names._type}: {self.col_names._value}")
        else:
            lines.append(f"Column Names: {self.col_names}")
            
        lines.append(f"Operation: {self.op}")
        lines.append(f"Regex: {self.regex}")
        lines.append(f"Number of Columns: {self.number_of_column}")
        lines.append(f"Number of Rows: {self.number_of_rows}")
        
        if hasattr(self, 'columns') and self.columns:
            lines.append("Columns:")
            if isinstance(self.columns, list):
                lines.extend(f"  Column {i}: {col}" for i, col in enumerate(self.columns))
            else:
                lines.append(f"  {self.columns}")
        
        if hasattr(self, 'argv') and self.argv:
            lines.append("Arguments:")
            if isinstance(self.argv, DFLConstant):
                lines.append(f"  Arg: {self.argv._type}: {self.argv._value}")
            else:
                lines.extend(f"  Arg {i}: {arg}" for i, arg in enumerate(self.argv))
                
        if self.keyword_args:
            lines.append("Keyword Arguments:")
            lines.extend(f"  {keyword.arg}: {keyword.value}" for keyword in self.keyword_args)
        
        return "\n".join(lines)

class SelectOperator(DFLNode):
    _fields = ("predicate", "columns", "rows", "bools", "by", "sort", "exclude", "default")
    def __init__(self, predicate, columns, rows, bools, by, sort, exclude, default=None, api_name=None, caller=None, target=None ,argv=None, keyword_args=None):
        super().__init__(api_name=api_name, caller=caller, target=target, argv=argv, keyword_args=keyword_args, columns=columns)
        self.predicate = predicate
        self.columns = columns
        self.rows = rows
        self.bools = bools
        self.by = by
        self.sort = sort
        self.exclude = exclude
        self.default = default

        self.number_of_column = None
        self.number_of_rows = None

    def set_predicate(self, predicate):
        self.predicate = predicate

    def set_columns(self, columns):
        self.columns = columns
    
    def set_number_of_column(self, number_of_column):
        pass
    
    def set_number_of_rows(self, number_of_rows):
        pass

    def get_api_name(self):
        return self.api_name
    
    def print_op(self):
        """Return string representation of the SelectOperator."""
        lines = []
        lines.append(f"SelectOperator ID: {self.op_id}")
        lines.append(f"API Name: {self.api_name}")
        lines.append(f"Caller: {self.caller}")
        lines.append(f"Target: {self.target}")
        
        lines.append(f"Predicate: {self.predicate}")
        
        if self.bools is None:
            if isinstance(self.columns, DFLConstant):
                lines.append(f"Columns: {self.columns.print_op()}")
            else:
                lines.append(f"Columns: {self.columns}")
                
        if isinstance(self.rows, DFLConstant):
            lines.append(f"Rows: {self.rows.print_op()}")
        else:
            lines.append(f"Rows: {self.rows}")
            
        if isinstance(self.bools, DFLConstant):
            lines.append(f"Bools: {self.bools.print_op()}")
        else:
            lines.append(f"Bools: {self.bools}")
            
        lines.append(f"By: {self.by}")
        lines.append(f"Sort: {self.sort}")
        lines.append(f"Exclude: {self.exclude}")
        lines.append(f"Number of Columns: {self.number_of_column}")
        lines.append(f"Number of Rows: {self.number_of_rows}")
        
        if hasattr(self, 'argv') and self.argv:
            lines.append("Arguments:")
            if isinstance(self.argv, DFLConstant):
                lines.append(f"  Arg: {self.argv._type}: {self.argv._value}")
            else:
                lines.extend(f"  Arg {i}: {arg}" for i, arg in enumerate(self.argv))
                
        if self.keyword_args:
            lines.append("Keyword Arguments:")
            lines.extend(f"  {keyword.arg}: {keyword.value}" for keyword in self.keyword_args)
        
        return "\n".join(lines)

class InsertOperator(DFLNode):
    _fields = ("col_name", "insert")
    def __init__(self, col_name, insert, columns=None, api_name=None, caller=None, target=None ,argv=None, keyword_args=None):
        super().__init__(api_name=api_name, caller=caller, target=target, argv=argv, keyword_args=keyword_args, columns=columns)
        self.col_name = col_name
        self.insert = insert

        self.number_of_column = None
        self.number_of_rows = None
        self.columns = None

    def set_col_name(self, col_name):
        self.col_name = col_name

    def set_columns(self, columns):
        self.columns = columns
    
    def set_number_of_column(self, number_of_column):
        pass
    
    def set_number_of_rows(self, number_of_rows):
        pass

    def get_api_name(self):
        return self.api_name
    
    def print_op(self):
        """Return string representation of the InsertOperator."""
        lines = []
        lines.append(f"InsertOperator ID: {self.op_id}")
        lines.append(f"API Name: {self.api_name}")
        lines.append(f"Caller: {self.caller}")
        lines.append(f"Target: {self.target}")
        
        if isinstance(self.col_name, DFLConstant):
            lines.append(f"Column Name: {self.col_name._type}: {self.col_name._value}")
        else:
            lines.append(f"Column Name: {self.col_name}")
        
        lines.append(f"Insert: {self.insert}")
            
        lines.append(f"Number of Columns: {self.number_of_column}")
        lines.append(f"Number of Rows: {self.number_of_rows}")
        
        if isinstance(self.columns, DFLConstant):
            lines.append(f"Columns: {self.columns._type}: {self.columns._value}")
        else:
            lines.append(f"Columns: {self.columns}")
        
        if hasattr(self, 'argv') and self.argv:
            lines.append("Arguments:")
            lines.extend(f"  Arg {i}: {arg}" for i, arg in enumerate(self.argv))
                
        if self.keyword_args:
            lines.append("Keyword Arguments:")
            lines.extend(f"  {keyword.arg}: {keyword.value}" for keyword in self.keyword_args)
        
        return "\n".join(lines)
    
class SortOperator(DFLNode):
    _fields = ("sort_by", "order")
    def __init__(self, sort_by=None, order=None, columns=None, api_name=None, caller=None, target=None ,argv=None, keyword_args=None):
        super().__init__(api_name=api_name, caller=caller, target=target, argv=argv, keyword_args=keyword_args, columns=columns)
        self.sort_by = sort_by
        self.order = order
        self.number_of_column = None
        self.number_of_rows = None
        self.columns = None

    def set_col_name(self, col_name):
        self.col_name = col_name

    def set_columns(self, columns):
        self.columns = columns
    
    def set_number_of_column(self, number_of_column):
        pass
    
    def set_number_of_rows(self, number_of_rows):
        pass

    def get_api_name(self):
        return self.api_name
    
    def print_op(self):
        """Return string representation of the SortOperator."""
        lines = []
        lines.append(f"SortOperator ID: {self.op_id}")
        lines.append(f"API Name: {self.api_name}")
        lines.append(f"Caller: {self.caller}")
        lines.append(f"Target: {self.target}")
        
        if isinstance(self.sort_by, DFLConstant):
            lines.append("Sort By:")
            lines.append("  " + self.sort_by.print_op())
        else:
            lines.append(f"Sort By: {self.sort_by}")
            
        if isinstance(self.order, DFLConstant):
            lines.append(f"Order: {self.order._type}: {self.order._value}")
        else:
            lines.append(f"Order: {self.order}")
            
        lines.append(f"Number of Columns: {self.number_of_column}")
        lines.append(f"Number of Rows: {self.number_of_rows}")
        
        if isinstance(self.columns, DFLConstant):
            lines.append(f"Columns: {self.columns._type}: {self.columns._value}")
        else:
            lines.append(f"Columns: {self.columns}")
        
        if hasattr(self, 'col_name'):
            if isinstance(self.col_name, DFLConstant):
                lines.append(f"Column Name: {self.col_name._type}: {self.col_name._value}")
            else:
                lines.append(f"Column Name: {self.col_name}")
        
        if hasattr(self, 'argv') and self.argv:
            lines.append("Arguments:")
            lines.extend(f"  Arg {i}: {arg}" for i, arg in enumerate(self.argv))
                
        if self.keyword_args:
            lines.append("Keyword Arguments:")
            lines.extend(f"  {keyword.arg}: {keyword.value}" for keyword in self.keyword_args)
        
        return "\n".join(lines)

class ConstructOperator(DFLNode):
    _fields = ("value", "usecols", "names")
    def __init__(self, value, all_columns, used_columns, column_names, columns=None, api_name=None, caller=None, target=None ,argv=None, keyword_args=None):
        super().__init__(api_name=api_name, caller=caller, target=target, argv=argv, keyword_args=keyword_args, columns=columns)
        self.value = value
        self.all_columns = all_columns
        self.used_columns = used_columns
        self.column_names = column_names
        self.number_of_column = None
        self.number_of_rows = None

    def set_col_name(self, col_name):
        self.col_name = col_name

    def set_columns(self, columns):
        self.columns = columns
    
    def set_number_of_column(self, number_of_column):
        pass
    
    def set_number_of_rows(self, number_of_rows):
        pass

    def get_api_name(self):
        return self.api_name
    
    def print_op(self):
        """Return string representation of the ConstructOperator."""
        lines = []
        lines.append(f"ConstructOperator ID: {self.op_id}")
        lines.append(f"API Name: {self.api_name}")
        lines.append(f"Caller: {self.caller}")
        lines.append(f"Target: {self.target}")
        
        if isinstance(self.value, DFLConstant):
            lines.append(f"Value: {self.value._type}: {self.value._value}")
        else:
            lines.append(f"Value: {self.value}")
            
        if isinstance(self.all_columns, DFLConstant):
            lines.append(f"All Columns: {self.all_columns._type}: {self.all_columns._value}")
        else:
            lines.append(f"All Columns: {self.all_columns}")
            
        if isinstance(self.used_columns, DFLConstant):
            lines.append(f"Used Columns: {self.used_columns._type}: {self.used_columns._value}")
        else:
            lines.append(f"Used Columns: {self.used_columns}")
            
        if isinstance(self.column_names, DFLConstant):
            lines.append(f"Column Names: {self.column_names._type}: {self.column_names._value}")
        else:
            lines.append(f"Column Names: {self.column_names}")
            
        lines.append(f"Number of Columns: {self.number_of_column}")
        lines.append(f"Number of Rows: {self.number_of_rows}")
        
        if hasattr(self, 'col_name'):
            if isinstance(self.col_name, DFLConstant):
                lines.append(f"Column Name: {self.col_name._type}: {self.col_name._value}")
            else:
                lines.append(f"Column Name: {self.col_name}")
                
        if hasattr(self, 'columns'):
            if isinstance(self.columns, DFLConstant):
                lines.append(f"Columns: {self.columns._type}: {self.columns._value}")
            else:
                lines.append(f"Columns: {self.columns}")
        
        if hasattr(self, 'argv') and self.argv:
            lines.append("Arguments:")
            lines.extend(f"  Arg {i}: {arg}" for i, arg in enumerate(self.argv))
                
        if self.keyword_args:
            lines.append("Keyword Arguments:")
            lines.extend(f"  {keyword.arg}: {keyword.value}" for keyword in self.keyword_args)
        
        return "\n".join(lines)
    
class JoinOperator(DFLNode):
    def __init__(self, left, right, on=None, how='inner', target=None, columns=None, api_name=None, caller=None, argv=None, keyword_args=None):
        super().__init__(api_name=api_name, caller=caller, target=target, argv=argv, keyword_args=keyword_args, columns=columns)
        self.left = left
        self.right = right
        self.on = on
        self.how = how

    def print_op(self):
        lines = []
        lines.append(f"JoinOperator ID: {self.op_id}")
        lines.append(f"API Name: {self.api_name}")
        lines.append(f"Caller: {self.caller}")
        lines.append(f"Target: {self.target}")
        lines.append(f"Left: {self.left}")
        lines.append(f"Right: {self.right}")
        lines.append(f"On: {self.on}")
        lines.append(f"How: {self.how}")
        
        if isinstance(self.argv, DFLConstant):
            lines.append("Arguments:")
            lines.extend(f"  ARG {i}: {arg}" for i, arg in enumerate(self.argv._value))

        elif hasattr(self, 'argv') and self.argv:
            lines.append("Arguments:")
            lines.extend(f"  Arg {i}: {arg}" for i, arg in enumerate(self.argv))
                
        if self.keyword_args:
            lines.append("Keyword Arguments:")
            if isinstance(self.keyword_args, tuple): 
                lines.extend(f"  {key}: {value}" for key, value in self.keyword_args.items())
            elif isinstance(self.keyword_args,list):
                lines.extend(f"  {keyword.arg}: {keyword.value}" for keyword in self.keyword_args)
        
        return "\n".join(lines)

    def get_op(self):
        return f"api_name: {self.api_name}, caller:{self.caller}, left:{self.left}, right:{self.right}, on:{self.on}, how:{self.how}, target:{self.target}, args: {self.argv}, keyword_args: {self.keyword_args}\n"

class AttributeOperator(DFLNode):    
    def __init__(self, target=None, columns=None, api_name=None, caller=None, argv=None, keyword_args=None):
        super().__init__(api_name=api_name, caller=caller, target=target, argv=argv, keyword_args=keyword_args, columns=columns)
    
    def print_op(self):
        lines = []
        lines.append(f"AttributeOperator ID: {self.op_id}")
        lines.append(f"API Name: {self.api_name}")
        lines.append(f"Caller: {self.caller}")
        lines.append(f"Target: {self.target}")
        return "\n".join(lines)

class ApplyOperator(DFLNode):
    def __init__(self, func=None ,target=None, columns=None, api_name=None, caller=None, argv=None, keyword_args=None):
        super().__init__(api_name=api_name, caller=caller, target=target, argv=argv, keyword_args=keyword_args, columns=columns)
        self.func = func
    
    def print_op(self):
        lines = []
        lines.append(f"ApplyOperator ID: {self.op_id}")
        lines.append(f"API Name: {self.api_name}")
        lines.append(f"Caller: {self.caller}")
        lines.append(f"Target: {self.target}")
        lines.append(f"Function: {self.func}")
        
        if hasattr(self, 'argv') and self.argv:
            lines.append("Arguments:")
            lines.extend(f"  Arg {i}: {arg}" for i, arg in enumerate(self.argv))
                
        if self.keyword_args:
            lines.append("Keyword Arguments:")
            lines.extend(f"  {keyword.arg}: {keyword.value}" for keyword in self.keyword_args)
        
        return "\n".join(lines)

class ReshapeOperator(DFLNode):
    def __init__(self, target=None, columns=None, api_name=None, caller=None, argv=None, keyword_args=None):
        super().__init__(api_name=api_name, caller=caller, target=target, argv=argv, keyword_args=keyword_args, columns=columns)
    
    def print_op(self):
        lines = []
        lines.append(f"ReshapeOperator ID: {self.op_id}")
        lines.append(f"API Name: {self.api_name}")
        lines.append(f"Caller: {self.caller}")
        lines.append(f"Target: {self.target}")
        
        if hasattr(self, 'argv') and self.argv:
            lines.append("Arguments:")
            lines.extend(f"  Arg {i}: {arg}" for i, arg in enumerate(self.argv))
        
        if self.keyword_args:
            lines.append("Keyword Arguments:")
            lines.extend(f"  {keyword.arg}: {keyword.value}" for keyword in self.keyword_args)
        
        return "\n".join(lines)

class CopyOperator(DFLNode):
    _fields = ("deep",)
    def __init__(self, deep=True, columns=None, api_name="copy", caller=None, target=None, argv=None, keyword_args=None):
        super().__init__(api_name=api_name, caller=caller, target=target, argv=argv, keyword_args=keyword_args, columns=columns)
        self.deep = deep

    def print_op(self):
        lines = [
            f"CopyOperator ID: {self.op_id}",
            f"Caller: {self.caller}",
            f"Deep: {self.deep}",
        ]
        if self.keyword_args:
            lines.append("Keyword Arguments:")
            lines.extend(f"  {kw.arg}: {kw.value}" for kw in self.keyword_args)
        return "\n".join(lines)
    
class FunctionOperator(DFLNode):
    _fields = ("body", "decorated", "allowed_operators", "allowed_builtins", "allowed_stdlib", "allowed_syntax", "deterministic", "side_effect", "IO")
    def __init__(self, body=None, decorated=None, allowed_operators=None, allowed_builtins=None, allowed_stdlib=None, allowed_syntax=None, deterministic=None, side_effect=None, IO=None,
                  target=None, columns=None, api_name=None, caller=None, argv=None, keyword_args=None):
        super().__init__(api_name=api_name, caller=caller, target=target, argv=argv, keyword_args=keyword_args, columns=columns)
        self.body = body
        self.decorated = decorated
        self.allowed_operators = allowed_operators
        self.allowed_builtins = allowed_builtins
        self.allowed_stdlib = allowed_stdlib
        self.allowed_syntax = allowed_syntax
        self.deterministic = deterministic
        self.side_effect = side_effect
        self.IO = IO

    
    def print_op(self):
        lines = []
        lines.append(f"FunctionOperator ID: {self.op_id}")
        lines.append(f"API Name: {self.api_name}")
        lines.append(f"Caller: {self.caller}")
        lines.append(f"Target: {self.target}")
        
        # Function-specific fields
        if self.body is not None:
            lines.append(f"Body: {self.body}")
        
        if self.decorated is not None:
            lines.append(f"Decorated: {self.decorated}")
        
        if self.allowed_operators is not None:
            lines.append(f"Allowed Operators: {self.allowed_operators}")
        
        if self.allowed_builtins is not None:
            lines.append(f"Allowed Builtins: {self.allowed_builtins}")
        
        if self.allowed_stdlib is not None:
            lines.append(f"Allowed Stdlib: {self.allowed_stdlib}")
        
        if self.allowed_syntax is not None:
            lines.append(f"Allowed Syntax: {self.allowed_syntax}")
        
        if self.deterministic is not None:
            lines.append(f"Deterministic: {self.deterministic}")
        
        if self.side_effect is not None:
            lines.append(f"Side Effect: {self.side_effect}")
        
        if self.IO is not None:
            lines.append(f"IO: {self.IO}")
        
        if hasattr(self, 'argv') and self.argv:
            lines.append("Arguments:")
            lines.extend(f"  Arg {i}: {arg}" for i, arg in enumerate(self.argv))
        
        if self.keyword_args:
            lines.append("Keyword Arguments:")
            lines.extend(f"  {keyword.arg}: {keyword.value}" for keyword in self.keyword_args)
        
        return "\n".join(lines)

class LazyOperator(DFLNode):
    _fields = ("plan", "execute")
    def __init__(self, plan=None, execute=None, columns=None, api_name="lazy", caller=None, target=None, argv=None, keyword_args=None):
        super().__init__(api_name=api_name, caller=caller, target=target, argv=argv, keyword_args=keyword_args, columns=columns)
        self.plan = plan
        self.execute = execute

    def print_op(self):
        lines = [
            f"LazyOperator ID: {self.op_id}",
            f"Caller: {self.caller}",
            f"Plan: {self.plan}",
            f"Execute: {self.execute}",
        ]
        return "\n".join(lines)

class IterOperator(DFLNode):
    _fields = ("iterable", "body", "IO", "inplace")
    def __init__(self, iterable=None, body=None, IO=False, inplace=False, columns=None, api_name="iter", caller=None, target=None, argv=None, keyword_args=None):
        super().__init__(api_name=api_name, caller=caller, target=target, argv=argv, keyword_args=keyword_args, columns=columns)
        self.iterable = iterable
        self.body = body
        self.IO = IO
        self.inplace = inplace

    def print_op(self):
        lines = [
            f"IterOperator ID: {self.op_id}",
            f"Caller: {self.caller}",
            f"Iterable: {self.iterable}",
            f"Body: {self.body}",
            f"IO: {self.IO}",
            f"Inplace: {self.inplace}",
        ]
        return "\n".join(lines)

class BranchOperator(DFLNode):
    _fields = ("predicate", "true_branch", "false_branch", "IO", "inplace")
    def __init__(self, predicate=None, true_branch=None, false_branch=None, IO=False, inplace=False, columns=None, api_name="branch", caller=None, target=None, argv=None, keyword_args=None):
        super().__init__(api_name=api_name, caller=caller, target=target, argv=argv, keyword_args=keyword_args, columns=columns)
        self.predicate = predicate
        self.true_branch = true_branch
        self.false_branch = false_branch
        self.IO = IO
        self.inplace = inplace

    def print_op(self):
        lines = [
            f"BranchOperator ID: {self.op_id}",
            f"API Name: {self.api_name}",
            f"Caller: {self.caller}",
            f"Predicate: {self.predicate}",
            f"True Branch: {self.true_branch}",
            f"False Branch: {self.false_branch}",
            f"IO: {self.IO}",
            f"Inplace: {self.inplace}",
        ]
        return "\n".join(lines)

class BaseStmtExprVisitor(ast.NodeVisitor):
    def __init__(self, library):
        self.library = library
        self.is_df_op = False
        self.lhs_name = None
        self.ops = []
        self.op_table = {}
        self.symbol_table = {}
        self.update_targets = []
        self.op_id = 0
        self.var_mapping = {}
        self.func_table = {}

    def get_symbol_table(self):
        return self.symbol_table
    
    def get_op_table(self):
        return self.op_table
    
    def get_op_id(self):
        return self.op_id
        
    def update_symbol_table(self, symbol_table):
        self.symbol_table = symbol_table

    def get_ops(self):
        return self.ops
    
    def get_lhs_name(self):
        return self.lhs_name
    
    def get_comp_op(self, op):
        if isinstance(op, ast.LtE):
            api_name = "le"
        elif isinstance(op, ast.Lt):
            api_name = "lt"
        elif isinstance(op, ast.Gt):
            api_name = "gt"
        elif isinstance(op, ast.GtE):
            api_name = "ge"
        elif isinstance(op, ast.Eq):
            api_name = "eq"
        elif isinstance(op, ast.NotEq):
            api_name = "ne"
        elif isinstance(op, ast.In):
            api_name = "isin"
        elif isinstance(op, ast.NotIn):
            api_name = "isin_not"
        elif isinstance(op, ast.Is):
            api_name = "is"
        elif isinstance(op, ast.IsNot):
            api_name = "is_not"
        else:
            raise ValueError(f"Unsupported comparison operator: {op}")
        return api_name
    
    def get_bin_op(self, op):
        if isinstance(op, ast.Add):
            api_name = "add"
        elif isinstance(op, ast.Sub):
            api_name = "sub"
        elif isinstance(op, ast.Mult):
            api_name = "mul"
        elif isinstance(op, ast.Div):
            api_name = "div"
        elif isinstance(op, ast.FloorDiv):
            api_name = "floordiv"
        elif isinstance(op, ast.Mod):
            api_name = "mod"
        elif isinstance(op, ast.Pow):
            api_name = "pow"
        elif isinstance(op, ast.BitAnd):
            api_name = "&"
        elif isinstance(op, ast.BitOr):
            api_name = "|"
        else:
            api_name = None
        return api_name
    
    def get_unary_op(self, op):
        if isinstance(op, ast.Not) or isinstance(op, ast.Invert):
            api_name = "~"
        else:
            api_name = None
        return api_name
    
    def reverse_bin_op(self, op):
        if op == "add":
            api_name = "radd"
        elif op == "mul":
            api_name = "rmul"
        elif op == "sub":
            api_name = "rsub"
        elif op == "div":
            api_name = "rdiv"
        elif op == "floordiv":
            api_name = "rfloordiv"
        elif op == "mod":
            api_name = "rmod"
        elif op == "pow":
            api_name = "rpow"
        else:
            api_name = None
        return api_name
    
    def is_in_sym_tab(self, name):
        return name in self.symbol_table
    
    def is_in_op_tab(self, op_id):
        return op_id in self.op_table
    
    def is_in_var_mapping(self, name):
        return name in self.var_mapping

    def is_ast_subscript(self, node: ast.AST):
        return isinstance(node, ast.Subscript)
    
    def is_ast_name(self, node: ast.AST):
        return isinstance(node, ast.Name)

    def is_ast_attribute(self, node: ast.AST):
        return isinstance(node, ast.Attribute)

    def is_ast_call(self, node: ast.AST):
        return isinstance(node, ast.Call)

    def is_ast_unary_op(self, node: ast.AST):
        return isinstance(node, ast.UnaryOp)

    def is_ast_bin_op(self, node: ast.AST):
        return isinstance(node, ast.BinOp)
    
    def get_ast_name_id(self, node: ast.AST):
        return node.id
    
    def is_ast_compare(self, node: ast.AST):
        return isinstance(node, ast.Compare)
    
    def is_ast_constant(self, node: ast.AST):
        return isinstance(node, ast.Constant)
    
    def is_ast_dict(self, node: ast.AST):
        return isinstance(node, ast.Dict)

    def is_select_column(self, dfl_op: DFLNode):
        return isinstance(dfl_op, SelectOperator) and dfl_op.target == TARGET_COL

    def is_dfl_constant(self, dfl_node):
        return isinstance(dfl_node, DFLConstant)
    
    def is_ast_constant(self, node):
        return isinstance(node, ast.Constant)
    
    def is_ast_name(self, node):
        return isinstance(node, ast.Name)
    
    def is_ast_compare(self, node):
        return isinstance(node, ast.Compare)
    
    def is_ast_list(self, node):
        return isinstance(node, ast.List)

    def is_ast_tuple(self, node):
        return isinstance(node, ast.Tuple)
    
    def is_ast_lambda(self, node):
        return isinstance(node, ast.Lambda)
    
    def visit_python_arguments(self, argv):
        arg_list = []
        ### check df in arguments
        for arg in argv:
            arg_list.append(self.visit(arg))
        return arg_list
        
    
    def make_dfl_constant(self, node):
        if self.is_ast_constant(node):
            if isinstance(node.value, str):
                return DFLConstant(TYPE_STRING, node.value)
            elif type(node.value) is int:
                return DFLConstant(TYPE_INT, node.value)
            elif type(node.value) is bool:
                return DFLConstant(TYPE_BOOL, node.value)
            else:
                # For other types, use the Python type name as a string
                return DFLConstant(str(type(node.value).__name__), node.value)
        elif type(node) == str:
            return DFLConstant(TYPE_STRING, node)
        elif self.is_ast_list(node):
            elems = []
            for e in node.elts:
                elems.append(self.make_dfl_constant(e))
            return DFLConstant(TYPE_LIST, elems)
        elif type(node) == list and len(node) > 1:
            return DFLConstant(TYPE_LIST, node)
        elif self.is_ast_tuple(node):
            return DFLConstant(TYPE_TUPLE, node)
        elif type(node) == tuple:
            return DFLConstant(TYPE_TUPLE, node)
        elif type(node) == list and len(node) == 1:
            if isinstance(node[0], DFLConstant):
                return node[0]
            elif isinstance(node[0], int):
                return DFLConstant(TYPE_INT, node[0])
            elif isinstance(node[0], float):
                return DFLConstant(TYPE_FLOAT, node[0])
            elif isinstance(node[0], bool):
                return DFLConstant(TYPE_BOOL, node[0])
            else:
                return self.make_dfl_constant(node[0])
        elif type(node) == list:
            return DFLConstant(TYPE_LIST, node)
        elif self.is_ast_unary_op(node):
            if isinstance(node.op, ast.USub):
                if type(node.operand.value) is int:
                    return DFLConstant(TYPE_INT, -node.operand.value)
                elif type(node.operand.value) is float:
                    return DFLConstant(TYPE_FLOAT, -node.operand.value)
            elif isinstance(node.op, ast.UAdd):
                if type(node.operand.value) is int:
                    return DFLConstant(TYPE_INT, node.operand.value)
                elif type(node.operand.value) is float:
                    return DFLConstant(TYPE_FLOAT, node.operand.value)
        
    def visit_FunctionDef(self, node):
        self.func_table[node.name] = node
        if node.decorator_list:
            decorated = True

    def visit_IfExp(self, node):
        """Handle conditional expressions: value_if_true if condition else value_if_false"""
        # Visit all parts to check for DataFrame operations
        test_result = self.visit(node.test)
        body_result = self.visit(node.body)
        orelse_result = self.visit(node.orelse)

        # If any part is a DFL operator, we need to handle it specially
        if isinstance(test_result, DFLNode) or isinstance(body_result, DFLNode) or isinstance(orelse_result, DFLNode):
            # For now, return the AST node - the unparser will handle it
            return node

        # Return the original AST node for scalar conditionals
        return node

    def visit_BoolOp(self, node):
        """Handle boolean operations: a and b, a or b"""
        # Visit all values to check for DataFrame operations
        visited_values = [self.visit(v) for v in node.values]

        # If any value is a DFL operator, we need to handle it specially
        has_dfl = any(isinstance(v, DFLNode) for v in visited_values if v is not None)

        if has_dfl:
            # For boolean ops on DataFrames, return the AST - unparser handles it
            return node

        # Return the original AST node for scalar boolean operations
        return node

    def visit_If(self, node):
        """Handle if statements: map to BranchOperator"""
        # Visit the test condition
        predicate = self.visit(node.test)

        # Save symbol table state before visiting branches
        # Both branches should see the same starting state
        saved_symbol_table = dict(self.symbol_table)

        # Track ops before visiting each branch
        ops_before_body = len(self.ops)

        # Visit the body (true branch)
        for stmt in node.body:
            self.visit(stmt)

        # Capture ops created in true branch
        true_branch_ops = list(self.ops[ops_before_body:])
        ops_after_body = len(self.ops)

        # Restore symbol table for false branch (so it sees same state as true branch)
        self.symbol_table = dict(saved_symbol_table)

        # Visit the else branch (false branch) if present
        if node.orelse:
            for stmt in node.orelse:
                self.visit(stmt)

        # Capture ops created in false branch
        false_branch_ops = list(self.ops[ops_after_body:])

        # Check if there are DataFrame operations
        has_true_ops = len(true_branch_ops) > 0
        has_false_ops = len(false_branch_ops) > 0
        has_df_ops = has_true_ops or has_false_ops or isinstance(predicate, DFLNode)

        if has_df_ops:
            # Remove branch ops from main ops list - they'll be tracked by BranchOperator
            # We need to remove from ops_before_body onwards
            del self.ops[ops_before_body:]

            # Create BranchOperator with the condition and branch operations
            # Store op IDs for the branches
            true_branch_ids = [op.op_id for op in true_branch_ops if isinstance(op, DFLNode)]
            false_branch_ids = [op.op_id for op in false_branch_ops if isinstance(op, DFLNode)]

            # Handle predicate - if it's a DFLNode, use its op_id
            if isinstance(predicate, DFLNode):
                predicate_val = predicate.op_id
            else:
                predicate_val = predicate  # Keep the AST node

            dfl_op = BranchOperator(
                predicate=predicate_val,
                true_branch=true_branch_ids if true_branch_ids else None,
                false_branch=false_branch_ids if false_branch_ids else None,
                api_name="if",
                caller=None,
                target=None
            )
            dfl_op.set_op_id(self.op_id)
            # Store the original AST node for unparsing
            dfl_op._ast_node = node
            # Store the actual branch ops for unparsing
            dfl_op._true_branch_ops = true_branch_ops
            dfl_op._false_branch_ops = false_branch_ops
            self.op_table[self.op_id] = dfl_op
            self.op_id += 1
            self.ops.append(dfl_op)
            return dfl_op

        # If no DataFrame operations, return None (statement handled as-is)
        return None

    def transform_lambda_args(self, node, lambda_args):
        if isinstance(node, ast.Name):
            for arg in lambda_args:
                if node.id == arg.arg:
                    new_node = ast.Name(id=arg.arg + "_lambda", ctx=node.ctx)
                    new_node.lineno = node.lineno
                    new_node.col_offset = node.col_offset
                    return new_node
            return node
        elif isinstance(node, ast.AST):
            # For other AST nodes, recursively transform their fields
            new_node = type(node)()
            for field, value in ast.iter_fields(node):
                if isinstance(value, list):
                    new_value = [self.transform_lambda_args(item, lambda_args) for item in value]
                elif isinstance(value, ast.AST):
                    new_value = self.transform_lambda_args(value, lambda_args)
                else:
                    new_value = value
                setattr(new_node, field, new_value)
            if hasattr(node, 'lineno'):
                new_node.lineno = node.lineno
            if hasattr(node, 'col_offset'):
                new_node.col_offset = node.col_offset
            return new_node
        else:
            return node

    def visit_Lambda(self, node, caller):
        body = node.body
        args = node.args.args
        caller = self.op_table[caller]
        if isinstance(caller, GroupByOperator):
            target = TARGET_GROUP
        elif isinstance(caller, SelectOperator) and len(caller.columns) == 1:
            target = TARGET_COL
        else:
            target = caller.target
        original_body = body  # Keep original for fallback
        transformed_body = self.transform_lambda_args(body, args)
        self.symbol_table[args[0].arg + "_lambda"] = caller
        body = self.visit(transformed_body)
        self.symbol_table.pop(args[0].arg + "_lambda")
        # If visitor returns None or an AST node (not translated to DFL), preserve the original AST
        # This ensures lambda parameters like 'x' are not changed to 'x_lambda' in the output
        if body is None or isinstance(body, ast.AST):
            body = original_body
        dfl_op = FunctionOperator(
            body=body,
            decorated=False,
            allowed_operators=None,
            allowed_builtins=None,
            allowed_stdlib=None,
            allowed_syntax=None,
            deterministic=None,
            side_effect=None,
            IO=None,
            target=target,
            api_name="lambda",
            caller=caller.op_id,
            argv=args,
            keyword_args=None
        )
        dfl_op.set_op_id(self.op_id)
        self.op_table[self.op_id] = dfl_op
        self.op_id += 1
        self.ops.append(dfl_op)
        return dfl_op