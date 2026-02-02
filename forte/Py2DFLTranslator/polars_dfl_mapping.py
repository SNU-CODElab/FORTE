READ_OP = [
    # Eager
    "read_csv", "read_parquet", "read_json", "read_ndjson", "read_excel",
    "read_ipc", "read_ipc_stream", "read_ipc_schema", "read_avro",
    "read_delta", "read_database", "read_database_uri", "read_ods",
    "read_clipboard",  
    # Lazy
    "scan_csv", "scan_parquet", "scan_ndjson", "scan_ipc",
    "scan_delta", "scan_iceberg", "scan_pyarrow_dataset",
]

CONSTRUCT_OP = [
    "DataFrame", "Series", "LazyFrame", "Schema", "Field", "Expr",
    "Struct", "List", "Array", "Binary", "Utf8", "String", "Date",
    "Datetime", "Duration", "Time", "Decimal", "Categorical", "Enum",
    "from_arrow", "from_pandas", "from_numpy", "from_dict",
    "from_dicts", "from_records", "from_epoch", "dataframe", "series",
]

COPY_OP = ["clone"]

SELECT_OP = [
"bottom_k",
"drop",
"drop_in_place",
"drop_nulls",
"filter",
"gather_every",
"get_column",
"get_column_index",
"get_columns",
"head",
"item",
"limit",
"row",
"rows",
"rows_by_key",
"sample",
"select",
"select_seq",
"slice",
"tail",
"top_k",
"unique",
"first", 
"last",
"take", 
"gather", 
"arg_where", 
"nth",
"top_k_by",
"bottom_k_by",
]

JOIN_OP = [
"join",
"extend",
"hstack",
"vstack",
"join_asof",
"concat",
"merge_sorted"
]

AGG_OP = [
"null_count",
"approx_n_unique",
"unique_counts",
"value_counts", 
"cov", 
"describe",
"kurtosis",
"skew", 
"arg_min", 
"arg_max",
"agg",
"corr",
"count",
"fold",
"hash_rows",
"max",
"max_horizontal",
"mean",
"mean_horizontal",
"median",
"merge_sorted",
"min",
"min_horizontal",
"n_unique",
"null_count",
"product",
"quantile",
"std",
"sum",
"sum_horizontal",
"var",
"len",
"rolling_sum",
"rolling_mean",
"rolling_min",
"rolling_max",
"rolling_median", 
"rolling_quantile", 
"rolling_std", 
"rolling_var",
"rolling_skew", 
"rolling_cov", 
"rolling_corr", 
"rolling_map",
]

UPDATE_OP = [
"forward_fill",
"backward_fill",
"set_sorted",
"reinterpret",
"shrink_dtype",
"round_sig_figs",
"reverse",
"clip",
"replace",
"replace_strict",
"interpolate_by",
"<",
">",
"==",
"!=",
">=",
"<=",
"+",
"-",
"*",
"/",
"%",
"**",
"//",
"&", 
"|",
"^", 
"diff",
"alias",
"is_between",
"is_null",
"not_",
"is_in",
"round",
"cast",
"fill_nan",
"fill_null",
"interpolate",
"is_duplicated",
"is_unique",
"rename",
"replace_column",
"shift",
"update",
"cum_sum",
"cum_min", 
"cum_max", 
"cum_prod",
"cum_count",
"ewm_mean",
"ewm_std",
"ewm_var",
"ewm_mean_by",
"str.concat", "str.contains", "str.contains_any", "str.count_matches",
"str.decode", "str.encode", "str.ends_with", "str.extract", "str.extract_all",
"str.extract_groups", "str.extract_many",
"str.find", "str.join", "str.json_decode", "str.json_path_match",
"str.len_bytes", "str.len_chars",
"str.pad_end", "str.pad_start",
"str.replace", "str.replace_all", "str.replace_many",
"str.reverse", "str.slice", "str.split", "str.split_exact", "str.splitn",
"str.starts_with",
"str.strip_chars", "str.strip_chars_end", "str.strip_chars_start",
"str.strip_prefix", "str.strip_suffix",
"str.strptime", "str.to_date", "str.to_datetime", "str.to_decimal",
"str.to_integer", "str.to_lowercase", "str.to_time", "str.to_titlecase",
"str.to_uppercase", "str.zfill",
"str.head", "str.tail",
"dt.add_business_days", "dt.base_utc_offset", "dt.cast_time_unit",
"dt.century", "dt.combine", "dt.convert_time_zone", 
"dt.dst_offset", "dt.epoch", 
"dt.is_leap_year", "dt.iso_year", "dt.microsecond", "dt.millennium",
"dt.month_end", "dt.month_start",
"dt.nanosecond", "dt.offset_by", "dt.ordinal_day", "dt.quarter",
"dt.replace_time_zone", "dt.round", "dt.second", "dt.strftime",
"dt.to_string", "dt.total_days", "dt.total_hours",
"dt.total_microseconds", "dt.total_milliseconds", "dt.total_minutes",
"dt.total_nanoseconds", "dt.total_seconds",
"dt.truncate", "dt.week", "dt.weekday", "dt.with_time_unit",
]

GROUPBY_OP = [
"group_by", "group_by_dynamic", "partition_by", "over"
]

INSERT_OP = [
"with_columns",
"with_columns_seq",
"insert_column",
"map_rows",
"with_row_count",
"with_row_index",
]

APPLY_OP = [
"map_elements", 
"map_batches", 
"map_groups", 
"pipe",
]

ITERATION_OP = [
"iter_rows", "iter_columns", "iter_slices", "rows"
]

ATTRIBUTE_OP = [
"equals", 
"schema",
"collect_schema",
"dtypes",
"columns",
"shape",
"height",
"width",
"n_chunks",
"estimated_size", 
"is_empty",
"glimpse",
"meta",
"name",
"dt.datetime", "dt.day",
"dt.millisecond", "dt.minute", "dt.month", 
"dt.time",
"dt.date",
"dt.year",
"dt.hour",
"dt.timestamp"
]

SORT_OP = [
"sort", "sort_by", "arg_sort", "arg_sort_by"
]

RESHAPE_OP = [
"pivot", "unpivot", "melt", "explode", "implode", "unnest", "to_dummies",
"transpose", "reshape", "rechunk", "hstack", "vstack",
"insert_column", "replace_column", "rename",
"with_row_count", "with_row_index", "align_frames", "upsample",
"to_struct", "to_series","str.explode",
]

LAZY_OP = [
    "lazy", "collect", "collect_all",
    "collect_all_async"
]