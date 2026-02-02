import polars as pl
import numpy as np
from collections import Counter
import itertools
from typing import Dict
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import json

class PGColumnStats:
    def __init__(self, series, mcv_k=10, buckets=100, verbose=True):
        self.verbose = verbose
        start_time1 = time.time()
        self.total, self.null_count, self.null_frac, nonnull = self.get_total_null_frac(series)
        self.n_distinct = nonnull.n_unique()
        end_time1 = time.time()
        if self.verbose:
            print(f"Time taken to calculate null count and distinct values: {end_time1 - start_time1:.2f} seconds")
        
        start_time2 = time.time()
        vc = nonnull.value_counts(sort=True)
        vc_ = vc.head(mcv_k)
        self.mcv_vals = list(vc_[f'{series.name}'])
        self.mcv_freqs = list(vc_['count'] / vc['count'].sum())
        self.sum_mcv_freq = sum(self.mcv_freqs)
        end_time2 = time.time()
        if self.verbose:
            print(f"Time taken to calculate MCV values and frequencies: {end_time2 - start_time2:.2f} seconds")
        
        start_time3 = time.time()
        tail = nonnull.filter(~nonnull.is_in(self.mcv_vals))

        dtype = series.dtype
        is_numeric = getattr(dtype, "is_numeric", None)
        if callable(is_numeric):
            is_num = dtype.is_numeric()
        else:
            is_num = False

        is_hist_eligible = (
            is_num
            or dtype in (pl.Date, pl.Datetime, pl.Time, pl.Duration)
        )

        if len(tail) == 0 or buckets == 0 or not is_hist_eligible:
            self.hist_bounds = []
            self.hist_freqs = []
        else:
            tail_array = tail.to_numpy()
            n_values = len(tail_array)
            
            start_time_bounds = time.time()
            percentiles = np.linspace(0, 100, buckets + 1)
            self.hist_bounds = np.percentile(tail_array, percentiles).tolist()
            end_time_bounds = time.time()
            if self.verbose:
                print(f"Time taken to construct histogram bounds: {end_time_bounds - start_time_bounds:.2f} seconds")
            
            start_time_freqs = time.time()
            self.hist_freqs = []
            
            for i in range(buckets):
                if i == 0:
                    mask = (tail_array >= self.hist_bounds[i]) & (tail_array <= self.hist_bounds[i+1])
                else:
                    mask = (tail_array > self.hist_bounds[i]) & (tail_array <= self.hist_bounds[i+1])
                count = np.sum(mask)
                self.hist_freqs.append(count / n_values)
            
            end_time_freqs = time.time()
            if self.verbose:
                print(f"Time taken to construct histogram frequencies: {end_time_freqs - start_time_freqs:.2f} seconds")
        
        end_time3 = time.time()
        if self.verbose:
            print(f"Time taken to construct histogram: {end_time3 - start_time3:.2f} seconds")
        
        start_time4 = time.time()
        self.buckets = max(0, len(self.hist_bounds) - 1)
        self.tail_mass = 1 - self.null_frac - self.sum_mcv_freq
        end_time4 = time.time()
        if self.verbose:
            print(f"Time taken to construct tail mass: {end_time4 - start_time4:.2f} seconds")

    
    def get_total_null_frac(self, series):
        total = len(series)
        nonnull = series.drop_nulls()
        null_count = total - len(nonnull)
        null_frac = null_count / total
        return total, null_count, null_frac, nonnull

    def to_dict(self) -> Dict:
        return {
            "total": self.total,
            "null_count": self.null_count,
            "null_frac": self.null_frac,
            "n_distinct": self.n_distinct,
            "mcv_vals": self.mcv_vals,
            "mcv_freqs": self.mcv_freqs,
            "sum_mcv_freq": self.sum_mcv_freq,
            "hist_bounds": self.hist_bounds,
            "hist_freqs": self.hist_freqs,
            "buckets": self.buckets,
            "tail_mass": self.tail_mass,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "PGColumnStats":
        obj = cls.__new__(cls)
        obj.total = d["total"]
        obj.null_count = d["null_count"]
        obj.null_frac = d["null_frac"]
        obj.n_distinct = d["n_distinct"]
        obj.mcv_vals = d["mcv_vals"]
        obj.mcv_freqs = d["mcv_freqs"]
        obj.sum_mcv_freq = d["sum_mcv_freq"]
        obj.hist_bounds = d["hist_bounds"]
        obj.hist_freqs = d["hist_freqs"]
        obj.buckets = d["buckets"]
        obj.tail_mass = d["tail_mass"]
        obj.verbose = True
        return obj

    def selectivity_eq(self, value):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return self.null_frac
        
        if value in self.mcv_vals:
            return self.mcv_freqs[self.mcv_vals.index(value)]
        
        other_mass = self.tail_mass
        other_distinct = max(1, self.n_distinct - len(self.mcv_vals))
        return other_mass / other_distinct

    def selectivity_range(self, op, value):
        mcv_sel = sum(f for v, f in zip(self.mcv_vals, self.mcv_freqs)
                      if {'<': v < value, '<=': v <= value, 
                          '>': v > value, '>=': v >= value}[op])
        
        hist_sel = 0.0
        if self.buckets > 0:
            hist_sel = self._histogram_selectivity(op, value)
        
        return mcv_sel + self.tail_mass * hist_sel

    def _histogram_selectivity(self, op, value):
        if not self.hist_bounds:
            return 0.0
        
        total_sel = 0.0
        
        for i in range(self.buckets):
            bucket_low = self.hist_bounds[i]
            bucket_high = self.hist_bounds[i + 1]
            bucket_freq = self.hist_freqs[i]
            
            if op == '<':
                if bucket_high < value:
                    total_sel += bucket_freq
                elif bucket_low < value < bucket_high:
                    frac = (value - bucket_low) / (bucket_high - bucket_low)
                    total_sel += bucket_freq * frac
            elif op == '<=':
                if bucket_high <= value:
                    total_sel += bucket_freq
                elif bucket_low <= value < bucket_high:
                    frac = (value - bucket_low) / (bucket_high - bucket_low)
                    total_sel += bucket_freq * frac
            elif op == '>':
                if bucket_low > value:
                    total_sel += bucket_freq
                elif bucket_low < value < bucket_high:
                    frac = (bucket_high - value) / (bucket_high - bucket_low)
                    total_sel += bucket_freq * frac
            elif op == '>=':
                if bucket_low >= value:
                    total_sel += bucket_freq
                elif bucket_low < value <= bucket_high:
                    frac = (bucket_high - value) / (bucket_high - bucket_low)
                    total_sel += bucket_freq * frac
        
        return total_sel

    def selectivity_between(self, low_value, high_value):
        return (self.selectivity_range('>=', low_value) - 
                self.selectivity_range('>', high_value))


class PGMultiMCV:
    def __init__(self, df, cols, k=10):
        self.cols = list(cols)
        self.key = tuple(cols)
        data = df.select(cols).drop_nulls()
        pairs = list(zip(*(data[c].to_list() for c in cols)))
        ctr = Counter(pairs)
        total = sum(ctr.values())
        common = ctr.most_common(k)
        self.mcv = {tup: freq/total for tup, freq in common}
        self.sum_mcv = sum(self.mcv.values())

    def to_dict(self) -> Dict:
        """
        Convert to a JSON-serializable dict.
        Note: tuple keys in self.mcv are converted to list for JSON.
        """
        return {
            "cols": self.cols,
            "mcv_items": [
                [list(key), val] for key, val in self.mcv.items()
            ],
            "sum_mcv": self.sum_mcv,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "PGMultiMCV":
        """Reconstruct PGMultiMCV from its serialized dict."""
        obj = cls.__new__(cls)  # bypass __init__
        obj.cols = d["cols"]
        obj.key = tuple(obj.cols)
        obj.mcv = {tuple(k): v for k, v in d["mcv_items"]}
        obj.sum_mcv = d["sum_mcv"]
        return obj

    def match_selectivity(self, values):
        return self.mcv.get(tuple(values), 0.0)


##===----------------------------------------------------------------------===##
## Initialize PGEstimator with parallel column statistics collection.
## 
## Args:
##     df: Polars DataFrame
##     mcv_k: Number of most common values to track
##     buckets: Number of histogram buckets
##     multi_mcv_k: Number of multivariate MCV entries
##     n_jobs: Number of parallel jobs (None = auto-detect, 1 = sequential)
##     collect_multi_mcv: What multi-MCV to collect:
##         - 'pairs': Collect all 2-column combinations (default)
##         - 'all': Collect all combinations up to 3 columns
##         - None or False: Don't collect multi-MCV automatically
##     verbose: Whether to print timing information
##===----------------------------------------------------------------------===##
class PGEstimator:
    def __init__(self, df, mcv_k=10, buckets=100, multi_mcv_k=10, n_jobs=None, 
                 collect_multi_mcv='pairs', verbose=True):
        self.df = df
        self.verbose = verbose
        self.mcv_k = mcv_k
        self.buckets = buckets
        self.multi_k = multi_mcv_k
        
        if n_jobs is None:
            n_jobs = min(len(df.columns), os.cpu_count() or 1)
        n_jobs = max(1, n_jobs)
        
        if n_jobs == 1 or len(df.columns) == 1:
            if self.verbose:
                print("Processing columns sequentially...")
            self.cols = {c: PGColumnStats(df[c], mcv_k, buckets, verbose=verbose) 
                         for c in df.columns}
        else:
            if self.verbose:
                print(f"Processing {len(df.columns)} columns in parallel with {n_jobs} workers...")
            start_time = time.time()
            self.cols = {}
            
            def process_column(col_name):
                return col_name, PGColumnStats(df[col_name], mcv_k, buckets, verbose=True)
            
            with ThreadPoolExecutor(max_workers=n_jobs) as executor:
                future_to_col = {executor.submit(process_column, col): col 
                                 for col in df.columns}
                
                for future in as_completed(future_to_col):
                    col_name, stats = future.result()
                    self.cols[col_name] = stats
                    if self.verbose:
                        print(f"Completed processing column: {col_name}")
            
            end_time = time.time()
            if self.verbose:
                print(f"Total time for parallel column processing: {end_time - start_time:.2f} seconds")
        
        self.multi = {}
        self._collect_multi_mcv(collect_multi_mcv, n_jobs)
        
        self.correlation_stats = {}
    
    def _collect_multi_mcv(self, collect_multi_mcv, n_jobs):
        if not collect_multi_mcv or collect_multi_mcv is False:
            return
        
        col_combinations = []
        if collect_multi_mcv == 'pairs':
            col_combinations = list(itertools.combinations(self.df.columns, 2))
        elif collect_multi_mcv == 'all':
            for r in range(2, min(4, len(self.df.columns) + 1)):
                col_combinations.extend(itertools.combinations(self.df.columns, r))
        else:
            if isinstance(collect_multi_mcv, (list, tuple)):
                col_combinations = [tuple(c) if isinstance(c, (list, tuple)) else c 
                                    for c in collect_multi_mcv]
            else:
                return
        
        if len(col_combinations) == 0:
            return
        
        if self.verbose:
            print(f"Collecting multi-MCV statistics for {len(col_combinations)} column combinations...")
        
        start_time = time.time()
        
        if n_jobs == 1 or len(col_combinations) == 1:
            for col_tuple in col_combinations:
                self.multi[tuple(col_tuple)] = PGMultiMCV(self.df, col_tuple, self.multi_k)
        else:
            def process_multi_mcv(col_tuple):
                return col_tuple, PGMultiMCV(self.df, col_tuple, self.multi_k)
            
            with ThreadPoolExecutor(max_workers=n_jobs) as executor:
                future_to_tuple = {executor.submit(process_multi_mcv, col_tuple): col_tuple 
                                   for col_tuple in col_combinations}
                
                for future in as_completed(future_to_tuple):
                    col_tuple, multi_mcv = future.result()
                    self.multi[tuple(col_tuple)] = multi_mcv
                    if self.verbose:
                        print(f"Completed multi-MCV for columns: {col_tuple}")
        
        end_time = time.time()
        if self.verbose:
            print(f"Total time for multi-MCV collection: {end_time - start_time:.2f} seconds")


    def to_dict(self) -> Dict:
        return {
            "mcv_k": self.mcv_k,
            "buckets": self.buckets,
            "multi_k": self.multi_k,
            "columns": list(self.cols.keys()),
            "cols": {col: stats.to_dict() for col, stats in self.cols.items()},
            "multi": [mc.to_dict() for mc in self.multi.values()],
        }

    @classmethod
    def from_dict(cls, df: pl.DataFrame, d: Dict, verbose: bool = False) -> "PGEstimator":
        obj = cls.__new__(cls)
        obj.df = df
        obj.verbose = verbose
        obj.mcv_k = d["mcv_k"]
        obj.buckets = d["buckets"]
        obj.multi_k = d.get("multi_k", 10)
        obj.cols = {
            col: PGColumnStats.from_dict(stats_dict)
            for col, stats_dict in d["cols"].items()
        }
        obj.multi = {}
        for mc_dict in d.get("multi", []):
            mc = PGMultiMCV.from_dict(mc_dict)
            obj.multi[tuple(mc.cols)] = mc
        obj.correlation_stats = {}
        return obj

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def load(cls, df: pl.DataFrame, path: str, verbose: bool = False) -> "PGEstimator":
        with open(path, "r") as f:
            data = json.load(f)
        return cls.from_dict(df, data, verbose=verbose)

    def add_multi_mcv(self, col_tuple):
        self.multi[tuple(col_tuple)] = PGMultiMCV(self.df, col_tuple, self.multi_k)

    def selectivity_and(self, filters):
        for cols in self.multi:
            if set(cols) == set(f[0] for f in filters):
                vals = [f[2] for f in filters]
                msel = self.multi[cols].match_selectivity(vals)
                if msel > 0:
                    return msel
        
        sel = 1.0
        for col, op, val in filters:
            if op == '=':
                s = self.cols[col].selectivity_eq(val)
            elif op in ['<', '<=', '>', '>=']:
                s = self.cols[col].selectivity_range(op, val)
            else:
                s = self._handle_other_operators(col, op, val)
            sel *= s
        
        return sel

    def _handle_other_operators(self, col, op, val):
        if op == 'IN':
            if not val:
                return 0.0
            return min(1.0, len(val) * self.cols[col].selectivity_eq(val[0]))
        else:
            return self.cols[col].selectivity_eq(val)

    def selectivity_or(self, or_filters):
        if len(or_filters) == 1:
            return self.selectivity_and(or_filters[0])
        
        total_sel = 0.0
        for filters in or_filters:
            sel = self.selectivity_and(filters)
            total_sel += sel
        if len(or_filters) == 2:
            selA = self.selectivity_and(or_filters[0])
            selB = self.selectivity_and(or_filters[1])
            return selA + selB - selA * selB
        else:
            return min(1.0, total_sel)

    def estimated_rows(self, and_filters=None, or_filters=None):
        if or_filters:
            sel = self.selectivity_or(or_filters)
        else:
            sel = self.selectivity_and(and_filters or [])
        return int(sel * len(self.df))

    def estimate_groupby(self, group_cols, agg_cols=None):
        distinct_groups = 1
        for col in group_cols:
            if col in self.cols:
                distinct_groups *= min(self.cols[col].n_distinct, len(self.df))
        
        reduction_factor = 0.8
        estimated_rows = int(distinct_groups * reduction_factor)
        
        return estimated_rows

    def estimate_sort(self, sort_cols):
        return len(self.df)

    def estimate_limit(self, limit_n):
        return min(limit_n, len(self.df))

    def estimate_distinct(self, distinct_cols):
        distinct_vals = 1
        for col in distinct_cols:
            if col in self.cols:
                distinct_vals *= self.cols[col].n_distinct
        
        return min(distinct_vals, len(self.df))

    def estimate_sort_cost(self, sort_cols):
        n = len(self.df)
        if n <= 1:
            return 0.0
        return n * float(np.log2(n))

    def get_column_stats(self, column):
        return self.cols.get(column)

    def get_multi_mcv_stats(self, columns):
        return self.multi.get(tuple(columns))