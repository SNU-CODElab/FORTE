import os
import time
import signal
import argparse
import csv
import gc
import ast

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

from forte.Py2DFLTranslator.py2dfl_translator import DFLTranslator
from forte.optimizer.online_optimizer import optimize

DEFAULT_BENCH_ROOT  = os.path.join(ROOT, "benchmark", "PDS-H-bench")
DEFAULT_OUTPUT_ROOT = os.path.join(ROOT, "evaluation", "reproduced", "PDS-H")
DEFAULT_DATA_ROOT   = os.path.join(ROOT, "evaluation", "datasets")

class TimeoutError(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutError("Timeout")

FORTE_LIB_MAP = {
    "Pandas":        "pandas",
    "Modin":         "modin",
    "Polars":        "polars",
    "PandasOnSpark": "pd-on-spark",
}

def run_forte_query(framework, query_file, scale, data_root, timeout):
    if framework == "Modin":
        import ray
        ray.init(
            _temp_dir="/tmp/modin_ray_tmp",
            num_cpus=16,
            _system_config={"local_fs_capacity_threshold": 0.99},
        )

    try:
        with open(query_file, "r") as f:
            original_code = f.read()

        injected_prefix = (
            f"SCALE = {repr(scale)}\n"
            f"DATA_ROOT = {repr(data_root)}\n"
        )
        src = injected_prefix + original_code

        forte_lib = FORTE_LIB_MAP[framework]

        signal.alarm(timeout)

        # --- overhead: parsing + translation + optimize ---
        over_start = time.perf_counter()
        tree = ast.parse(src)
        dfl = DFLTranslator(forte_lib).build(tree)
        opt_dfl = optimize(dfl, forte_lib)
        over_end = time.perf_counter()
        overhead_time = over_end - over_start

        # --- execute time ---
        exec_start = time.perf_counter()
        opt_dfl.execute()
        exec_end = time.perf_counter()
        exec_time = exec_end - exec_start

        return exec_time, overhead_time

    except TimeoutError:
        return -1, -1
    finally:
        gc.collect()
        signal.alarm(0)
        if framework == "Modin":
            try:
                ray.shutdown()
            except Exception:
                pass

def run_one_query(framework, query_index, scale, data_root,
                  iterations, timeout, output_csv, query_dir):
    fw_label = f"{framework}"

    query_file = os.path.join(query_dir, f"q{query_index}.py")

    exec_timings = []
    overhead_timings = []
    warmup_done = False

    for i in range(iterations):
        exec_t, over_t = run_forte_query(
            framework=framework,
            query_file=query_file,
            scale=scale,
            data_root=data_root,
            timeout=timeout,
        )

        print(
            f"[{fw_label}] q{query_index} scale={scale} "
            f"iter={i+1}/{iterations} : exec={exec_t:.6f}, overhead={over_t:.6f}"
        )

        if not warmup_done:
            warmup_done = True
            if exec_t == -1:
                exec_timings = [-1] * (iterations - 1)
                overhead_timings = [-1] * (iterations - 1)
                break
            continue

        exec_timings.append(exec_t)
        overhead_timings.append(over_t)

        if exec_t == -1:
            remaining = (iterations - 1) - len(exec_timings)
            exec_timings.extend([-1] * remaining)
            overhead_timings.extend([-1] * remaining)
            break

    valid_exec = [x for x in exec_timings if x != -1]
    valid_over = [x for x in overhead_timings if x != -1]

    base_latency = sum(valid_exec) / len(valid_exec) if len(valid_exec) > 0 else -1.0
    overhead_latency = sum(valid_over) / len(valid_over) if len(valid_over) > 0 else -1.0

    file_exists = os.path.exists(output_csv)
    with open(output_csv, "a", newline="") as f:
        wr = csv.writer(f)
        if not file_exists:
            wr.writerow([
                "framework", "query", "scale_factor",
                "base_latency", "overhead_latency"
            ])
        wr.writerow([
            fw_label,
            f"q{query_index}",
            scale,
            base_latency,
            overhead_latency,
        ])
    print(
        f"[{fw_label}] q{query_index}, scale={scale}: "
        f"avg_exec={base_latency}, avg_overhead={overhead_latency}"
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench-root", default=DEFAULT_BENCH_ROOT,
                        help="Directory containing per-framework q files.")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT,
                        help="Output root for CSV results.")
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--iterations", type=int, default=11)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--scales", nargs="+", default=["1", "10", "20"])
    parser.add_argument("--queries", nargs="+",
                        default=[str(i) for i in range(1, 23)])
    args = parser.parse_args()

    frameworks = ["Pandas", "Modin", "Polars", "PandasOnSpark"]

    os.makedirs(args.output_root, exist_ok=True)

    signal.signal(signal.SIGALRM, timeout_handler)

    for fw in frameworks:
        print("\n======================================")
        print(f"Running FORTE + {fw}")
        print("======================================")

        fw_query_dir = os.path.join(args.bench_root, fw)
        fw_output_dir = os.path.join(args.output_root, fw)
        os.makedirs(fw_output_dir, exist_ok=True)

        output_csv = os.path.join(fw_output_dir, "forte_latency.csv")

        for qid in args.queries:
            for scale in args.scales:
                run_one_query(
                    framework=fw,
                    query_index=qid,
                    scale=scale,
                    data_root=args.data_root,
                    iterations=args.iterations,
                    timeout=args.timeout,
                    output_csv=output_csv,
                    query_dir=fw_query_dir
                )

if __name__ == "__main__":
    main()