import os
import time
import signal
import argparse
import csv
import gc
import ast

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

from forte.Py2DFLTranslator.py2dfl_translator import DFLTranslator
from forte.optimizer.online_optimizer import cross_compile

DEFAULT_BENCH_ROOT  = os.path.join(ROOT, "benchmark", "PDS-H-bench")
DEFAULT_OUTPUT_ROOT = os.path.join(ROOT, "evaluation", "reproduced", "PDS-H-cross")
DEFAULT_DATA_ROOT   = os.path.join(ROOT, "evaluation", "datasets")

class TimeoutError(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutError("Timeout")

FORTE_LIB_MAP = {
    "Pandas": "pandas",
    "Modin":  "modin",
    "Polars": "polars",
}

SRC_FRAMEWORKS = ["Pandas", "Modin"]
TAR_FRAMEWORK  = "Polars"


def run_cross_compile_query(src_fw, query_file, scale, data_root, timeout):
    try:
        with open(query_file, "r") as f:
            original_code = f.read()

        injected_prefix = (
            f"SCALE = {repr(scale)}\n"
            f"DATA_ROOT = {repr(data_root)}\n"
        )
        src = injected_prefix + original_code

        src_lib = FORTE_LIB_MAP[src_fw]
        tar_lib = FORTE_LIB_MAP[TAR_FRAMEWORK]

        signal.alarm(timeout)

        start = time.perf_counter()
        tree = ast.parse(src)
        dfl = DFLTranslator(src_lib).build(tree)
        cross_compile(dfl, src_lib, tar_lib)
        end = time.perf_counter()
        return end - start

    except TimeoutError:
        return -1
    finally:
        gc.collect()
        signal.alarm(0)


def run_one_query_cross(src_fw, query_index, scale,
                        bench_root, data_root, iterations,
                        timeout, output_csv):
    fw_label = f"{src_fw}"

    src_dir = os.path.join(bench_root, src_fw)
    query_file = os.path.join(src_dir, f"q{query_index}.py")

    if not os.path.exists(query_file):
        print(f"[{fw_label}] q{query_index} scale={scale}: file not found at {query_file}, skipping.")
        return

    timings = []
    warmup_done = False

    for i in range(iterations):
        t = run_cross_compile_query(
            src_fw=src_fw,
            query_file=query_file,
            scale=scale,
            data_root=data_root,
            timeout=timeout,
        )

        print(
            f"[{fw_label}] q{query_index} scale={scale} "
            f"iter={i+1}/{iterations} : {t:.6f}"
        )

        if not warmup_done:
            warmup_done = True
            if t == -1:
                timings = [-1] * (iterations - 1)
                break
            continue

        timings.append(t)

        if t == -1:
            remaining = (iterations - 1) - len(timings)
            timings.extend([-1] * remaining)
            break

    valid = [x for x in timings if x != -1]
    base_latency = sum(valid) / len(valid) if len(valid) > 0 else -1.0
    overhead_latency = 0.0

    file_exists = os.path.exists(output_csv)
    with open(output_csv, "a", newline="") as f:
        wr = csv.writer(f)
        if not file_exists:
            wr.writerow([
                "framework",
                "query",
                "scale_factor",
                "base_latency",
                "overhead_latency",
            ])
        wr.writerow([
            fw_label,
            f"q{query_index}",
            scale,
            base_latency,
            overhead_latency,
        ])

    print(f"[{fw_label}] q{query_index}, scale={scale}: avg={base_latency}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench-root", default=DEFAULT_BENCH_ROOT,
                        help="Directory containing per-framework PDS-H q files.")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT,
                        help="Output root for CSV results of cross-compile.")
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT,
                        help="Root directory of PDS-H datasets.")
    parser.add_argument("--iterations", type=int, default=11,
                        help="Total iterations including 1 warmup.")
    parser.add_argument("--timeout", type=int, default=3600,
                        help="Timeout per iteration (seconds).")
    parser.add_argument("--scales", nargs="+",
                        default=["4"],
                        help="Scale factors to run (e.g., 1 10 20).")
    parser.add_argument("--queries", nargs="+",
                        default=[str(i) for i in range(1, 23)],
                        help="Query indices to run (e.g., 1 2 3 ... 22).")
    parser.add_argument("--src-frameworks", nargs="+",
                        default=SRC_FRAMEWORKS,
                        help="Source frameworks (subset of: Pandas, Modin).")

    args = parser.parse_args()

    os.makedirs(args.output_root, exist_ok=True)
    signal.signal(signal.SIGALRM, timeout_handler)

    for src_fw in args.src_frameworks:
        if src_fw not in SRC_FRAMEWORKS:
            print(f"[WARN] Unknown or unsupported src framework '{src_fw}', skipping.")
            continue

        pair_label = f"{src_fw}"
        print("\n======================================")
        print(f"Cross-compiling: {src_fw}  →  {TAR_FRAMEWORK}")
        print("======================================")

        pair_output_dir = os.path.join(args.output_root, pair_label)
        os.makedirs(pair_output_dir, exist_ok=True)

        output_csv = os.path.join(pair_output_dir, "cross_latency.csv")

        for qid in sorted(args.queries, key=lambda x: int(x)):
            for scale in args.scales:
                run_one_query_cross(
                    src_fw=src_fw,
                    query_index=qid,
                    scale=scale,
                    bench_root=args.bench_root,
                    data_root=args.data_root,
                    iterations=args.iterations,
                    timeout=args.timeout,
                    output_csv=output_csv,
                )

if __name__ == "__main__":
    main()
