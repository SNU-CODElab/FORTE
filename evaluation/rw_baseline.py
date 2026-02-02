import os
import time
import signal
import argparse
import csv
import gc
import subprocess

import nbformat

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_BENCH_ROOT  = os.path.join(BASE_DIR, "..", "benchmark", "real-world-bench", "baseline")
DEFAULT_OUTPUT_ROOT = os.path.join(BASE_DIR, "reproduced", "real-world")
DEFAULT_DATA_ROOT   = os.path.join(BASE_DIR, "datasets")

FRAMEWORK_CONFIG = {
    "Pandas": {
        "subdir": "pandas",
        "kind": "notebook",
        "queries": [str(i) for i in range(1, 16)],  # q1.ipynb ~ q15.ipynb
    },
    "Modin": {
        "subdir": "modin",
        "kind": "notebook",
        "queries": [str(i) for i in range(1, 16)],  # q1.ipynb ~ q15.ipynb
    },
    "PandasOnSpark": {
        "subdir": "pd_on_spark",
        "kind": "notebook",
        # q3, q4, q5, q8, q11, q13, q14, q15 only
        "queries": ["3", "4", "5", "8", "11", "13", "14", "15"],
    },
    "Polars": {
        "subdir": "polars",
        "kind": "script",
        "queries": [str(i) for i in range(1, 16)],  # q1.py ~ q15.py
    },
}


class TimeoutError(Exception):
    pass


def timeout_handler(signum, frame):
    raise TimeoutError("Timeout")


def run_py_file(code, injected_globals, timeout):
    ns = {}
    ns.update(injected_globals)
    signal.alarm(timeout)

    try:
        start = time.perf_counter()
        exec(code, ns)
        end = time.perf_counter()
        return end - start
    except TimeoutError:
        return -1
    finally:
        gc.collect()
        signal.alarm(0)


def extract_ray_init_time(notebook_path):
    try:
        nb = nbformat.read(notebook_path, as_version=4)
    except Exception as e:
        print(f"[Modin] WARNING: failed to read notebook for ray.init time: {notebook_path} ({e})")
        return None

    for cell in nb.cells:
        if cell.get("cell_type") != "code":
            continue
        outputs = cell.get("outputs", [])
        for out in outputs:
            if out.get("output_type") != "stream":
                continue
            text = out.get("text", "")
            if isinstance(text, list):
                text = "".join(text)
            if "__RAY_INIT_TIME__:" in text:
                try:
                    after = text.split("__RAY_INIT_TIME__:", 1)[1]
                    val_str = after.strip().split()[0]
                    return float(val_str)
                except Exception as e:
                    print(f"[Modin] WARNING: failed to parse ray.init time from text '{text}': {e}")
                    return None
    return None


def run_notebook(framework, notebook_path, data_root, timeout):
    if not os.path.exists(notebook_path):
        print(f"[{framework}] Notebook not found: {notebook_path}")
        return -1

    env = os.environ.copy()
    env["DATA_ROOT"] = data_root

    cmd = [
        "jupyter",
        "nbconvert",
        "--to", "notebook",
        "--execute",
        "--inplace",
        notebook_path,
    ]

    start = time.perf_counter()
    try:
        subprocess.run(cmd, env=env, check=True, timeout=timeout)
        end = time.perf_counter()
        total_time = end - start
    except subprocess.TimeoutExpired:
        print(f"[{framework}] Timeout while executing notebook: {notebook_path}")
        return -1
    except subprocess.CalledProcessError as e:
        print(f"[{framework}] Notebook execution failed (return code {e.returncode}): {notebook_path}")
        return -1

    if framework == "Modin":
        ray_init_time = extract_ray_init_time(notebook_path)
        if ray_init_time is None:
            print(f"[{framework}] WARNING: ray.init time not found in notebook outputs. "
                  f"Using total_time={total_time:.6f}s as-is.")
            effective_time = total_time
        else:
            effective_time = max(0.0, total_time - ray_init_time)
            print(
                f"[{framework}] total={total_time:.6f}s, "
                f"ray_init={ray_init_time:.6f}s, effective={effective_time:.6f}s"
            )
        return effective_time
    return total_time


def write_row_non_polars(output_csv, framework, query_index, base_latency):
    overhead_latency = 0.0
    file_exists = os.path.exists(output_csv)
    with open(output_csv, "a", newline="") as f:
        wr = csv.writer(f)
        if not file_exists:
            wr.writerow([
                "framework",
                "query",
                "base_latency",
                "overhead_latency",
            ])
        wr.writerow([
            framework,
            f"q{query_index}",
            base_latency,
            overhead_latency,
        ])


def write_row_polars(output_csv, query_index, core, base_latency):
    overhead_latency = 0.0
    framework_label = f"Polars({core}-core)"

    file_exists = os.path.exists(output_csv)
    with open(output_csv, "a", newline="") as f:
        wr = csv.writer(f)
        if not file_exists:
            wr.writerow([
                "framework",
                "query",
                "base_latency",
                "overhead_latency",
            ])
        wr.writerow([
            framework_label,
            f"q{query_index}",
            base_latency,
            overhead_latency,
        ])


def run_one_query_non_polars(framework, query_index, bench_root,
                             data_root, iterations, timeout, output_csv):
    cfg = FRAMEWORK_CONFIG[framework]
    assert cfg["kind"] == "notebook", "Non-Polars should be notebook-based."

    fw_dir = os.path.join(bench_root, cfg["subdir"])
    query_file = os.path.join(fw_dir, f"q{query_index}.ipynb")

    if not os.path.exists(query_file):
        print(f"[{framework}] q{query_index}: file not found at {query_file}, skipping.")
        return

    def run_once():
        return run_notebook(
            framework=framework,
            notebook_path=query_file,
            data_root=data_root,
            timeout=timeout,
        )

    timings = []
    warmup_done = False

    for i in range(iterations):
        t = run_once()
        print(f"[{framework}] q{query_index} iter={i + 1}/{iterations} : {t:.6f}")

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

    write_row_non_polars(output_csv, framework, query_index, base_latency)
    print(f"[{framework}] q{query_index}: avg={base_latency}")


def run_one_query_polars(query_index, bench_root,
                         data_root, iterations, timeout,
                         output_csv, polars_cores):
    cfg = FRAMEWORK_CONFIG["Polars"]
    fw_dir = os.path.join(bench_root, cfg["subdir"])
    query_file = os.path.join(fw_dir, f"q{query_index}.py")

    if not os.path.exists(query_file):
        print(f"[Polars] q{query_index}: file not found at {query_file}, skipping.")
        return

    with open(query_file, "r") as f:
        code = f.read()

    for core in polars_cores:
        core_int = int(core)
        print(f"\n[Polars] q{query_index}, cores={core_int}")

        os.environ["POLARS_MAX_THREADS"] = str(core_int)
        injected = {
            "DATA_ROOT": data_root,
            "N_CORES": core_int,
        }

        def run_once():
            return run_py_file(code, injected, timeout)

        timings = []
        warmup_done = False

        for i in range(iterations):
            t = run_once()
            print(f"[Polars] q{query_index} cores={core_int} iter={i + 1}/{iterations} : {t:.6f}")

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

        write_row_polars(output_csv, query_index, core_int, base_latency)
        print(f"[Polars] q{query_index}, cores={core_int}: avg={base_latency}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench-root", default=DEFAULT_BENCH_ROOT,
                        help="Directory containing per-framework real-world q files.")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT,
                        help="Output root for CSV results.")
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT,
                        help="Root directory of real-world datasets.")
    parser.add_argument("--iterations", type=int, default=11,
                        help="Total iterations including 1 warmup.")
    parser.add_argument("--timeout", type=int, default=3600,
                        help="Timeout per iteration (seconds).")
    parser.add_argument("--frameworks", nargs="+",
                        default=list(FRAMEWORK_CONFIG.keys()),
                        help="Frameworks to run "
                             "(subset of: Pandas, Modin, Polars, PandasOnSpark).")
    parser.add_argument("--queries", nargs="+",
                        default=[str(i) for i in range(1, 16)],
                        help="Query indices to run (e.g., 1 2 3 ... 15). "
                             "Will be intersected with the framework's supported queries.")
    parser.add_argument("--polars-cores", nargs="+",
                        default=["1", "2", "4", "8", "16"],
                        help="Core counts to use for Polars "
                             "(used as 'scale_factor' in Polars CSV).")

    args = parser.parse_args()

    os.makedirs(args.output_root, exist_ok=True)

    signal.signal(signal.SIGALRM, timeout_handler)

    polars_cores = [str(int(c)) for c in args.polars_cores]

    for fw in args.frameworks:
        if fw not in FRAMEWORK_CONFIG:
            print(f"[WARN] Unknown framework '{fw}', skipping.")
            continue

        cfg = FRAMEWORK_CONFIG[fw]
        q_set = set(cfg["queries"])
        selected_q = [q for q in args.queries if q in q_set]

        if not selected_q:
            print(f"[{fw}] No queries to run after intersection with supported queries, skipping.")
            continue

        print("\n======================================")
        print(f"Running framework: {fw}")
        print("======================================")

        fw_output_dir = os.path.join(args.output_root, fw)
        os.makedirs(fw_output_dir, exist_ok=True)

        output_csv = os.path.join(fw_output_dir, "latency.csv")

        if fw == "Polars":
            for qid in sorted(selected_q, key=lambda x: int(x)):
                run_one_query_polars(
                    query_index=qid,
                    bench_root=args.bench_root,
                    data_root=args.data_root,
                    iterations=args.iterations,
                    timeout=args.timeout,
                    output_csv=output_csv,
                    polars_cores=polars_cores,
                )
        else:
            for qid in sorted(selected_q, key=lambda x: int(x)):
                run_one_query_non_polars(
                    framework=fw,
                    query_index=qid,
                    bench_root=args.bench_root,
                    data_root=args.data_root,
                    iterations=args.iterations,
                    timeout=args.timeout,
                    output_csv=output_csv,
                )


if __name__ == "__main__":
    main()
