import os
import time
import signal
import argparse
import csv
import gc
import ast
from typing import Optional

import nbformat

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

from forte.Py2DFLTranslator.py2dfl_translator import DFLTranslator
from forte.optimizer.online_optimizer import optimize


DEFAULT_REALWORLD_BENCH_ROOT = os.path.join(ROOT, "benchmark", "real-world-bench", "forte")
DEFAULT_DIAS_BENCH_ROOT      = os.path.join(ROOT, "benchmark", "dias-bench", "forte")

DEFAULT_OUTPUT_ROOT = os.path.join(ROOT, "evaluation", "reproduced", "real-world")
DEFAULT_DATA_ROOT   = os.path.join(ROOT, "evaluation", "datasets")

FRAMEWORK_CONFIG = {
    "Pandas": {
        "subdir": "pandas",
        "queries": [str(i) for i in range(1, 16)],
    },
    "Modin": {
        "subdir": "modin",
        "queries": [str(i) for i in range(1, 16)],
    },
    "PandasOnSpark": {
        "subdir": "pd_on_spark",
        "queries": ["3", "4", "5", "8", "11", "13", "14", "15"],
    },
    "Polars": {
        "subdir": "polars",
        "queries": [str(i) for i in range(1, 16)],
    },
}

class TimeoutError(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutError("Timeout")

FORTE_LIB_MAP = {
    "Pandas": "pandas",
    "Modin": "modin",
    "PandasOnSpark": "pd-on-spark",
    "Polars": "polars",
}

def _strip_ipython_magics(src: str) -> str:
    cleaned_lines = []
    for line in src.splitlines():
        stripped = line.lstrip()
        if not stripped:
            cleaned_lines.append(line)
            continue
        if stripped.startswith("%"):               
            continue
        if stripped.startswith("!"):               
            continue
        if stripped.startswith("get_ipython("):    
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)

def load_query_source(framework: str, bench_root: str, query_index: str) -> Optional[str]:
    cfg = FRAMEWORK_CONFIG[framework]
    fw_dir = os.path.join(bench_root, cfg["subdir"])
    base = f"q{query_index}"

    if framework == "Polars":
        py_path = os.path.join(fw_dir, base + ".py")
        if not os.path.exists(py_path):
            print(f"[{framework}] Missing {py_path}")
            return None
        with open(py_path, "r") as f:
            return f.read()

    ipynb_path = os.path.join(fw_dir, base + ".ipynb")
    py_path    = os.path.join(fw_dir, base + ".py")

    if os.path.exists(ipynb_path):
        nb = nbformat.read(ipynb_path, as_version=4)
        code_cells = [c["source"] for c in nb.cells if c.get("cell_type") == "code"]
        src = "\n\n".join(code_cells)
        return _strip_ipython_magics(src)

    if os.path.exists(py_path):
        with open(py_path, "r") as f:
            return f.read()

    print(f"[{framework}] Missing {ipynb_path} and {py_path}")
    return None

def run_forte_script(framework, code, injected_globals, timeout):
    if framework == "Modin":
        import ray
        ray.init(_temp_dir="/tmp/modin_ray_tmp", num_cpus=16,
                 _system_config={"local_fs_capacity_threshold": 0.99})

    try:
        injected_src = "\n".join(f"{k} = {repr(v)}" for k, v in injected_globals.items())
        injected_src += "\n"

        src = injected_src + code
        forte_lib = FORTE_LIB_MAP[framework]

        signal.alarm(timeout)

        start = time.perf_counter()

        tree = ast.parse(src)
        dfl = DFLTranslator(forte_lib).build(tree)
        opt_dfl = optimize(dfl, forte_lib)
        opt_dfl.execute()

        end = time.perf_counter()
        return end - start

    except TimeoutError:
        return -1
    finally:
        gc.collect()
        signal.alarm(0)

        if framework == "Modin":
            try:
                ray.shutdown()
            except Exception:
                pass

def write_row_non_polars(output_csv, framework_label, query_index, base_latency):
    file_exists = os.path.exists(output_csv)
    with open(output_csv, "a", newline="") as f:
        wr = csv.writer(f)
        if not file_exists:
            wr.writerow(["framework", "query", "base_latency", "overhead_latency"])
        wr.writerow([framework_label, f"q{query_index}", base_latency, 0.0])


def write_row_polars(output_csv, query_index, core, base_latency):
    framework_label = f"Polars({core}-core)"
    file_exists = os.path.exists(output_csv)
    with open(output_csv, "a", newline="") as f:
        wr = csv.writer(f)
        if not file_exists:
            wr.writerow(["framework", "query", "base_latency", "overhead_latency"])
        wr.writerow([framework_label, f"q{query_index}", base_latency, 0.0])

def run_one_query_non_polars(framework, qid, bench_root, data_root,
                             iterations, timeout, output_csv):

    code = load_query_source(framework, bench_root, qid)
    if code is None:
        return

    fw_label = f"{framework}"
    injected = {"DATA_ROOT": data_root}

    def do():
        return run_forte_script(framework, code, injected, timeout)

    timings = []
    warmup = True

    for i in range(iterations):
        t = do()
        print(f"[{fw_label}] q{qid} iter={i+1}/{iterations}: {t:.6f}")

        if warmup:
            warmup = False
            if t == -1:
                timings = [-1] * (iterations - 1)
                break
            continue

        timings.append(t)
        if t == -1:
            timings.extend([-1] * ((iterations - 1) - len(timings)))
            break

    valid = [x for x in timings if x != -1]
    base = sum(valid)/len(valid) if valid else -1.0

    write_row_non_polars(output_csv, fw_label, qid, base)
    print(f"[{fw_label}] q{qid}: avg={base}")

def run_one_query_polars(qid, bench_root, data_root,
                         iterations, timeout,
                         output_csv, polars_cores):

    code = load_query_source("Polars", bench_root, qid)
    if code is None:
        return

    for core in polars_cores:
        core = int(core)
        print(f"[F-Polars] q{qid}, cores={core}")

        os.environ["POLARS_MAX_THREADS"] = str(core)
        injected = {"DATA_ROOT": data_root, "N_CORES": core}

        def do():
            return run_forte_script("Polars", code, injected, timeout)

        timings = []
        warmup = True

        for i in range(iterations):
            t = do()
            print(f"[F-Polars] q{qid} cores={core} iter={i+1}/{iterations}: {t:.6f}")

            if warmup:
                warmup = False
                if t == -1:
                    timings = [-1] * (iterations - 1)
                    break
                continue

            timings.append(t)
            if t == -1:
                timings.extend([-1] * ((iterations - 1) - len(timings)))
                break

        valid = [x for x in timings if x != -1]
        base = sum(valid)/len(valid) if valid else -1.0

        write_row_polars(output_csv, qid, core, base)
        print(f"[F-Polars] q{qid}, cores={core}: avg={base}")

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--realworld-root", default=DEFAULT_REALWORLD_BENCH_ROOT)
    parser.add_argument("--dias-root",       default=DEFAULT_DIAS_BENCH_ROOT)
    parser.add_argument("--output-root",     default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--data-root",       default=DEFAULT_DATA_ROOT)

    parser.add_argument("--iterations", type=int, default=11)
    parser.add_argument("--timeout",    type=int, default=3600)

    parser.add_argument("--frameworks", nargs="+",
                        default=list(FRAMEWORK_CONFIG.keys()))

    parser.add_argument("--queries", nargs="+",
                        default=[str(i) for i in range(1,16)])

    parser.add_argument("--polars-cores", nargs="+",
                        default=["1","2","4","8","16"])

    parser.add_argument("--skip-realworld", action="store_true")
    parser.add_argument("--skip-dias-forte", action="store_true")

    args = parser.parse_args()

    os.makedirs(args.output_root, exist_ok=True)

    signal.signal(signal.SIGALRM, timeout_handler)

    polars_cores = [str(int(x)) for x in args.polars_cores]

    if not args.skip_realworld:
        print("\n==============================================")
        print("RUNNING REAL-WORLD + FORTE")
        print("==============================================")

        for fw in args.frameworks:
            if fw not in FRAMEWORK_CONFIG:
                print(f"[WARN] Unknown framework: {fw}")
                continue

            cfg = FRAMEWORK_CONFIG[fw]
            selected = [q for q in args.queries if q in cfg["queries"]]

            if not selected:
                print(f"[{fw}] No queries available")
                continue

            out_dir = os.path.join(args.output_root, fw)
            os.makedirs(out_dir, exist_ok=True)
            csv_path = os.path.join(out_dir, "forte_latency.csv")

            if fw == "Polars":
                for qid in selected:
                    run_one_query_polars(qid, args.realworld_root, args.data_root,
                                         args.iterations, args.timeout,
                                         csv_path, polars_cores)
            else:
                for qid in selected:
                    run_one_query_non_polars(fw, qid, args.realworld_root, args.data_root,
                                             args.iterations, args.timeout,
                                             csv_path)

    if not args.skip_dias_forte:
        print("\n==============================================")
        print("RUNNING DIAS + FORTE")
        print("==============================================")

        csv_path = os.path.join(args.output_root, "dias_forte_latency.csv")

        for fw in args.frameworks:
            if fw not in FRAMEWORK_CONFIG:
                print(f"[WARN] Unknown framework: {fw}")
                continue

            cfg = FRAMEWORK_CONFIG[fw]
            selected = [q for q in args.queries if q in cfg["queries"]]

            if not selected:
                print(f"[{fw}] No queries available")
                continue

            if fw == "Polars":
                for qid in selected:
                    run_one_query_polars(qid, args.dias_root, args.data_root,
                                         args.iterations, args.timeout,
                                         csv_path, polars_cores)
            else:
                for qid in selected:
                    run_one_query_non_polars(fw, qid, args.dias_root, args.data_root,
                                             args.iterations, args.timeout,
                                             csv_path)
                    
if __name__ == "__main__":
    main()
