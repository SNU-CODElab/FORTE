import os
import time
import signal
import argparse
import csv
import gc

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_BENCH_ROOT  = os.path.join(BASE_DIR, "..", "benchmark", "PDS-H-bench")
DEFAULT_OUTPUT_ROOT = os.path.join(BASE_DIR, "reproduced", "PDS-H")
DEFAULT_DATA_ROOT   = os.path.join(BASE_DIR, "datasets")

class TimeoutError(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutError("Timeout")

def run_query_file(framework, code, injected_globals, timeout):
    if framework == "Modin":
        import ray
        ray.init(
            _temp_dir="/tmp/modin_ray_tmp",
            num_cpus=16,
            _system_config={"local_fs_capacity_threshold": 0.99},
        )

    if framework == "Polars":
        os.environ["POLARS_MAX_THREADS"] = "16"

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
        if framework == "Modin":
            try:
                ray.shutdown()
            except Exception:
                pass

def run_one_query(framework, query_index, scale, data_root,
                  iterations, timeout, output_csv, query_dir):
    fw_label = f"{framework}"

    injected = {
        "SCALE": scale,
        "DATA_ROOT": data_root,
    }

    query_file = os.path.join(query_dir, f"q{query_index}.py")
    with open(query_file, "r") as f:
        code = f.read()

    timings = []
    warmup_done = False

    for i in range(iterations):
        t = run_query_file(framework, code, injected, timeout)

        print(f"[{framework}] q{query_index} scale={scale} iter={i+1}/{iterations} : {t:.6f}")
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
                "framework", "query", "scale_factor",
                "base_latency", "overhead_latency"
            ])
        wr.writerow([
            fw_label,
            f"q{query_index}",
            scale,
            base_latency,
            overhead_latency
        ])
    print(f"[{framework}] q{query_index}, scale={scale}: avg={base_latency}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench-root", default=DEFAULT_BENCH_ROOT,
                        help="Directory containing per-framework q files.")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT,
                        help="Output root for CSV results.")
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--iterations", type=int, default=11)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--scales", nargs="+", default=["1", "4", "10", "20"])
    parser.add_argument("--queries", nargs="+",
                        default=[str(i) for i in range(1, 23)])
    args = parser.parse_args()

    frameworks = ["Pandas", "Modin", "Polars", "PandasOnSpark"]

    os.makedirs(args.output_root, exist_ok=True)

    signal.signal(signal.SIGALRM, timeout_handler)

    for fw in frameworks:
        print("\n======================================")
        print(f"Running framework: {fw}")
        print("======================================")

        fw_query_dir = os.path.join(args.bench_root, fw)
        fw_output_dir = os.path.join(args.output_root, fw)
        os.makedirs(fw_output_dir, exist_ok=True)

        output_csv = os.path.join(fw_output_dir, "latency.csv")

        for qid in args.queries:
            for scale in args.scales:
                if scale == "4" and fw != "Polars":
                    continue
                
                if scale in ("1", "10", "20") and fw not in ("Pandas", "Modin", "Polars", "PandasOnSpark"):
                    continue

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
