import os
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

PDSH_BASELINE_CSV = os.path.join(ROOT, "evaluation", "reproduced", "PDS-H", "latency.csv")
PDSH_FORTE_CSV    = os.path.join(ROOT, "evaluation", "reproduced", "PDS-H", "forte_latency.csv")

RW_BASELINE_CSV   = os.path.join(ROOT, "evaluation", "reproduced", "real-world", "latency.csv")
RW_DIAS_CSV       = os.path.join(ROOT, "evaluation", "reproduced", "real-world", "dias_latency.csv")
RW_FORTE_CSV      = os.path.join(ROOT, "evaluation", "reproduced", "real-world", "forte_latency.csv")
RW_DIAS_FORTE_CSV = os.path.join(ROOT, "evaluation", "reproduced", "real-world", "dias_forte_latency.csv")

PDSH_CROSS_CSV    = os.path.join(ROOT, "evaluation", "reproduced", "PDS-H-cross", "cross_latency.csv")

def load_csv(path: str):
    if not os.path.exists(path):
        print(f"[WARNING] File not found: {path}")
        return None
    print(f"[INFO] Loading: {path}")
    return pd.read_csv(path)

pds_h_baseline   = load_csv(PDSH_BASELINE_CSV)
pds_h_forte      = load_csv(PDSH_FORTE_CSV)

rw_baseline      = load_csv(RW_BASELINE_CSV)
rw_dias          = load_csv(RW_DIAS_CSV)
rw_forte         = load_csv(RW_FORTE_CSV)
rw_dias_forte    = load_csv(RW_DIAS_FORTE_CSV)

pds_h_cross      = load_csv(PDSH_CROSS_CSV)

print("\n[INFO] Step 1 completed: all CSVs loaded.\n")

def _add_baseline_total(df):
    df = df.copy()
    df["baseline_total_latency"] = df["base_latency"] + df["overhead_latency"]
    return df

def normalize_pds_h_forte(pds_h_forte: pd.DataFrame,
                          pds_h_baseline: pd.DataFrame) -> pd.DataFrame:
    base = _add_baseline_total(pds_h_baseline)

    join_keys = ["framework", "query", "scale_factor"]
    base_small = base[join_keys + ["baseline_total_latency"]]

    merged = pds_h_forte.merge(
        base_small,
        on=join_keys,
        how="left",
        validate="many_to_one",
    )

    merged["norm_base_latency"] = (
        merged["base_latency"] / merged["baseline_total_latency"]
    )
    merged["norm_overhead_latency"] = (
        merged["overhead_latency"] / merged["baseline_total_latency"]
    )
    return merged


def normalize_rw_forte(rw_forte: pd.DataFrame,
                       rw_baseline: pd.DataFrame) -> pd.DataFrame:
    base = _add_baseline_total(rw_baseline)

    join_keys = ["framework", "query"]
    base_small = base[join_keys + ["baseline_total_latency"]]

    merged = rw_forte.merge(
        base_small,
        on=join_keys,
        how="left",
        validate="many_to_one",
    )

    merged["norm_base_latency"] = (
        merged["base_latency"] / merged["baseline_total_latency"]
    )
    merged["norm_overhead_latency"] = (
        merged["overhead_latency"] / merged["baseline_total_latency"]
    )
    return merged


def normalize_rw_dias(rw_dias: pd.DataFrame,
                      rw_baseline: pd.DataFrame) -> pd.DataFrame:
    base = _add_baseline_total(rw_baseline)

    join_keys = ["framework", "query"]
    base_small = base[join_keys + ["baseline_total_latency"]]

    merged = rw_dias.merge(
        base_small,
        on=join_keys,
        how="left",
        validate="many_to_one",
    )

    merged["norm_base_latency"] = (
        merged["base_latency"] / merged["baseline_total_latency"]
    )
    merged["norm_overhead_latency"] = (
        merged["overhead_latency"] / merged["baseline_total_latency"]
    )
    return merged


def normalize_pds_h_cross(pds_h_cross: pd.DataFrame,
                          pds_h_baseline: pd.DataFrame) -> pd.DataFrame:
    df = pds_h_cross.copy()
    df["src_framework"] = df["framework"].str.extract(r"X-([^-]+)-to-")[0]

    base = _add_baseline_total(pds_h_baseline).copy()
    base = base.rename(columns={"framework": "src_framework"})

    join_keys = ["src_framework", "query", "scale_factor"]
    base_small = base[join_keys + ["baseline_total_latency"]]

    merged = df.merge(
        base_small,
        on=join_keys,
        how="left",
        validate="many_to_one",
    )

    merged["norm_base_latency"] = (
        merged["base_latency"] / merged["baseline_total_latency"]
    )
    merged["norm_overhead_latency"] = (
        merged["overhead_latency"] / merged["baseline_total_latency"]
    )
    return merged

pds_h_forte_norm   = normalize_pds_h_forte(pds_h_forte, pds_h_baseline)
rw_forte_norm      = normalize_rw_forte(rw_forte, rw_baseline)
rw_dias_norm       = normalize_rw_dias(rw_dias, rw_baseline)
rw_dias_forte_norm = normalize_rw_dias(rw_dias_forte, rw_baseline)
pds_h_cross_norm   = normalize_pds_h_cross(pds_h_cross, pds_h_baseline)

print("[INFO] Step 2 completed: normalized latencies computed.")

import matplotlib.pyplot as plt
import numpy as np
import os

FIG_ROOT = os.path.join(ROOT, "evaluation", "reproduced", "figures")
os.makedirs(FIG_ROOT, exist_ok=True)


def plot_pds_h_benchmark(pds_h_forte_norm: pd.DataFrame, out_path: str) -> None:
    df = pds_h_forte_norm.copy()

    queries = sorted(df["query"].unique(), key=lambda x: int(str(x).lstrip("q")))
    x = np.arange(len(queries))

    scale_factors = sorted(df["scale_factor"].unique())

    fw_order = []
    for cand in ["F-Pandas", "F-Modin", "F-Polars", "F-PD-on-Spark"]:
        if cand in df["framework"].unique():
            fw_order.append(cand)

    if not fw_order:
        fw_order = list(df["framework"].unique())

    sf_colors = {
        scale_factors[0]: "#d0e1ff",
        scale_factors[1]: "#80b1d3",
        scale_factors[2]: "#4f6980",
    }
    overhead_color = "#e07b39"

    plt.rcParams["axes.linewidth"] = 0.8
    plt.rcParams["xtick.major.width"] = 0.8
    plt.rcParams["ytick.major.width"] = 0.8
    plt.rcParams["font.size"] = 9

    n_fw = len(fw_order)
    fig, axes = plt.subplots(
        nrows=n_fw,
        ncols=1,
        figsize=(12, 6),
        sharex=True,
        sharey=True,
    )

    if n_fw == 1:
        axes = [axes]

    bar_width = 0.25

    for ax, fw in zip(axes, fw_order):
        sub = (
            df[df["framework"] == fw]
            .set_index("query")
            .reindex(queries)
        )

        for i, sf in enumerate(scale_factors):
            sub_sf = sub[sub["scale_factor"] == sf]

            sub_sf = sub_sf.reindex(queries)

            base = sub_sf["norm_base_latency"].values
            overhead = sub_sf["norm_overhead_latency"].values

            offset = (i - (len(scale_factors) - 1) / 2) * bar_width
            xpos = x + offset

            ax.bar(
                xpos,
                base,
                bar_width,
                color=sf_colors.get(sf, None),
                edgecolor="black",
                linewidth=0.5,
                label=f"Scale factor: {sf}" if fw == fw_order[0] else None,
            )

            ax.bar(
                xpos,
                overhead,
                bar_width,
                bottom=base,
                color=overhead_color,
                edgecolor="black",
                linewidth=0.5,
                label="Rewriting overhead"
                if (fw == fw_order[0] and sf == scale_factors[-1])
                else None,
            )

        ax.set_ylabel(fw, rotation=0, labelpad=35, ha="right", va="center")
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.set_ylim(0, 1.0)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(queries)
    axes[-1].set_xlabel("Query")

    fig.text(
        0.02,
        0.5,
        "Latency normalized to baseline",
        va="center",
        rotation="vertical",
    )

    axes[0].legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.25),
        ncol=4,
        frameon=False,
    )

    fig.tight_layout(rect=[0.05, 0.0, 1.0, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

pds_h_fig_path = os.path.join(FIG_ROOT, "pds_h_benchmark.pdf")
plot_pds_h_benchmark(pds_h_forte_norm, pds_h_fig_path)
print(f"[INFO] Saved PDS-H figure to: {pds_h_fig_path}")

def plot_rw_nonpolars_one(
    base_name: str,
    rw_forte_norm: pd.DataFrame,
    rw_dias_norm: pd.DataFrame,
    rw_dias_forte_norm: pd.DataFrame,
    out_path: str,
) -> None:
    forte_fw = f"F-{base_name}"
    dias_fw  = f"D-{base_name}"
    combo_fw = f"F-D-{base_name}"

    df_forte = rw_forte_norm[rw_forte_norm["framework"] == forte_fw].copy()
    df_dias  = rw_dias_norm[rw_dias_norm["framework"] == dias_fw].copy()
    df_combo = rw_dias_forte_norm[rw_dias_forte_norm["framework"] == combo_fw].copy()

    queries = sorted(
        set(df_forte["query"].unique())
        .union(df_dias["query"].unique())
        .union(df_combo["query"].unique()),
        key=lambda x: int(str(x).lstrip("q")),
    )
    x = np.arange(len(queries))

    df_forte = df_forte.set_index("query").reindex(queries)
    df_dias  = df_dias.set_index("query").reindex(queries)
    df_combo = df_combo.set_index("query").reindex(queries)

    forte_vals = (
        df_forte["norm_base_latency"].fillna(0)
        + df_forte["norm_overhead_latency"].fillna(0)
    )
    dias_vals = (
        df_dias["norm_base_latency"].fillna(0)
        + df_dias["norm_overhead_latency"].fillna(0)
    )
    combo_vals = (
        df_combo["norm_base_latency"].fillna(0)
        + df_combo["norm_overhead_latency"].fillna(0)
    )

    forte_failed = df_forte["base_latency"] < 0
    dias_failed  = df_dias["base_latency"] < 0
    combo_failed = df_combo["base_latency"] < 0

    fig, ax = plt.subplots(figsize=(8, 2.5))

    bar_width = 0.22

    color_forte = "#8dd3c7"
    color_dias  = "#80b1d3"
    color_combo = "#4f6980"

    xpos_f = x - bar_width
    ok_f = (~forte_failed) & forte_vals.notna()
    ax.bar(
        xpos_f[ok_f],
        forte_vals[ok_f].values,
        bar_width,
        color=color_forte,
        edgecolor="black",
        linewidth=0.6,
        label=forte_fw,
    )
    fail_f = forte_failed.fillna(False)
    if fail_f.any():
        ax.bar(
            xpos_f[fail_f],
            np.ones(fail_f.sum()),
            bar_width,
            color="white",
            edgecolor="black",
            linewidth=0.6,
        )
        for xx in xpos_f[fail_f]:
            ax.text(
                xx,
                0.5,
                "Failed",
                rotation=90,
                ha="center",
                va="center",
                fontsize=8,
            )

    xpos_d = x
    ok_d = (~dias_failed) & dias_vals.notna()
    ax.bar(
        xpos_d[ok_d],
        dias_vals[ok_d].values,
        bar_width,
        color=color_dias,
        edgecolor="black",
        linewidth=0.6,
        label=dias_fw,
    )
    fail_d = dias_failed.fillna(False)
    if fail_d.any():
        ax.bar(
            xpos_d[fail_d],
            np.ones(fail_d.sum()),
            bar_width,
            color="white",
            edgecolor="black",
            linewidth=0.6,
        )
        for xx in xpos_d[fail_d]:
            ax.text(
                xx,
                0.5,
                "Failed",
                rotation=90,
                ha="center",
                va="center",
                fontsize=8,
            )

    xpos_c = x + bar_width
    ok_c = (~combo_failed) & combo_vals.notna()
    ax.bar(
        xpos_c[ok_c],
        combo_vals[ok_c].values,
        bar_width,
        color=color_combo,
        edgecolor="black",
        linewidth=0.6,
        label=combo_fw,
    )
    fail_c = combo_failed.fillna(False)
    if fail_c.any():
        ax.bar(
            xpos_c[fail_c],
            np.ones(fail_c.sum()),
            bar_width,
            color="white",
            edgecolor="black",
            linewidth=0.6,
        )
        for xx in xpos_c[fail_c]:
            ax.text(
                xx,
                0.5,
                "Failed",
                rotation=90,
                ha="center",
                va="center",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(queries)
    ax.set_xlabel("Query")
    ax.set_ylabel("Normalized latency")
    ax.set_ylim(0, 1.2)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.25),
        ncol=3,
        frameon=False,
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved RW non-polars figure for {base_name} to: {out_path}")


rw_pandas_fig = os.path.join(FIG_ROOT, "rw_pandas.pdf")
rw_modin_fig  = os.path.join(FIG_ROOT, "rw_modin.pdf")
rw_pos_fig    = os.path.join(FIG_ROOT, "rw_pd_on_spark.pdf")

plot_rw_nonpolars_one("Pandas",      rw_forte_norm, rw_dias_norm, rw_pandas_fig)
plot_rw_nonpolars_one("Modin",       rw_forte_norm, rw_dias_norm, rw_modin_fig)
plot_rw_nonpolars_one("PD-on-Spark", rw_forte_norm, rw_dias_norm, rw_pos_fig)


def plot_rw_polars(rw_forte_norm: pd.DataFrame, out_path: str) -> None:
    df = rw_forte_norm.copy()
    polars_df = df[df["framework"].str.contains("Polars", na=False)].copy()
    if polars_df.empty:
        print("[WARN] No Polars rows found in rw_forte_norm.")
        return

    fw_unique = sorted(polars_df["framework"].unique())
    fw_2 = next((fw for fw in fw_unique if "2-core" in fw), None)
    fw_16 = next((fw for fw in fw_unique if "16-core" in fw), None)

    if fw_2 is None or fw_16 is None:
        print(f"[WARN] Could not find 2-core/16-core Polars frameworks in {fw_unique}")
        return

    df_2 = polars_df[polars_df["framework"] == fw_2].copy()
    df_16 = polars_df[polars_df["framework"] == fw_16].copy()

    queries = sorted(
        set(df_2["query"].unique()).union(df_16["query"].unique()),
        key=lambda x: int(str(x).lstrip("q")),
    )
    x = np.arange(len(queries))

    df_2 = df_2.set_index("query").reindex(queries)
    df_16 = df_16.set_index("query").reindex(queries)

    vals_2 = (
        df_2["norm_base_latency"].fillna(0)
        + df_2["norm_overhead_latency"].fillna(0)
    )
    vals_16 = (
        df_16["norm_base_latency"].fillna(0)
        + df_16["norm_overhead_latency"].fillna(0)
    )

    fig, ax = plt.subplots(figsize=(8, 2.5))

    bar_width = 0.25
    color_2 = "#8dd3c7"  
    color_16 = "#80b1d3" 

    xpos_2 = x - bar_width / 2
    xpos_16 = x + bar_width / 2

    ax.bar(
        xpos_2,
        vals_2.values,
        bar_width,
        color=color_2,
        edgecolor="black",
        linewidth=0.6,
        label=fw_2,
    )
    ax.bar(
        xpos_16,
        vals_16.values,
        bar_width,
        color=color_16,
        edgecolor="black",
        linewidth=0.6,
        label=fw_16,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(queries)
    ax.set_xlabel("Query")
    ax.set_ylabel("Normalized latency")
    ax.set_ylim(0, 1.2)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.25),
        ncol=2,
        frameon=False,
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved RW Polars figure to: {out_path}")

rw_polars_fig = os.path.join(FIG_ROOT, "rw_polars.pdf")
plot_rw_polars(rw_forte_norm, rw_polars_fig)

def _compute_speedup_for_src(
    src_fw: str,
    pds_h_baseline: pd.DataFrame,
    pds_h_forte: pd.DataFrame,
    pds_h_cross: pd.DataFrame,
) -> pd.DataFrame:
    max_sf = int(4)

    base = pds_h_baseline[
        (pds_h_baseline["framework"] == src_fw)
        & (pds_h_baseline["scale_factor"] == max_sf)
    ].copy()
    base["baseline_total"] = base["base_latency"] + base["overhead_latency"]
    base = base[["query", "scale_factor", "baseline_total"]]

    forte_fw = f"F-{src_fw}"
    forte = pds_h_forte[
        (pds_h_forte["framework"] == forte_fw)
        & (pds_h_forte["scale_factor"] == max_sf)
    ].copy()
    forte["forte_total"] = forte["base_latency"] + forte["overhead_latency"]
    forte = forte[["query", "scale_factor", "forte_total"]]

    cross = pds_h_cross.copy()
    cross["src_framework"] = cross["framework"].str.extract(r"X-([^-]+)-to-")[0]
    cross = cross[
        (cross["src_framework"] == src_fw)
        & (cross["scale_factor"] == max_sf)
    ].copy()
    cross["cross_total"] = cross["base_latency"] + cross["overhead_latency"]
    cross = cross[["query", "scale_factor", "cross_total"]]

    merged = base.merge(forte, on=["query", "scale_factor"], how="inner")
    merged = merged.merge(cross, on=["query", "scale_factor"], how="inner")

    merged["speedup_forte"] = merged["baseline_total"] / merged["forte_total"]
    merged["speedup_cross"] = merged["baseline_total"] / merged["cross_total"]

    return merged[["query", "speedup_forte", "speedup_cross"]]


def plot_cross_compile_speedup(
    pds_h_baseline: pd.DataFrame,
    pds_h_forte: pd.DataFrame,
    pds_h_cross: pd.DataFrame,
    out_path: str,
) -> None:
    df_pandas = _compute_speedup_for_src("Pandas", pds_h_baseline, pds_h_forte, pds_h_cross)
    df_modin  = _compute_speedup_for_src("Modin",  pds_h_baseline, pds_h_forte, pds_h_cross)

    queries = sorted(
        set(df_pandas["query"]).union(df_modin["query"]),
        key=lambda x: int(str(x).lstrip("q")),
    )

    df_pandas = df_pandas.set_index("query").reindex(queries)
    df_modin  = df_modin.set_index("query").reindex(queries)

    x = np.arange(len(queries))
    bar_width = 0.2

    color_pandas_forte = "#1b9e77"
    color_pandas_cross = "#a6dba0"
    color_modin_forte  = "#377eb8"
    color_modin_cross  = "#9ecae1"

    fig, axes = plt.subplots(2, 1, figsize=(10, 4), sharex=True, sharey=True)

    ax = axes[0]

    vals_pf = df_pandas["speedup_forte"].values
    vals_pc = df_pandas["speedup_cross"].values

    xpos_pf = x - bar_width / 2
    xpos_pc = x + bar_width / 2

    ax.bar(
        xpos_pf,
        vals_pf,
        bar_width,
        color=color_pandas_forte,
        edgecolor="black",
        linewidth=0.6,
        label="F-Pandas",
    )
    ax.bar(
        xpos_pc,
        vals_pc,
        bar_width,
        color=color_pandas_cross,
        edgecolor="black",
        linewidth=0.6,
        label="F-(Pandas→Polars)",
    )

    ax.set_yscale("log", base=10)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.set_ylabel("Speedup")

    ax = axes[1]

    vals_mf = df_modin["speedup_forte"].values
    vals_mc = df_modin["speedup_cross"].values

    xpos_mf = x - bar_width / 2
    xpos_mc = x + bar_width / 2

    ax.bar(
        xpos_mf,
        vals_mf,
        bar_width,
        color=color_modin_forte,
        edgecolor="black",
        linewidth=0.6,
        label="F-Modin",
    )
    ax.bar(
        xpos_mc,
        vals_mc,
        bar_width,
        color=color_modin_cross,
        edgecolor="black",
        linewidth=0.6,
        label="F-(Modin→Polars)",
    )

    ax.set_yscale("log", base=10)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.set_ylabel("Speedup")
    ax.set_xlabel("Query")

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(queries)

    fig.text(
        0.02,
        0.5,
        "Speedup over baseline (log-scale)",
        va="center",
        rotation="vertical",
    )

    handles, labels = [], []
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        handles.extend(h)
        labels.extend(l)

    uniq = []
    seen = set()
    for h, l in zip(handles, labels):
        if l not in seen:
            uniq.append((h, l))
            seen.add(l)

    fig.legend(
        [h for h, _ in uniq],
        [l for _, l in uniq],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.05),
        ncol=4,
        frameon=False,
    )

    fig.tight_layout(rect=[0.05, 0.0, 1.0, 0.98])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved cross-compile speedup figure to: {out_path}")
