import polars

def load_data(filepath) -> polars.DataFrame:
    return polars.read_csv(filepath)

STAGES = {
    'processing_chrom_parts': 'Stage 1',
    'individuals': 'Stage 1',
    'processing_2': 'Stage 2',
    'merge': 'Stage 2',
    'sifting': 'Stage 3',
    'mutation_overlap': 'Stage 4',
    'frequency': 'Stage 5',
}

RUNS = {
    'gc-trial': 'Baseline',
    'proxy-bench-trial': 'ProxyFutures',
    'process-pool': 'Baseline (ProcessPool)',
    'process-pool-proxystore': 'ProxyFutures (ProcessPool)',
    'globus-compute': 'Baseline',
    'globus-compute-proxystore': 'ProxyFutures',
}

def merge_stages(data: polars.DataFrame) -> polars.DataFrame:
    out = []
    for run in RUNS:
        run_data = data.filter(polars.col('name') == run)
        if len(run_data) == 0:
            continue
        run_start = run_data['start'].min()
        for stage in STAGES:
            stage_data = run_data.filter(polars.col('task') == stage)
            if len(stage_data) == 0:
                continue
            for row in stage_data.iter_rows(named=True):
                start = row['start'] - run_start
                end = row['end'] - run_start
                out.append(
                    {
                        'run': RUNS[run],
                        'Start': start,
                        'Finish': end,
                        'Task': STAGES[stage],
                    },
                )
    return polars.DataFrame(out)

def make_gantt(data, layout=None):
    runs = set(data.select(polars.col('run')).to_series().to_list())
    max_x_range = 0
    colors = [0, 4, 1, 2, 3]
    for row, run in enumerate(runs):
        run_data = data.filter(polars.col('run') == run)
        max_x_range = max(max_x_range, run_data['Finish'].max())
        for stage in range(5):
            x = run_data.filter(polars.col('Task') == f'Stage {stage+1}')[
                'Start'
            ].min()

def get_deltas(data: polars.DataFrame) -> polars.DataFrame:
    processed = data.group_by('run', 'Task').agg(
        polars.col('Start').min(),
        polars.col('Finish').max(),
    )
    processed = processed.select(
        polars.col('run').alias('Run'),
        polars.col('Task').alias('Stage'),
        (polars.col('Finish') - polars.col('Start')).alias('Runtime'),
    )
    for run in set(data.select(polars.col('run')).to_series().to_list()):
        run_data = data.filter(polars.col('run') == run)
        runtime = run_data['Finish'].max() - run_data['Start'].min()
        print(f'{run} runtime: {runtime:.2f} s')
    processed = processed.pivot(
        index='Stage',
        columns='Run',
        values=None,
    ).sort(polars.col('Stage'))
    processed = processed.with_columns(
        (polars.col('Baseline') - polars.col('ProxyFutures')).alias(
            'Delta (s)',
        ),
        (
            100
            * (polars.col('Baseline') - polars.col('ProxyFutures'))
            / polars.col('Baseline')
        ).alias('Delta (%)'),
    )
    return processed

raw_data = load_data('/data/yoonhochoi/rw_data_analysis/polars/nb_cloned_repos/sc24-proxystore-analysis/data/chameleon/3-1000genomes-1percent.csv')
data = merge_stages(raw_data)
print(get_deltas(data))

layout = dict(width=500, height=200, margin=dict(l=5, r=5, t=5, b=5))

raw_data = load_data('/data/yoonhochoi/rw_data_analysis/polars/nb_cloned_repos/sc24-proxystore-analysis/data/chameleon/3-1000genomes-5percent.csv')
data = merge_stages(raw_data)
print(get_deltas(data))

layout = dict(width=500, height=200, margin=dict(l=5, r=5, t=5, b=5))
