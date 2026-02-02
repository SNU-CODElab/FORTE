import os
import pathlib
import polars

def load_data(directory):
    run_data = polars.concat(
        polars.read_csv(f)
        for f in pathlib.Path(directory).glob('**/results.csv')
    )
    memory_log = polars.concat(
        polars.read_csv(f)
        for f in pathlib.Path(directory).glob('**/results-memory.csv')
    )    
    return run_data, memory_log

def extract_memory_logs(run_data, memory_log):
    memory_logs = {}

    data_management_methods = (
        run_data.select(polars.col('data_management')).to_series().to_list()
    )

    for data_management in data_management_methods:
        runs = run_data.filter(
            polars.col('data_management') == data_management,
        )

        run_memory_logs = []
        for i, run in enumerate(runs.iter_rows(named=True)):
            run_start = run['workflow_start_timestamp']
            run_end = run['workflow_end_timestamp']

            run_memory_log = memory_log.filter(
                run_start <= polars.col('unix_timestamp'),
            ).filter(polars.col('unix_timestamp') <= run_end)
            run_memory_log = (
                run_memory_log.select(
                    (polars.col('unix_timestamp') - run_start)
                    .round(2)
                    .alias('timestamp'),
                    (
                        (
                            polars.col('total_bytes')
                            - polars.col('available_bytes')
                        )
                        / int(1e9)
                    ).alias('used_gb'),
                )
                .group_by('timestamp', maintain_order=True)
                .mean()
                .sort('timestamp')
            )
            run_memory_log = run_memory_log.select(
                polars.col('timestamp'),
                polars.col('used_gb').alias(f'run-{i}-used_gb'),
            )
            run_memory_logs.append(run_memory_log)

        for i in range(1, len(run_memory_logs)):
            run_memory_logs[0] = (
                run_memory_logs[0]
                .join(
                    run_memory_logs[i],
                    on='timestamp',
                    how='outer_coalesce',
                )
                .sort('timestamp')
                .select(polars.all().forward_fill())
            )

        memory_logs[data_management] = run_memory_logs[0].select(
            polars.col('timestamp'),
            polars.concat_list(polars.col('^run-\d+-used_gb$'))
            .list.mean()
            .alias('mean_used_gb'),
            polars.concat_list(polars.col('^run-\d+-used_gb$'))
            .list.std()
            .alias('std_used_gb'),
        )
    return memory_logs

path = "/data/yoonhochoi/rw_data_analysis/polars/nb_cloned_repos/sc24-proxystore-analysis/data/alderaan/2-memory-management/"
if not os.path.isdir(path):
    print(f'The directory {path} does not exist.')
else:
    run_data, memory_log = load_data(path)
    memory_logs = extract_memory_logs(run_data, memory_log)

run_data, memory_log = load_data('/data/yoonhochoi/rw_data_analysis/polars/nb_cloned_repos/sc24-proxystore-analysis/data/polaris/2-memory-management/')
memory_logs = extract_memory_logs(run_data, memory_log)