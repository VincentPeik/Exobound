import json
import os
from duckdb import DuckDBPyConnection
from matplotlib import pyplot as plt
from tqdm import tqdm
import sys

import pandas as pd

from lpbound.duckdb_adapter.duckdb_manager import DatabaseManager

# add parent directory to the sys path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lpbound.config.benchmark_schema import load_benchmark_schema, BenchmarkSchema
from lpbound.config.lpbound_config import LpBoundConfig
from lpbound.config.paths import LpBoundPaths
from lpbound.acyclic.lpbound import build_lpbound_statistics, estimate

from benchmarks.approaches.postgres.postgres import DatabaseConnection, get_dbConn
from benchmarks.approaches.duckdb_helper.duckdb_helper import (
    get_connection,
    get_duckdb_estimate,
    get_duckdb_estimate_with_time,
)


def estimation_experiment(config: LpBoundConfig, verbose: bool = False):
    benchmark = config.benchmark_name

    dump_lp_program_path = f"{LpBoundPaths.OUTPUT_DIR}/lp_programs/{benchmark}/"
    estimation_result_path = f"{LpBoundPaths.RESULTS_DIR}/accuracy_acyclic/{benchmark}/"
    os.makedirs(dump_lp_program_path, exist_ok=True)
    os.makedirs(estimation_result_path, exist_ok=True)

    # workload file
    workload_file = f"{LpBoundPaths.WORKLOADS_DIR}/{benchmark}/{benchmark}Queries.sql"
    # read the query from the workload file
    with open(workload_file, "r") as f:
        queries = f.readlines()
    query_ids = range(1, len(queries) + 1)
    # query_ids = [50]  # FIXME: for debugging

    estimates: list[float] = []
    p_norms_per_p: dict[int | str, list[float]] = {p: [] for p in (
                list(range(1, 10 + 1)) + ["_inf"])}  # the dictionary goes p -> list of p-norms with that specific p
    this_query_ids: list[int] = []

    for i in tqdm(range(len(query_ids))):
        query_id = query_ids[i]

        this_query_ids.append(query_id)
        query_sql = queries[query_id - 1]

        # estimation
        this_estimate, p_norms = estimate(
            input_query_sql=query_sql,
            config=config,
            dump_lp_program_file=f"{dump_lp_program_path}/{benchmark}_full_estimations_{query_id}.lp",
            verbose=verbose,
            compute_p_norms=True
        )

        estimates.append(this_estimate)
        for p, norm in p_norms.items():
            p_norms_per_p[p].append(norm)

    result_dictionary = {
        "QueryID": this_query_ids,
        "lpbound_Estimate": estimates,
    }
    for p, norms_list in p_norms_per_p.items():
        result_dictionary["l" + str(p)] = norms_list

    result = pd.DataFrame(result_dictionary)

    result.to_csv(f"{estimation_result_path}/lpbound_{benchmark}_full_estimations.csv", index=False)


def estimation_experiment_other_approaches(benchmark: str, approach: str):
    estimation_result_path = f"{LpBoundPaths.RESULTS_DIR}/accuracy_acyclic/{benchmark}/"
    os.makedirs(estimation_result_path, exist_ok=True)

    if approach not in {"postgres", "duckdb"}:
        raise ValueError(f"Approach {approach} not supported in the public repo")

    # initialize the approach-specific connection
    postgres_conn: DatabaseConnection | None = None
    duckdb_conn: DuckDBPyConnection | None = None
    if approach == "postgres":
        postgres_conn = get_dbConn(benchmark, groupby=False)
    elif approach == "duckdb":
        duckdb_conn = get_connection(benchmark)
    # END: initialize the approach-specific connection

    # workload file
    workload_file = f"{LpBoundPaths.WORKLOADS_DIR}/{benchmark}/{benchmark}Queries.sql"
    # read the query from the workload file
    with open(workload_file, "r") as f:
        queries = f.readlines()
    query_ids = range(1, len(queries) + 1)

    estimates: list[float] = []
    this_query_ids: list[int] = []
    inference_times: list[float] = []

    for i in tqdm(range(len(query_ids))):
        query_id = query_ids[i]

        this_query_ids.append(query_id)
        query_sql = queries[query_id - 1]
        this_inference_time = 0.0

        # estimation
        if approach == "postgres":
            assert postgres_conn is not None
            this_estimate, this_inference_time = postgres_conn.getSizeEstimateSQLWithTime(query_sql)
        elif approach == "duckdb":
            assert duckdb_conn is not None
            this_estimate, this_inference_time = get_duckdb_estimate_with_time(duckdb_conn, query_sql)
        else:
            raise ValueError(f"Approach {approach} not supported")

        estimates.append(this_estimate)
        inference_times.append(this_inference_time)

    result = pd.DataFrame(
        {
            "QueryID": this_query_ids,
            f"{approach}_Estimate": estimates,
            f"{approach}_InferenceTime": inference_times,
        }
    )
    result.to_csv(f"{estimation_result_path}/{approach}_{benchmark}_full_estimations.csv", index=False)


def build_benchmarks():
    for benchmark in [  # "stats",
        "joblight"  # , "jobrange", "jobjoin",
        # "sqlstorm_job"
    ]:
        lpbound_config = LpBoundConfig(
            benchmark_name=benchmark,
            num_mcvs=5000,
            num_buckets=128,
            p_max=10,
        )
        build_lpbound_statistics(lpbound_config)


def estimation_benchmarks():
    for benchmark in [  # "stats",
        "joblight"  # , "jobrange", "jobjoin",
        # "sqlstorm_job"
    ]:
        config = LpBoundConfig(
            benchmark_name=benchmark,
            p_max=10,
        )

        estimation_experiment(config)


def compute_outputs_true_lp_norms(benchmark: str = "joblight"):
    with open(f"{LpBoundPaths.SCHEMAS_DIR}/{benchmark}_schema.json", "r") as f:
        schema_data: BenchmarkSchema = json.load(f)
    db_manager = DatabaseManager(benchmark_schema=schema_data)
    con = db_manager.create_or_load_db(read_only=False)

    wrote_once = False

    workload_file = f"{LpBoundPaths.WORKLOADS_DIR}/{benchmark}/{benchmark}Queries.sql"
    # read the query from the workload file
    with open(workload_file, "r") as f:
        queries = f.readlines()

    query_ids = range(1, len(queries) + 1)
    for i in tqdm(range(len(query_ids))):
        query_id = query_ids[i]
        benchmark_query = queries[query_id - 1]

        # TODO find shared join-pool variable(s) in a more structured/general matter...
        join_column = "t.id"  # all joblight queries join on that

        # setting an additional output column to reference when building the degree sequences
        benchmark_query = benchmark_query.replace("SELECT *", "SELECT " + join_column + " as jc, *")
        benchmark_query = benchmark_query.replace(";", "")

        full_sql = f"""WITH OUTPUT_TABLE as ({benchmark_query}), 
                    DEGREE_SEQUENCE AS (SELECT jc, COUNT(*) AS deg 
                    FROM OUTPUT_TABLE
                    WHERE jc IS NOT NULL
                    GROUP BY jc
                    HAVING COUNT(*) > 0
                    ORDER BY deg DESC
                    ),
                    
                    SUMMED_POWERS as (SELECT COUNT(*) AS l0, 
                    SUM(POWER(deg, 1)) AS l1,
                    SUM(POWER(deg, 2)) AS l2, 
                    SUM(POWER(deg, 3)) AS l3, 
                    SUM(POWER(deg, 4)) AS l4, 
                    SUM(POWER(deg, 5)) AS l5,
                    SUM(POWER(deg, 6)) AS l6, 
                    SUM(POWER(deg, 7)) AS l7,
                    SUM(POWER(deg, 8)) AS l8,
                    SUM(POWER(deg, 9)) AS l9,
                    SUM(POWER(deg, 10)) AS l10,
                    MAX(deg) AS l_inf
                    FROM DEGREE_SEQUENCE)

                    SELECT {query_id} AS QueryID,
                    l0 AS l0,
                    POWER(l1, 1.0/1) AS l1,
                    POWER(l2, 1.0/2) AS l2,
                    POWER(l3, 1.0/3) AS l3,
                    POWER(l4, 1.0/4) AS l4,
                    POWER(l5, 1.0/5) AS l5,
                    POWER(l6, 1.0/6) AS l6,
                    POWER(l7, 1.0/7) AS l7,
                    POWER(l8, 1.0/8) AS l8,
                    POWER(l9, 1.0/9) AS l9,
                    POWER(l10, 1.0/10) AS l10,
                    l_inf AS l_inf
                    FROM SUMMED_POWERS"""

        result = con.execute(full_sql).df()

        result_path = f"{LpBoundPaths.RESULTS_DIR}/accuracy_acyclic/{benchmark}/true_lp_norms.csv"
        if not wrote_once:
            result.to_csv(result_path, index=False, mode="w",
                          header=True)
            wrote_once = True
        else:
            result.to_csv(result_path, index=False, mode="a",
                          header=False)


def compare_true_and_estimated_p_norms():
    # compares estimated lp norms with true lp norms
    benchmark = "joblight"
    filepath_true_norms = f"{LpBoundPaths.RESULTS_DIR}/accuracy_acyclic/{benchmark}/true_lp_norms.csv"
    filepath_estimated_norms = f"{LpBoundPaths.RESULTS_DIR}/accuracy_acyclic/{benchmark}/lpbound_{benchmark}_full_estimations.csv"
    true_norms_df = pd.read_csv(filepath_true_norms)
    estimated_norms_df = pd.read_csv(filepath_estimated_norms)

    true_norms_dict = true_norms_df.to_dict()
    estimated_norms_dict = estimated_norms_df.to_dict()
    print(true_norms_dict)
    print(estimated_norms_dict)

    p_values = list(range(1, 10 + 1)) + ["_inf"]

    overestimation_dict = {}
    row_numbers = range(len(true_norms_dict["QueryID"]))
    for i in row_numbers:
        query_id = true_norms_dict["QueryID"][i]
        overestimation_dict[query_id] = {}
        for p in p_values:
            true_norm = true_norms_dict["l" + str(p)][i]
            estimated_norm = estimated_norms_dict["l" + str(p)][i]
            overestimation_quotient = estimated_norm / true_norm
            overestimation_dict[query_id][p] = overestimation_quotient
            print("overestimation for p=" + str(p) + ":   " + str(overestimation_quotient))
            print("true:  ", true_norm)
            print("estimated: ", estimated_norm)

    plt.figure()
    for query_id in overestimation_dict.keys():
        plt.scatter([str(p) for p in p_values], [overestimation_dict[query_id][p] for p in p_values], label=query_id)
        # plt.scatter(p_values, [true_norms_dict["l" + str(p)][query_id - 1] for p in p_values], label=str(query_id) + "_true")
        # plt.scatter(p_values, [estimated_norms_dict["l" + str(p)][query_id - 1] for p in p_values],
        #           label=str(query_id) + "_estimated")

    # plt.legend()
    plt.show()


if __name__ == "__main__":
    build_benchmarks()
    estimation_benchmarks()

    compute_outputs_true_lp_norms()

    compare_true_and_estimated_p_norms()
    exit()

    # get the approach name from the command line
    approach = sys.argv[1] if len(sys.argv) > 1 else "lpbound"
    assert approach in ["lpbound", "postgres", "duckdb"]

    if approach == "lpbound":
        # for lpbound
        build_benchmarks()
        estimation_benchmarks()
    else:
        # for other approaches
        for benchmark in ["joblight", "stats", "jobrange", "jobjoin"]:
            estimation_experiment_other_approaches(benchmark, approach)
