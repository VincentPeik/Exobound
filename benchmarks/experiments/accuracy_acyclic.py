import json
import os
import timeit

import numpy as np
from duckdb import DuckDBPyConnection
from matplotlib import pyplot as plt
from tqdm import tqdm
import sys
import duckdb  # TODO remove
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


def estimation_experiment(config: LpBoundConfig, verbose: bool = False, workload_file=None):
    benchmark = config.benchmark_name

    dump_lp_program_path = f"{LpBoundPaths.OUTPUT_DIR}/lp_programs/{benchmark}/"
    estimation_result_path = f"{LpBoundPaths.RESULTS_DIR}/accuracy_acyclic/{benchmark}/"
    os.makedirs(dump_lp_program_path, exist_ok=True)
    os.makedirs(estimation_result_path, exist_ok=True)

    # workload file
    if workload_file is None:
        workload_file = f"{LpBoundPaths.WORKLOADS_DIR}/{benchmark}/{benchmark}Queries.sql"
    # read the query from the workload file
    with open(workload_file, "r") as f:
        queries = f.readlines()
    query_ids = range(1, len(queries) + 1)
    # query_ids = [50]  # FIXME: for debugging

    estimates: list[float] = []
    p_norms_per_p: dict[int | str, list[float]] = {p: [] for p in (
            list(range(1, 10 + 1)) + ["_inf"])}  # the dictionary goes p -> list of p-norms with that specific p
    p_norms_per_p_loose_bound: dict[int | str, list[float]] = {p: [] for p in (
            list(range(1, 10 + 1)) + ["_inf"])}  # same structure but for the looser estimates that don't run another LP
    this_query_ids: list[int] = []

    # estimating each p norm with an additional LP
    args_compute_p_norms = {"input_query_sql": 1,
                            "config": config,
                            "dump_lp_program_file": "",
                            "verbose": verbose,
                            "compute_p_norms": True,
                            "compute_p_norms_fast": False}

    # estimating lp norms with a looser bound without resolving LPs for each norm
    args_fast_compute = {"input_query_sql": 1,
                         "config": config,
                         "dump_lp_program_file": "",
                         "verbose": verbose,
                         "compute_p_norms": False,
                         "compute_p_norms_fast": True}


    #estimating only the l1 norm, (so base LpBound)
    args_og_lp_bound = {"input_query_sql": 1,
                         "config": config,
                         "dump_lp_program_file": "",
                         "verbose": verbose,
                         "compute_p_norms": False,
                         "compute_p_norms_fast": False}

    for arguments in [args_compute_p_norms, args_fast_compute, args_og_lp_bound]:
        t_before = timeit.default_timer()
        for i in tqdm(range(len(query_ids))):
            query_id = query_ids[i]

            this_query_ids.append(query_id)
            query_sql = queries[query_id - 1]

            arguments["input_query_sql"] = query_sql
            arguments["dump_lp_program_file"] = f"{dump_lp_program_path}/{benchmark}_full_estimations_{query_id}.lp"

            # estimation with one of the two methods
            this_estimate, p_norms = estimate(**arguments)

            this_estimate, p_norms_loose_bound = estimate(
                input_query_sql=query_sql,
                config=config,
                dump_lp_program_file=f"{dump_lp_program_path}/{benchmark}_full_estimations_{query_id}.lp",
                verbose=verbose,
                compute_p_norms=False,
                compute_p_norms_fast=True
            )

            estimates.append(this_estimate)
            for p, norm in p_norms.items():
                p_norms_per_p[p].append(norm)

            for p, p_norm_loose_bound in p_norms_loose_bound.items():
                p_norms_per_p_loose_bound[p].append(p_norm_loose_bound)

        t_after = timeit.default_timer()
        execution_time = t_after - t_before
        print(execution_time, "seconds")

"""    result_dictionary = {
        "QueryID": this_query_ids,
        "lpbound_Estimate": estimates,
    }
    for p, norms_list in p_norms_per_p.items():
        result_dictionary["l" + str(p)] = norms_list
    for p, norms_list in p_norms_per_p_loose_bound.items():
        result_dictionary["loose_est_l" + str(p)] = norms_list

    result = pd.DataFrame(result_dictionary)

    result.to_csv(f"{estimation_result_path}/lpbound_{benchmark}_full_estimations.csv", index=False)"""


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


def build_benchmarks(benchmark):
    # for benchmark in [  # "stats",
    #    "joblight"  # , "jobrange", "jobjoin",
    #    # "sqlstorm_job"
    # ]:
    lpbound_config = LpBoundConfig(
        benchmark_name=benchmark,
        num_mcvs=5000,
        num_buckets=128,
        p_max=10,
        enable_groupby=True,
    )
    build_lpbound_statistics(lpbound_config)


def estimation_benchmarks(benchmark, workload_file=None):
    # for benchmark in [  # "stats",
    #    "joblight"  # , "jobrange", "jobjoin",
    # "sqlstorm_job"
    # ]:
    config = LpBoundConfig(
        benchmark_name=benchmark,
        p_max=10,
        enable_groupby=True,
    )

    estimation_experiment(config, workload_file=workload_file)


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
        #  maybe can use the join_pool_map keys() Though also not that important issue...
        if benchmark == "joblight":
            join_column = "t.id"  # all joblight queries join on t.id
        elif benchmark == "tpcds":
            join_column = "d.d_date_sk"

        # setting an additional output column to reference when building the degree sequences
        benchmark_query = benchmark_query.replace("SELECT *",
                                                  "SELECT " + join_column + " as jc, *")  # TODO also get this to work with "select distinct"
        # TODO join_column should here be the group by column
        # TODO currently manually setting the group by vars name with " as jc"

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
            result.to_csv(result_path, index=False, mode="w", header=True)
            wrote_once = True
        else:
            result.to_csv(result_path, index=False, mode="a", header=False)


def compare_true_and_estimated_p_norms(benchmark="joblight"):
    # compares estimated lp norms with true lp norms

    filepath_true_norms = f"{LpBoundPaths.RESULTS_DIR}/accuracy_acyclic/{benchmark}/true_lp_norms.csv"
    filepath_estimated_norms = f"{LpBoundPaths.RESULTS_DIR}/accuracy_acyclic/{benchmark}/lpbound_{benchmark}_full_estimations.csv"
    true_norms_df = pd.read_csv(filepath_true_norms)
    estimated_norms_df = pd.read_csv(filepath_estimated_norms)

    true_norms_dict = true_norms_df.to_dict()
    estimated_norms_dict = estimated_norms_df.to_dict()

    p_values = list(range(1, 10 + 1)) + ["_inf"]

    overestimation_dict = {}
    overestimation_dict_looser_bounds = {}
    row_numbers = range(len(true_norms_dict["QueryID"]))
    for i in row_numbers:
        query_id = true_norms_dict["QueryID"][i]

        if not np.absolute(
                estimated_norms_dict["lpbound_Estimate"][i] - estimated_norms_dict["l1"][i]) < 0.001 or not np.absolute(
            estimated_norms_dict["lpbound_Estimate"][i] - estimated_norms_dict["loose_est_l1"][i]) < 0.001:
            print("on query " + str(i))
            print("lpbound_estimate", estimated_norms_dict["lpbound_Estimate"][i])
            print("l1", estimated_norms_dict["l1"][i])
            print("loose_est_l1", estimated_norms_dict["loose_est_l1"][i])
            print("------------")

        overestimation_dict[query_id] = {}
        overestimation_dict_looser_bounds[query_id] = {}
        for p in p_values:
            true_norm = true_norms_dict["l" + str(p)][i]
            estimated_norm = estimated_norms_dict["l" + str(p)][i]
            overestimation_quotient = estimated_norm / true_norm
            overestimation_dict[query_id][p] = overestimation_quotient

            estimated_norm_looser_bounds = estimated_norms_dict["loose_est_l" + str(p)][i]
            overestimation_quotient_looser_bounds = estimated_norm_looser_bounds / true_norm
            overestimation_dict_looser_bounds[query_id][p] = overestimation_quotient_looser_bounds

            diff = estimated_norm_looser_bounds - estimated_norm

            if overestimation_quotient_looser_bounds <= 1 or overestimation_quotient <= 1:
                print("overestimation for p=" + str(p) + ":   " + str(overestimation_quotient))
                print("true:  ", true_norm)
                print("estimated: ", estimated_norm)
                print("loose estimate ", estimated_norm_looser_bounds)
                print("difference: ", diff)
                print("")
                # assert False

    plt.figure()
    for query_id in overestimation_dict.keys():
        plt.scatter([str(p) for p in p_values], [overestimation_dict[query_id][p] for p in p_values], color="red", )
        # label="using multiple LPs")
        plt.scatter([str(p) for p in p_values], [overestimation_dict_looser_bounds[query_id][p] for p in p_values],
                    color="blue", )  # label="reusing og LP solution variables")
        # plt.scatter(p_values, [true_norms_dict["l" + str(p)][query_id - 1] for p in p_values], label=str(query_id) + "_true")
        # plt.scatter(p_values, [estimated_norms_dict["l" + str(p)][query_id - 1] for p in p_values],
        #           label=str(query_id) + "_estimated")

    # plt.legend()
    plt.ylabel("overestimation quotient")
    plt.show()

    plt.figure()
    width = 0.2
    positions_A = [i - width for i in range(1, 12)]
    positions_B = [i + width for i in range(1, 12)]

    plt.boxplot([[overestimation_dict[query_id][p] for query_id in overestimation_dict.keys()] for p in p_values],
                label="using multiple LPs", positions=positions_A, widths=0.25)
    plt.boxplot(
        [[overestimation_dict_looser_bounds[query_id][p] for query_id in overestimation_dict_looser_bounds.keys()] for p
         in p_values],
        label="reusing og LP solution variables", positions=positions_B, widths=0.25,
        boxprops=dict(color="red"))  # TODO fix, just wanting to set a color, but seems difficult...

    plt.xticks(np.arange(1, 12), [str(p) for p in range(1, 11)] + ["_inf"])
    plt.yscale('log')
    plt.ylabel("overestimation quotient (log-scale)")
    plt.legend()
    plt.show()
    # TODO l1 norms should be the same between fast and true??!!??


def create_tpcds_dataset():
    con = duckdb.connect()

    con.sql("CALL dsdgen(sf=1)")
    tables = con.sql("SELECT table_name FROM information_schema.tables WHERE table_schema='main'").fetchall()

    # Export each table
    for (t,) in tables:
        con.sql(f"COPY {t} TO '{t}.csv' (HEADER, DELIMITER ',');")
        print(t + ".csv")


if __name__ == "__main__":
    # TODO TPC benchmark doesn't use aliases unless the same table is used multiple times
    # Would need some added logic to get the benchmark "LPBound-ready"
    benchmarks_to_use = [
        "joblight"]  # "joblight", "stats", "jobrange", "jobjoin", "tpcds"] # my own stitched together version: job_gby
    for benchmark in benchmarks_to_use:
        if benchmark == "job_gby":
            # \\wsl$\Ubuntu\home\vincent\LpBound\benchmarks\workloads\joblight_gby\joblight_groupby_small.sql
            workload_file = "\\\\wsl$\\Ubuntu\\home\\vincent\\LpBound\\benchmarks\\workloads\\joblight_gby\\joblight_groupby_small.sql"
        else:
            workload_file = None

        build_benchmarks(benchmark)
        estimation_benchmarks(benchmark, workload_file)
        # TODO adjust these 2 functions to actually work with different benchmarks, too
        #if benchmark == "joblight":
        #    compute_outputs_true_lp_norms(benchmark)

        #compare_true_and_estimated_p_norms(benchmark)

    # TODO implement & compare against self join solution
    # TODO compare runtime with computing each norm individually (without warm-starting). Probably not that important.
    # TODO what would probably be doable and helpful(?) is computing the estimation time increase this causes.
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
