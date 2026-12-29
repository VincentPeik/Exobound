import copy
import json
import os
import pprint
import shutil

import numpy as np
from duckdb import DuckDBPyConnection

from lpbound.acyclic.join_graph.sql_parser import parse_sql_query_to_join_graph
from lpbound.utils.types import AliasColPair
from matplotlib import pyplot as plt
from tqdm import tqdm
import sys
import duckdb
import pandas as pd

from pathlib import Path
import matplotlib

from lpbound.duckdb_adapter.duckdb_manager import DatabaseManager

# add parent directory to the sys path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lpbound.config.benchmark_schema import load_benchmark_schema, BenchmarkSchema
from lpbound.config.lpbound_config import LpBoundConfig
from lpbound.config.paths import LpBoundPaths
from lpbound.acyclic.lpbound import build_lpbound_statistics, estimate_p_norms, estimate

from benchmarks.approaches.postgres.postgres import DatabaseConnection, get_dbConn
from benchmarks.approaches.duckdb_helper.duckdb_helper import (
    get_connection,
    get_duckdb_estimate,
    get_duckdb_estimate_with_time,
)

from sqlglot import parse_one, exp
from sqlglot.optimizer.qualify import qualify


class Timer:
    total_time = 0

    def add_time(self, time):
        self.total_time += time


def extract_groupby_vars_from_sql(sql: str, schema_data: BenchmarkSchema) -> list[AliasColPair]:
    jg = parse_sql_query_to_join_graph(sql, schema_data)
    groupby_vars: list[AliasColPair] = []
    for alias, vertex in jg.vertices.items():
        for groupby_var in vertex.groupby_vars:
            groupby_vars.append((alias, groupby_var))
    return groupby_vars


def estimation_experiment(config: LpBoundConfig, verbose: bool = False, workload_file=None,
                          overwrite_columns_to_compute_norms_for=None, include_fast_compute=False,
                          second_workload_file: str | None = None):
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

    if second_workload_file:
        with open(second_workload_file, "r") as f:
            second_query_set = f.readlines()
    else:
        second_query_set = None
    query_ids = range(1, len(queries) + 1)
    # query_ids = [50]  # FIXME: for debugging

    estimates: list[float] = []
    method_to_p_norms_per_p = {}

    # the dictionary goes p -> list of p-norms with that specific p
    p_norms_per_p: dict[int, list[float]] = {p: [] for p in (list(range(0, 11 + 1)))}

    this_query_ids: list[str] = []

    timer_p_norms = Timer()
    timer_p_norms_fast = Timer()
    timer_lpbound = Timer()
    timer_p_norms_single_gby_cond = Timer()

    # estimating only the l1 norm, (so base LpBound)
    args_og_lp_bound = {"input_query_sql": " ",  # default, will be overwritten
                        "config": config,
                        "dump_lp_program_file": None,  # default, will be overwritten
                        "verbose": verbose,
                        "compute_p_norms": False,
                        "compute_p_norms_fast": False,
                        "timer": timer_lpbound}

    # estimating each p norm with an additional LP
    args_compute_p_norms = args_og_lp_bound.copy()
    args_compute_p_norms["compute_p_norms"] = True
    args_compute_p_norms["compute_p_norms_fast"] = False
    args_compute_p_norms["timer"] = timer_p_norms
    args_compute_p_norms["include_stats_conditioned_on_gby"] = True
    args_compute_p_norms["condition_on_single_gby_columns"] = False

    # estimating lp norms with a looser bound without resolving LPs for each norm
    args_fast_compute = args_og_lp_bound.copy()
    args_fast_compute["compute_p_norms"] = False
    args_fast_compute["compute_p_norms_fast"] = True
    args_fast_compute["timer"] = timer_p_norms_fast
    if second_workload_file:
        # instead use these args for the second workload to compare
        args_fast_compute["compute_p_norms"] = True
        args_fast_compute["compute_p_norms_fast"] = False

    # TODO argument for single_groupby and sets of group_by_vars. TODO also something like combined?

    args_single_gby_cond = args_compute_p_norms.copy()
    args_single_gby_cond["timer"] = timer_p_norms_single_gby_cond
    args_single_gby_cond["include_stats_conditioned_on_gby"] = False  # TODO remove/revert
    args_single_gby_cond["condition_on_single_gby_columns"] = False
    # TODO integrate somehow...

    method_to_arguments = {  # TODO update with parameter so everything isn't executed 4x times each time?
        "og_lp_bound": args_og_lp_bound,
        "compute_p_norms": args_compute_p_norms,
        "single_gby_cond": args_single_gby_cond
    }
    if include_fast_compute:
        method_to_arguments["fast_compute"] = args_fast_compute

    for method, arguments in method_to_arguments.items():
        method_to_p_norms_per_p[method] = copy.deepcopy(p_norms_per_p)
        for i in tqdm(range(len(query_ids))):
            query_id = query_ids[i]
            query_sql = queries[query_id - 1]

            if method == "fast_compute" and second_query_set:
                query_sql = second_query_set[query_id - 1]

            if overwrite_columns_to_compute_norms_for is None and config.enable_groupby:
                columns_to_compute_norms_for = extract_groupby_vars_from_sql(query_sql, load_benchmark_schema(config))
                columns_to_compute_norms_for = [(alias, column.lower()) for (alias, column) in
                                                sorted(columns_to_compute_norms_for)]
            else:
                columns_to_compute_norms_for = overwrite_columns_to_compute_norms_for
            use_multiple_columns_at_once = True  # TODO more like a temporary switcher. revert to just using all columns (or whatever is best) TODO probably just keep this
            if use_multiple_columns_at_once:
                column_sets = [columns_to_compute_norms_for]
            else:
                column_sets = [[individual_column] for individual_column in columns_to_compute_norms_for]

            for column_set in column_sets:
                skip_alias = True  # TODO kind of temporary switch. for the CTE versions of joblight T.id is not available in the main query.

                if method == "fast_compute" and second_query_set and skip_alias and overwrite_columns_to_compute_norms_for and \
                        overwrite_columns_to_compute_norms_for[0][0].lower() == "t":
                    # quick fix
                    if "cte4" in query_sql:
                        alias_to_use = "cte4"
                    elif "cte3" in query_sql:
                        alias_to_use = "cte3"
                    elif "cte2" in query_sql:
                        alias_to_use = "cte2"
                    elif "cte1" in query_sql:
                        alias_to_use = "cte1"
                    elif "cte0" in query_sql:
                        alias_to_use = "cte0"
                    else:
                        alias_to_use = "t"
                    column_set = [(alias_to_use.upper(), "id")]

                arguments["columns_to_compute_norms_for"] = column_set
                arguments["input_query_sql"] = query_sql
                arguments["dump_lp_program_file"] = f"{dump_lp_program_path}/{benchmark}_full_estimations_{query_id}.lp"

                # estimation with one of the methods
                this_estimate, p_norms = estimate_p_norms(**arguments)
                if method == "fast_compute":
                    print(this_estimate, p_norms)
                if method == "compute_p_norms":
                    for alias_column_pair in sorted(p_norms.keys()):
                        # new query identifier combining id and for which var the norms are computed,
                        # as there are now multiple sets of p norms being saved per query
                        query_identifier = f"{query_id}__{alias_column_pair[0]}__{alias_column_pair[1]}"
                        this_query_ids.append(query_identifier)
                        estimates.append(this_estimate)
                        assert this_estimate

                if not method == "og_lp_bound":
                    for alias_column_pair in sorted(p_norms.keys()):
                        norms = p_norms[alias_column_pair]
                        for p, norm in norms.items():
                            assert norm
                            method_to_p_norms_per_p[method][p].append(norm)

    print("time spend solving p-norm LPs", timer_p_norms.total_time)
    print("time spend computing norms fast (incl. solving reg LP)", timer_p_norms_fast.total_time)
    print("time spend solving reg LpBound LP only", timer_lpbound.total_time)

    result_dictionary = {
        "QueryID": this_query_ids,
        "lpbound_Estimate": estimates,
    }
    for p, norms_list in method_to_p_norms_per_p["compute_p_norms"].items():
        result_dictionary["l" + str(p)] = norms_list

    if "fast_compute" in method_to_p_norms_per_p:
        for p, norms_list in method_to_p_norms_per_p["fast_compute"].items():
            result_dictionary["loose_est_l" + str(p)] = norms_list
        # TODO some check that the looser bound isn't lower that og (with some eps error tolerance)

    if "single_gby_cond" in method_to_p_norms_per_p:
        for p, norms_list in method_to_p_norms_per_p["single_gby_cond"].items():
            result_dictionary["single_gbys_l" + str(p)] = norms_list

    result = pd.DataFrame(result_dictionary)
    result.sort_values("QueryID", inplace=True)

    result.to_csv(f"{estimation_result_path}/lpbound_{benchmark}_full_estimations.csv", index=False)

    # TODO write times to some file for plotting...
    path_times_log = f"{estimation_result_path}/times.csv"
    with open(path_times_log, "a") as fd:
        fd.write(benchmark + ", " + str(timer_p_norms.total_time) + ", " + str(timer_lpbound.total_time) + "\n")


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


def build_benchmarks(benchmark, groupby: bool | None = None):
    # for benchmark in  benchmarks: # [  # "stats","joblight"  # , "jobrange", "jobjoin","sqlstorm_job" ]:
    if groupby is not None:
        enable_groupby = groupby
    else:
        enable_groupby = True if benchmark in ["tpcds", "job_gby"] else False

    lpbound_config = LpBoundConfig(
        benchmark_name=benchmark,
        num_mcvs=5000,
        num_buckets=128,
        p_max=10,
        enable_groupby=enable_groupby,
    )
    build_lpbound_statistics(lpbound_config)


def estimation_benchmarks(benchmark, verbose=False, workload_file=None, overwrite_columns_to_compute_norms_for=None,
                          groupby: bool | None = None, second_workload_file: str | None = None):
    # for benchmark in [  # "stats",
    #    "joblight"  # , "jobrange", "jobjoin",
    # "sqlstorm_job"
    # ]:
    if groupby is not None:
        enable_groupby = groupby
    else:
        enable_groupby = True if benchmark in ["tpcds", "job_gby"] else False
    config = LpBoundConfig(
        benchmark_name=benchmark,
        p_max=10,
        enable_groupby=enable_groupby,
    )

    estimation_experiment(config, verbose=verbose, workload_file=workload_file,
                          overwrite_columns_to_compute_norms_for=overwrite_columns_to_compute_norms_for,
                          include_fast_compute=(second_workload_file is not None),
                          second_workload_file=second_workload_file)


def compute_true_norms_as_df(con, benchmark_query, query_id: int | str = 1) -> pd.DataFrame:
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
                MAX(deg) AS l11
                FROM DEGREE_SEQUENCE)

                SELECT '{query_id}' AS QueryID,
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
                l11 AS l11 
                FROM SUMMED_POWERS"""

    return con.execute(full_sql).df()


def compute_outputs_true_lp_norms(benchmark: str = "joblight",
                                  overwrite_columns_to_compute_norms_for: list[AliasColPair] | None = None,
                                  workload_file=None, schema_data: BenchmarkSchema | None = None,
                                  test_type="accuracy_acyclic"):
    with open(f"{LpBoundPaths.SCHEMAS_DIR}/{benchmark}_schema.json", "r") as f:
        schema_data: BenchmarkSchema = json.load(f)
    db_manager = DatabaseManager(benchmark_schema=schema_data)
    con = db_manager.create_or_load_db(read_only=False)

    result_path = f"{LpBoundPaths.RESULTS_DIR}/{test_type}/{benchmark}/true_lp_norms.csv"

    wrote_once = False
    if workload_file is None:
        workload_file = f"{LpBoundPaths.WORKLOADS_DIR}/{benchmark}/{benchmark}Queries.sql"
    # read the query from the workload file
    with open(workload_file, "r") as f:
        queries = f.readlines()

    query_ids = range(1, len(queries) + 1)
    for i in tqdm(range(len(query_ids))):
        query_id = query_ids[i]
        benchmark_query = queries[query_id - 1]

        if overwrite_columns_to_compute_norms_for is None:
            cur_columns = extract_groupby_vars_from_sql(benchmark_query, schema_data)
            cur_columns = [(alias, column.lower()) for (alias, column) in cur_columns]
        else:
            cur_columns = overwrite_columns_to_compute_norms_for

        for (alias, column) in cur_columns:
            # resetting query_sql # TODO can probably solve this more easily/elegantly
            column_to_compute_norms_for = column
            # setting an additional output column to reference when building the degree sequences

            skip_alias = True
            if skip_alias and overwrite_columns_to_compute_norms_for and overwrite_columns_to_compute_norms_for[0][
                0].lower() == "t":
                # quick fix
                if "cte4" in benchmark_query:
                    alias_to_use = "cte4"
                elif "cte3" in benchmark_query:
                    alias_to_use = "cte3"
                elif "cte2" in benchmark_query:
                    alias_to_use = "cte2"
                elif "cte1" in benchmark_query:
                    alias_to_use = "cte1"
                elif "cte0" in benchmark_query:
                    alias_to_use = "cte0"
                else:
                    alias_to_use = "t"
                alias = alias_to_use

            modified_benchmark_query = benchmark_query.replace("SELECT *",
                                                               "SELECT " + alias + "." + column_to_compute_norms_for + " as jc, *")
            if "DISTINCT" in modified_benchmark_query or "distinct" in modified_benchmark_query:
                select_clause, remaining_sql = modified_benchmark_query.split("FROM")[0], \
                    modified_benchmark_query.split("FROM")[1]
                # removing tuple parentheses from  "select distinct (...)"
                select_clause = select_clause.replace("(", " ")
                select_clause = select_clause.replace(")", " ")
                if "." in column_to_compute_norms_for:
                    column_to_compute_norms_for = column_to_compute_norms_for.split(".")[1]
                select_clause = select_clause.replace(column_to_compute_norms_for,
                                                      column_to_compute_norms_for + " as jc")
                if column_to_compute_norms_for not in select_clause:
                    print(f"""{column_to_compute_norms_for} not in query {query_id}: {select_clause}""")
                    print("")
                    print(query_id)
                    print(column_to_compute_norms_for)
                    # select_clause += f" , {column_to_compute_norms_for} as jc "
                    assert False

                modified_benchmark_query = select_clause + "FROM" + remaining_sql

            modified_benchmark_query = modified_benchmark_query.replace(";", "")

            query_identifier = f"{query_id}__{alias}__{column}"
            result = compute_true_norms_as_df(con, modified_benchmark_query, query_identifier)
            if not wrote_once:
                result.to_csv(result_path, index=False, mode="w", header=True)
                wrote_once = True
            else:
                result.to_csv(result_path, index=False, mode="a", header=False)

    # sorting by QueryID to have consistent ordering with the estimations .csv
    df = pd.read_csv(result_path)
    df.sort_values("QueryID", inplace=True)
    df.to_csv(result_path, index=False)


def compare_true_and_estimated_p_norms(benchmark="joblight", plot_loose_bounds=False, test_type="accuracy_acyclic",
                                       stop_plotting_early=True, stop_plotting_after=10, plot_title: str | None = None,
                                       paper_version=False, compare_CTEs=False):
    """loads the estimated and true norms and plots the overestimation_quotient = estimated_norm / true_norm"""

    filepath_true_norms = f"{LpBoundPaths.RESULTS_DIR}/{test_type}/{benchmark}/true_lp_norms.csv"
    filepath_estimated_norms = f"{LpBoundPaths.RESULTS_DIR}/{test_type}/{benchmark}/lpbound_{benchmark}_full_estimations.csv"

    if plot_title:
        plot_title = plot_title.replace(" ", "_")

    if plot_title and "+" in plot_title:
        folder = f"{LpBoundPaths.RESULTS_DIR}/{test_type}/{benchmark}/combinations/{plot_title}"
        os.makedirs(folder, exist_ok=True)
        filepath_q_errors = folder + f"/lpbound_{benchmark}_q_errors.csv"
    else:
        filepath_q_errors = f"{LpBoundPaths.RESULTS_DIR}/{test_type}/{benchmark}/lpbound_{benchmark}_q_errors.csv"

    true_norms_df = pd.read_csv(filepath_true_norms)
    estimated_norms_df = pd.read_csv(filepath_estimated_norms)

    true_norms_dict = true_norms_df.to_dict()
    estimated_norms_dict = estimated_norms_df.to_dict()

    p_values = list(range(0, 11 + 1))

    # TODO integrate better
    if test_type == "accuracy_acyclic" and plot_loose_bounds:
        prefix_to_use = "loose_est"  # "loose_est" for the fast_compute of p_norms and "single_gbys" for the version with single gby condition
    else:
        prefix_to_use = ""
    overestimation_dict = {}
    overestimation_dict_looser_bounds = {}
    row_numbers = list(range(len(true_norms_dict["QueryID"])))
    count_skipped_rows = 0
    query_ids_equal_true_est = set()
    for i in row_numbers:
        query_id = true_norms_dict["QueryID"][i]

        true_l0 = true_norms_dict["l0"][i]
        if true_l0 == 0:
            print("true cardinality is 0 for ", query_id, "skipping this query")
            count_skipped_rows += 1
            continue

        if (not np.absolute(
                estimated_norms_dict["lpbound_Estimate"][i] - estimated_norms_dict["l1"][i]) < 0.001
                # or not np.absolute(
                # estimated_norms_dict["lpbound_Estimate"][i] - estimated_norms_dict["loose_est_l1"][i]) < 0.001
        ):
            print("on query " + str(i))
            print("lpbound_estimate", estimated_norms_dict["lpbound_Estimate"][i])
            print("l1", estimated_norms_dict["l1"][i])
            if plot_loose_bounds:
                print("loose_est_l1", estimated_norms_dict["loose_est_l1"][i])
            print("------------")

        overestimation_dict[query_id] = {}
        overestimation_dict_looser_bounds[query_id] = {}
        for p in p_values:
            true_norm = true_norms_dict["l" + str(p)][i]
            estimated_norm = estimated_norms_dict["l" + str(p)][i]

            overestimation_quotient = estimated_norm / true_norm
            overestimation_dict[query_id][p] = overestimation_quotient

            if prefix_to_use != "":
                key = prefix_to_use + "_l" + str(p)
            else:
                key = "l" + str(p)
            estimated_norm_looser_bounds = estimated_norms_dict[key][i]
            overestimation_quotient_looser_bounds = estimated_norm_looser_bounds / true_norm
            overestimation_dict_looser_bounds[query_id][p] = overestimation_quotient_looser_bounds

            diff = estimated_norm_looser_bounds - estimated_norm

            check_for_underestimation = True  # TODO some temporary thing as well
            if 1 - 0.0001 <= overestimation_quotient <= 1 + 0.0001 and query_id not in query_ids_equal_true_est and p == 1:
                # if the l0 or l1 norm is equal, probably all other norms will also be equal TODO: l0 could match but other could differ?
                print("true and estimated norms match for query", query_id)
                query_ids_equal_true_est.add(query_id)
            elif overestimation_quotient < 1 - 0.001 and check_for_underestimation:

                print(f"Underestimation on {query_id} for p={str(p)}: {str(overestimation_quotient)}")
                print("true:      ", true_norm)
                print("estimated: ", estimated_norm)
                print("loose estimate ", estimated_norm_looser_bounds)
                print("difference est to loose est: ", diff)
                print("")
                if p == 1:
                    print(query_id, "<-------")
                    # assert False

    print(f"Skipped {count_skipped_rows} queries, because their true cardinality was 0")
    print(f"{len(query_ids_equal_true_est)} queries with true=estimated cardinality: {query_ids_equal_true_est}")

    count_plotted_queries = len(true_norms_dict["QueryID"]) - count_skipped_rows
    if count_plotted_queries == 0:
        print("No queries to plot")
        return

    # TODO make the stuff after here a new plotting function reading that file?
    # bringing it back into one query_id per row form
    # overestimation_dict_to_save = copy.deepcopy(overestimation_dict)
    overestimation_dict_to_save = {
        "QueryID": [],
    }
    for p in p_values:
        overestimation_dict_to_save[str(p)] = []

    for i in row_numbers:
        cur_id = true_norms_dict["QueryID"][i]
        if cur_id not in overestimation_dict:
            continue  # query got skipped (bc of true card == 0)

        overestimation_dict_to_save["QueryID"].append(cur_id)
        for p in p_values:
            overestimation_dict_to_save[str(p)].append(overestimation_dict[cur_id][p])
    df = pd.DataFrame(overestimation_dict_to_save)
    df.sort_values("QueryID", inplace=True)
    df.to_csv(filepath_q_errors, index=False)

    p_labels = [str(p) for p in p_values if p != 11]
    # p_labels.remove("11")
    p_labels.append(r"$\infty$")

    fig = plt.figure()
    for query_id in overestimation_dict.keys():
        plt.scatter(p_labels, [overestimation_dict[query_id][p] for p in p_values], color="red", )
        # label="using multiple LPs")
        if plot_loose_bounds:
            plt.scatter(p_labels, [overestimation_dict_looser_bounds[query_id][p] for p in p_values],
                        color="blue", )  # label="reusing og LP solution variables")
        # plt.scatter(p_labels, [true_norms_dict["l" + str(p)][query_id - 1] for p in p_values], label=str(query_id) + "_true")
        # plt.scatter(p_labels, [estimated_norms_dict["l" + str(p)][query_id - 1] for p in p_values],
        #           label=str(query_id) + "_estimated")

    # plt.legend()
    plt.ylabel("q-error")
    plt.xlabel(r"$\ell_p$-norm")
    if paper_version:
        folder = str(LpBoundPaths.OUTPUT_DIR) + "/figures/"
        if plot_title:
            filename = plot_title + "_points.pdf"
        else:
            filename = "comparison.pdf"
        export_figure(fig, folder + filename)
    else:
        plt.show()

    fig = plt.figure()
    width = 0.2
    if plot_loose_bounds:
        positions_A = [i - width for i in p_values]
    else:
        positions_A = [p for p in p_values]
    positions_B = [i + width for i in p_values]

    plt.boxplot([[overestimation_dict[query_id][p] for query_id in overestimation_dict.keys()] for p in p_values],
                label="using multiple LPs", positions=positions_A, widths=0.25)
    if plot_loose_bounds:
        plt.boxplot(
            [[overestimation_dict_looser_bounds[query_id][p] for query_id in overestimation_dict_looser_bounds.keys()]
             for p in p_values], label=prefix_to_use, positions=positions_B, widths=0.25,
            boxprops=dict(color="red"))

    plt.xticks(np.arange(0, 12), p_labels)
    plt.yscale('log')
    plt.ylabel("q-error (log scale)")
    plt.xlabel(r"$\ell_p$-norm")
    if plot_loose_bounds:
        plt.legend()
    if plot_title and not paper_version:
        count_plotted_queries = len(true_norms_dict["QueryID"]) - count_skipped_rows
        if count_plotted_queries == 1:
            plt.title(plot_title + " (1 Query)")
        plt.title(plot_title + f" ({count_plotted_queries} Queries)")
    plt.tight_layout()
    if paper_version:
        folder = str(LpBoundPaths.OUTPUT_DIR) + "/figures/"
        if plot_title:
            filename = plot_title + "_overestimation.pdf"
        else:
            filename = "comparison.pdf"
        export_figure(fig, folder + filename)
    else:
        plt.show()

    # comparing CTE and regular version.
    if plot_loose_bounds and compare_CTEs:
        fig = plt.figure()
        plt.boxplot([[overestimation_dict_looser_bounds[query_id][p] - overestimation_dict[query_id][p] for query_id in
                      overestimation_dict.keys()] for p in p_values],
                     positions=positions_A, widths=0.25)
        plt.xticks(np.arange(0, 12), p_labels)
        plt.yscale('linear')
        plt.ylabel("difference one-shot q-error - CTE q-error (absolute difference)")
        plt.xlabel(r"$\ell_p$-norm")
        if plot_loose_bounds:
            plt.legend()
        if plot_title and not paper_version:
            count_plotted_queries = len(true_norms_dict["QueryID"]) - count_skipped_rows
            if count_plotted_queries == 1:
                plt.title(plot_title + " (1 Query)")
            plt.title(plot_title + f" ({count_plotted_queries} Queries)")
        plt.tight_layout()
        if paper_version:
            folder = str(LpBoundPaths.OUTPUT_DIR) + "/figures/"
            if plot_title:
                filename = plot_title + "_overestimation_CTE_vs_One-shot.pdf"
            else:
                filename = "comparison.pdf"
            export_figure(fig, folder + filename)
        else:
            plt.show()

    for i in row_numbers:
        if stop_plotting_early and i >= stop_plotting_after:
            # don't plot each column's norms individually if there are too many
            return

        query_id_name = true_norms_dict["QueryID"][i]
        fig = plt.figure()

        if not paper_version:
            plt.title("p_norms for " + str(query_id_name))

        plt.scatter(p_labels, [estimated_norms_dict["l" + str(p)][i] for p in p_values],
                    label="estimated norm", color="C1")
        plt.scatter(p_labels, [true_norms_dict["l" + str(p)][i] for p in p_values], label="true norm",
                    color="C0")
        if plot_loose_bounds:
            plt.scatter([str(p) for p in p_values],
                        [estimated_norms_dict[prefix_to_use + "_l" + str(p)][i] for p in p_values],
                        label="estimated norm " + prefix_to_use)
            # TODO also compare using gby to not using gby

        plt.yscale('log')
        from matplotlib.ticker import LogLocator
        ax = plt.gca()
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=range(2, 10)))
        plt.ylabel(r"norm value (log scale)")
        plt.xlabel(r"$\ell_p$-norm")
        # TODO idk if having a fixed scale is that helpful
        plt.ylim(bottom=1)
        plt.legend()
        plt.tight_layout()
        if paper_version:
            if plot_title:
                filename = plot_title + "individual_norms_" + str(i)
            else:
                filename = "individual_norms_" + str(i)
            filename += "_" + query_id_name
            filename += ".pdf"
            export_figure(fig, str(LpBoundPaths.OUTPUT_DIR) + "/figures/" + filename)
        else:
            plt.show()


# based on this stackoverflow answer: https://stackoverflow.com/a/19242176
def _mk_groups(data):
    try:
        newdata = data.items()
    except:
        return

    thisgroup = []
    groups = []
    for key, value in newdata:
        newgroups = _mk_groups(value)
        if newgroups is None:
            thisgroup.append((key, value))
        else:
            thisgroup.append((key, len(newgroups[-1])))
            if groups:
                groups = [g + n for n, g in zip(newgroups, groups)]
            else:
                groups = newgroups
    return [thisgroup] + groups


def add_line(ax, xpos, ypos):
    line = plt.Line2D([xpos, xpos], [ypos + .1, ypos],
                      transform=ax.transAxes, color='black')
    line.set_clip_on(False)
    ax.add_line(line)


def label_group_boxplot(ax, data):
    groups = _mk_groups(data)
    xy = groups.pop()
    x, y = zip(*xy)
    ly = len(y)
    xticks = range(1, ly + 1)

    ax.boxplot(y, positions=xticks)
    ax.set_xticks(xticks)
    ax.set_xticklabels(x)
    ax.set_xlim(.5, ly + .5)
    # ax.set_yscale("log")
    # ax.yaxis.grid(True)

    scale = 1. / ly
    for pos in range(ly + 1):
        # add_line(ax, pos * scale, -.1) lines for the smaller groups
        pass
    ypos = -.2
    while groups:
        group = groups.pop()
        pos = 0
        for label, rpos in group:
            lxpos = (pos + .5 * rpos) * scale
            ax.text(lxpos, ypos, label, ha='center', transform=ax.transAxes)
            add_line(ax, pos * scale, ypos)  # lines between the larger groups
            pos += rpos
        # add_line(ax, pos * scale, ypos) # lines for a potential 3rd group?
        ypos -= .1


def plot_overestimation_comparison(benchmark, test_type, all_join_orderings, size2x=False):
    """compares different benchmark types overestimations (q-errors) by plotting the boxplots next to each other"""
    # dict first (upper) join type -> snd (lower) join type -> list of all q-errors
    # data_dict: dict[str, dict[str, list[float]]] = {}
    data_dict: dict[str, list[float]] = {}
    for cur_types in all_join_orderings:
        estimation_type = "_+_".join(cur_types) + "_Joins"
        folder = f"{LpBoundPaths.RESULTS_DIR}/{test_type}/{benchmark}/combinations/{estimation_type}"
        filepath_q_errors = folder + f"/lpbound_{benchmark}_q_errors.csv"
        if not os.path.exists(filepath_q_errors):
            continue
        cur_overestimation_df = pd.read_csv(filepath_q_errors)
        cur_dict = cur_overestimation_df.to_dict()
        cur_l1_overestimates = [cur_dict["1"][row] for row in cur_dict["1"].keys()]
        combine_left_and_right_outer = False

        # if (cur_types[0] not in data_dict
        #        and (not combine_left_and_right_outer or cur_types[0] != "RIGHT")):
        #    data_dict[cur_types[0]] = {}

        if not combine_left_and_right_outer:
            num_queries = len(cur_l1_overestimates)
            name = cur_types[0] + "+\n" + cur_types[1] + "\n"
            if num_queries == 1:
                name += "(1 Query)"
            else:
                name += f"({num_queries} Queries)"
            data_dict[name] = cur_l1_overestimates
        else:
            if cur_types[0] == "RIGHT":
                if cur_types[1] == "RIGHT":
                    data_dict["LEFT"]["LEFT"] += cur_l1_overestimates
                else:
                    data_dict["LEFT"][cur_types[1]] += cur_l1_overestimates
            elif cur_types[1] == "RIGHT":
                data_dict[cur_types[0]]["LEFT"] += cur_l1_overestimates

            else:
                data_dict[cur_types[0]][cur_types[1]] = cur_l1_overestimates

    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1)

    # label_group_boxplot(ax, data_dict)
    y = list(data_dict.values())
    ly = len(y)
    xticks = range(1, ly + 1)

    ax.boxplot(y, positions=xticks)
    ax.set_xticks(xticks)
    ax.set_xticklabels(list(data_dict.keys()))
    ax.set_xlim(.5, ly + .5)

    if size2x:
        cur_width = fig.get_figwidth()
        fig.set_figwidth(cur_width * 2)
    plt.tight_layout()
    fig.subplots_adjust(bottom=0.2)

    plt.yscale('log')
    plt.ylabel("q-error (log scale)")
    # plt.legend()

    path = str(LpBoundPaths.OUTPUT_DIR) + "/figures/plot_any_2_overestimation.pdf"
    export_figure(fig, path=path)
    # plt.show()


def create_tpcds_csv_files():
    con = duckdb.connect()

    con.sql("CALL dsdgen(sf=1)")
    tables = con.sql("SELECT table_name FROM information_schema.tables WHERE table_schema='main'").fetchall()

    # Export each table
    for (t,) in tables:
        con.sql(f"COPY {t} TO '{t}.csv' (HEADER, DELIMITER ',');")
        print(t + ".csv")


def create_tpcds_query_file():
    con = duckdb.connect()
    con.sql(f"COPY (SELECT query FROM tpcds_queries()) TO tpcdsQueries.sql;")
    with open("./tpcdsQueries.sql", "r") as f:
        text = f.read()
        all_sqls = " ".join(text.split())
        split_sqls = all_sqls.split(";")
        split_sqls[0] = split_sqls[0].removeprefix('query "')
        for i in range(len(split_sqls)):
            split_sqls[i] = split_sqls[i].removeprefix(' " "')
            split_sqls[i] = split_sqls[i].strip()

    if split_sqls[-1] == "\"":
        split_sqls = split_sqls[:-1]
    split_sqls[-1] += ";"

    # filtering out all queries that don't have subqueries
    split_sqls = [sql for sql in split_sqls if "WITH" in sql and "GROUP" in sql]

    with open("./tpcdsQueries.sql", "w") as f:
        combined_queries = ";\n".join(split_sqls)
        f.write(combined_queries)
    # TODO more parsing probably needed. Like replacing group bys etc, if we want to run on LpBound


def estimate_tpcds_q1(verbose=True):
    dump_lp_program_path = f"{LpBoundPaths.OUTPUT_DIR}/lp_programs/tpcds_sub_query/"
    config = LpBoundConfig(
        benchmark_name="tpcds",
        num_mcvs=5000,
        num_buckets=128,
        p_max=10,
        enable_groupby=True,
    )
    build_lpbound_statistics(config)
    subquery_sql = """SELECT DISTINCT (sr.sr_customer_sk, sr.sr_store_sk)
                      FROM store_returns sr,
                           date_dim d
                      WHERE sr.sr_returned_date_sk = d.d_date_sk
                        and d.d_year = 2000"""
    # statistics, domain_size_statistics, jg = fetch_statistics_for_query(subquery_sql, config)

    columns_to_compute_norms_for = [("SR", "sr_customer_sk"), ("SR", "sr_store_sk")]
    card_est, p_norms = estimate_p_norms(input_query_sql=subquery_sql, config=config,
                                         dump_lp_program_file=dump_lp_program_path + "sub_query.lp", verbose=verbose,
                                         compute_p_norms=True, compute_p_norms_fast=False,
                                         columns_to_compute_norms_for=columns_to_compute_norms_for)

    injected_norms = {}

    for alias_col_pair in p_norms.keys():
        # if there is 1 group by var, p0 == p1, otherwise p0<=p1, so p1 is a valid upper bound.
        # TODO Could really just reuse the domain size from the subquery, though. Look into that, too
        #  for multiple group bys it is the product of individual domain sizes, could take the min between that product and l1
        if 0 not in p_norms[alias_col_pair]:
            p_norms[alias_col_pair][0] = p_norms[alias_col_pair][1]
        p_norm_list = [p_norms[alias_col_pair][p] for p in range(0, 12)]
        print(p_norm_list)
        if alias_col_pair[1] == "sr_customer_sk":
            var_to_inject = ("CTR1", "CTR_CUSTOMER_SK")
        else:  # alias_col_pair[1] == "sr_store_sk":
            var_to_inject = ("CTR1", "CTR_STORE_SK")
        injected_norms[var_to_inject] = p_norm_list

        # computing true norms
        select_clause, remaining_sql = subquery_sql.split("FROM", maxsplit=1)
        select_clause = select_clause.replace("SELECT DISTINCT (sr.sr_customer_sk, sr.sr_store_sk)",
                                              "SELECT DISTINCT sr.sr_customer_sk, sr.sr_store_sk")
        select_clause = select_clause.replace(alias_col_pair[1], alias_col_pair[1] + " as jc ")
        updated_query = "FROM".join([select_clause, remaining_sql])
        con = duckdb.connect("./../../data/duckdb/tpcds_duckdb.db")

        true_norms_df = compute_true_norms_as_df(con, updated_query)

        true_norms_dict = {p: true_norms_df.at[0, "l" + str(p)] for p in range(0, 12)}
        # print(true_norms_dict)

        for p in range(0, 12):
            print(f"overestimation for l{p}:", injected_norms[var_to_inject][p] / true_norms_dict[p])

    # rebuilding statistics without group bys, as Lpbound expects the regular "norms" table instead of "norms groupby" table if the join graph doesn't have the group by attribute
    # config.enable_groupby = False
    # build_lpbound_statistics(config)
    # TODO currently turning the main query into a group by, too, to solve the issue in an easier way
    # TODO revert to that? Both approaches produce the same estimate here, as everything is a primary key anyway...
    main_query_sql = f"""SELECT DISTINCT (ctr1.ctr_customer_sk)
                    FROM customer_total_return ctr1, customer c, store s
                    WHERE ctr1.ctr_customer_sk = c.c_customer_sk
                        AND s.s_store_sk = ctr1.ctr_store_sk
                        AND s.s_state = 'TN' """

    # injecting the subquery norms so they are used instead of fetching statistics. with the estimated norms getting used in the process already to not mess up e.g.
    # the prefix trick by loading too small values from the fake tables

    card_est, _ = estimate_p_norms(input_query_sql=main_query_sql, config=config,
                                   dump_lp_program_file=dump_lp_program_path + "main_query.lp", verbose=verbose,
                                   compute_p_norms=False, compute_p_norms_fast=False, injected_norms=injected_norms)
    print("estimated card", card_est)

    subquery_sql_with_renamed_col = subquery_sql.replace(
        "SELECT DISTINCT (sr.sr_customer_sk, sr.sr_store_sk)",
        "SELECT DISTINCT sr.sr_customer_sk AS ctr_customer_sk, sr.sr_store_sk AS ctr_store_sk")
    main_query_sql = main_query_sql.replace("customer_total_return", "customer_total_return_new")
    main_query_sql = main_query_sql.replace("SELECT DISTINCT (",
                                            "SELECT COUNT (DISTINCT ")  # replaces 'distinct (...)' with 'count ( distinct ...)'
    combined_query = f"""WITH customer_total_return_new AS
         ({subquery_sql_with_renamed_col})
         {main_query_sql}"""

    true_card = con.sql(combined_query).fetchone()
    print("true cardinality: ", true_card)


joblight_gby_q_53 = "SELECT DISTINCT(mc.company_type_id, t.kind_id) FROM movie_companies AS mc, movie_info AS mi, title AS t WHERE mc.company_id = 22956 AND mi.info_type_id = 16 AND t.id = mc.movie_id AND t.production_year > 2010 AND t.id = mi.movie_id AND mc.company_type_id IS NOT NULL AND t.kind_id IS NOT NULL;"
query_24a = "with ssales as (select c_last_name , c_first_name , s_store_name , ca_state , s_state , i_color , i_current_price , i_manager_id , i_units , i_size from store_sales , store_returns , store , item , customer , customer_address where ss_ticket_number = sr_ticket_number and ss_item_sk = sr_item_sk and ss_customer_sk = c_customer_sk and ss_item_sk = i_item_sk and ss_store_sk = s_store_sk and c_current_addr_sk = ca_address_sk and s_zip = ca_zip and s_market_id = 9 and i_color = 'turquoise' group by c_last_name , c_first_name , s_store_name , ca_state , s_state , i_color , i_current_price , i_manager_id , i_units , i_size) select c_last_name , c_first_name , s_store_name from ssales group by c_last_name , c_first_name , s_store_name order by c_last_name , c_first_name , s_store_name"
tpcds_q1 = "WITH customer_total_return_new AS (SELECT DISTINCT sr.sr_customer_sk AS ctr_customer_sk, sr.sr_store_sk AS ctr_store_sk FROM store_returns sr, date_dim d WHERE sr.sr_returned_date_sk = d.d_date_sk and d.d_year = 2000) SELECT DISTINCT (ctr1.ctr_customer_sk) FROM customer_total_return_new ctr1, customer c, store s WHERE ctr1.ctr_customer_sk = c.c_customer_sk AND s.s_store_sk = ctr1.ctr_store_sk AND s.s_state = 'TN'"


def run_regular_lpbound():
    config = LpBoundConfig(
        benchmark_name="joblight",
        p_max=10,
        enable_groupby=True,
    )
    args_og_lp_bound = {"input_query_sql": joblight_gby_q_53,
                        "config": config,
                        "dump_lp_program_file": None,
                        "verbose": True,
                        "compute_p_norms": False,
                        "compute_p_norms_fast": False,
                        "timer": None}
    estimate_p_norms(**args_og_lp_bound)


def _extract_join_vars_group_by_vars(query):
    ast = parse_one(query)
    group_by_column_sets = []
    join_columns = set()
    equality_columns = set()
    range_columns = set()
    for select_node in ast.find_all(exp.Select):
        # finding group_by columns
        current_group_by_set = set()
        if "group" in select_node.args:
            for group_by_instance in select_node.args["group"].args["expressions"]:
                group_by_column = group_by_instance.this
                current_group_by_set.add(group_by_column)
            group_by_column_sets.append(current_group_by_set)

        # finding all join_columns
        # Currently only handling implicit joins (comma-join having an equality predicate in the where clause)
        # as well as equality predicates
        if "where" in select_node.args:
            for cond in select_node.args["where"].find_all(exp.EQ):
                # Only treat as join condition if both sides are Column objects
                if isinstance(cond.left, exp.Column) and isinstance(cond.right, exp.Column):
                    join_columns.add((cond.left.sql()))
                    join_columns.add(cond.right.sql())

                # equality predicates...
                if isinstance(cond.right, exp.Literal):
                    equality_columns.add(cond.left.sql())
            # TODO range predicates:
            for range_expression in [exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Between]:
                for cond in select_node.args["where"].find_all(range_expression):
                    if isinstance(cond.right, exp.Literal):
                        range_columns.add(cond.left.sql())
            # TODO BETWEEN might need special handling?
    return group_by_column_sets, join_columns, equality_columns, range_columns


def extract_vars_to_update_schema(query, schema_path):
    group_by_column_sets, join_columns, equality_columns, range_columns = _extract_join_vars_group_by_vars(query)
    short_to_table_dict = {}
    with open(schema_path, "r") as fd:
        json_dictionary = json.loads(fd.read())
        relations_dict = json_dictionary["relations"]
        all_tables = relations_dict.keys()

    for table in all_tables:
        # the shorthand is usually the combination of the first letter of each word in the table name
        # e.g. "customer_returns" becomes "cr"
        table = table.lower()
        table_shorthand = "".join([part[0] for part in table.split(
            "_")])  # TODO make sure this is only about actual tables, not given aliases??
        # exceptions:
        exceptions = {"date_dim": "d", "inventory": "inv"}
        if table in exceptions.keys():
            table_shorthand = exceptions[table]
        short_to_table_dict[table_shorthand] = table

    table_to_join_vars_dict = {}
    table_to_equality_vars_dict = {}
    table_to_range_vars_dict = {}
    table_to_group_by_sets_dict = {}

    # TODO that kind of extracting just doesn't seem to work well with table/column aliases from subqueries being reused in the main queries
    # TODO also what about the table alias being included. E.g. need different (string-) handling between "ct1.customer" and just "customer"
    # TODO problem seems to be that the function assumes unqualified (i.e. no alias in front of) columns, but sometimes tpcds does use qualifiers...
    # TODO also try to skip CTEs newly created attributes completely?
    # Adding them to the schema.json
    for column in join_columns:
        # TODO skip stuff from CTEs
        if "." in column:
            table, column = column.split(".", maxsplit=1)
        else:
            table_shorthand = column.split("_")[0]
            table = short_to_table_dict[table_shorthand]
        if table not in table_to_join_vars_dict:
            table_to_join_vars_dict[table] = [column]
        else:
            table_to_join_vars_dict[table].append(column)

    for column in equality_columns:
        if "." in column:
            table, column = column.split(".", maxsplit=1)
        else:
            table_shorthand = column.split("_")[0]
            table = short_to_table_dict[table_shorthand]

        if table not in table_to_equality_vars_dict:
            table_to_equality_vars_dict[table] = [column]
        else:
            table_to_equality_vars_dict[table].append(column)

    for column in range_columns:
        if "." in column:
            table, column = column.split(".", maxsplit=1)
        else:
            table_shorthand = column.split("_")[0]
            table = short_to_table_dict[table_shorthand]

        if table not in table_to_range_vars_dict:
            table_to_range_vars_dict[table] = [column]
        else:
            table_to_range_vars_dict[table].append(column)

    for group_by_set in group_by_column_sets:
        current_sets = {}
        for column in group_by_set:
            column_str = column.this
            table_shorthand = column_str.split("_")[0]
            table = short_to_table_dict[table_shorthand]
            if not table in current_sets:
                current_sets[table] = set()
            current_sets[table].add(column_str)

            # Also add group_by vars as join vars, so when we create fake join_pools for them, we can fetch their statistics...
            if table not in table_to_join_vars_dict:
                table_to_join_vars_dict[table] = [column_str]
            else:
                table_to_join_vars_dict[table].append(column_str)

        for available_tables in current_sets.keys():
            if available_tables in table_to_group_by_sets_dict:
                table_to_group_by_sets_dict[available_tables].append(current_sets[available_tables])
            else:
                table_to_group_by_sets_dict[available_tables] = [current_sets[available_tables]]
    with open(schema_path, "r") as fd:
        json_dictionary = json.loads(fd.read())

        for table, join_vars in table_to_join_vars_dict.items():
            table = table.upper()
            if not table in json_dictionary["join_variables"]:
                json_dictionary["join_variables"][table] = []

            for join_var in join_vars:
                join_var = join_var.upper()
                if join_var not in json_dictionary["join_variables"][table]:
                    json_dictionary["join_variables"][table].append(join_var)

        for table, eq_vars in table_to_equality_vars_dict.items():
            table = table.upper()
            if not table in json_dictionary["equality_predicate_variables"]:
                json_dictionary["equality_predicate_variables"][table] = []

            for eq_var in eq_vars:
                eq_var = eq_var.upper()
                if eq_var not in json_dictionary["equality_predicate_variables"][table]:
                    json_dictionary["equality_predicate_variables"][table].append(eq_var)

        for table, range_vars in table_to_range_vars_dict.items():
            table = table.upper()
            if not table in json_dictionary["range_predicate_variables"]:
                json_dictionary["range_predicate_variables"][table] = []

            for range_var in range_vars:
                range_var = range_var.upper()
                if range_var not in json_dictionary["range_predicate_variables"][table]:
                    json_dictionary["range_predicate_variables"][table].append(range_var)

        for table, group_by_sets in table_to_group_by_sets_dict.items():
            table = table.upper()
            if not table in json_dictionary["groupby_variables"]:
                json_dictionary["groupby_variables"][table] = []

            # TODO duplicate check of sets?
            for group_by_set in group_by_sets:
                group_by_list = sorted([group_by_var.upper() for group_by_var in group_by_set])
                if group_by_list not in json_dictionary["groupby_variables"][table]:
                    json_dictionary["groupby_variables"][table].append(group_by_list)

    output_path = schema_path  # .replace(".json", "_2.json")
    with open(output_path, "w") as fd_output:
        json.dump(json_dictionary, fd_output, indent=4)


def bring_sql_into_format(full_query, schema_data):
    # removing comments
    full_sql = ""
    for line in full_query.splitlines():
        full_sql += line.split("--")[0] + " "
    full_query = full_sql.strip()
    # qualifying columns, etc.
    ast = parse_one(full_query)
    qualify(ast, schema=schema_data["relations"], quote_identifiers=False)

    # split off subquery
    subquery_ast = ast.args.pop("with", None)
    subquery = subquery_ast.sql()

    main_query_ast = ast
    main_query = main_query_ast.sql()

    # converting group by variables into select distinct statements
    # handling individually in case only one of the two has distinct
    if "distinct" not in main_query.lower():
        if "group" in main_query.lower():
            main_query_ast.find(exp.Select).set("distinct", exp.Distinct())
            main_query_ast.args.pop("group", None)
        else:
            main_query_ast.find(exp.Select).set("expressions", [exp.Star()])

    for select_node in subquery_ast.find_all(exp.Select):
        if "distinct" not in select_node.sql().lower() and "group" in select_node.sql().lower():
            select_node.set("distinct", exp.Distinct())
            select_node.args.pop("group", None)
        else:
            select_node.set("expressions", [exp.Star()])

    # TODO assert select variables == groupby variables
    #  potential Problem: if there are some group_by columns that are only appearing in aggregate functions (that might have been removed already)
    # TODO also might need to add that not null part when converting from group-by to distinct...

    # re-adding subquery into main query
    with_keyword = "with"  # TODO need to fix an SQLGlot version to not need to differentiate between with and with_
    if "with_" in main_query_ast.args:
        with_keyword = "with_"
    main_query_ast.set(with_keyword, subquery_ast)
    full_query = main_query_ast.sql()

    # bringing everything into a single line
    return " ".join(full_query.split())


def write_subqueries_to_file(query_ids_to_process=[1, 30],
                             schema_path=f"{LpBoundPaths.BENCHMARKS_DIR}/schemas/tpcds_schema.json"):
    with open(schema_path, "r") as fd:
        schema_data = json.load(fd)
    for query_id in query_ids_to_process:
        query_location = f"{LpBoundPaths.BENCHMARKS_DIR}/workloads/tpcds/individual_queries/{query_id}.sql"
        # shorted version with distinct instead of group-by
        with open(query_location, "r") as fd:
            query = fd.read()
        extract_vars_to_update_schema(query, schema_path)
        query = bring_sql_into_format(query, schema_data)

        # manually extract subquery
        # TODO currently a bit hacky.
        query_split = query.split("SELECT") if "SELECT" in query else query.split("select")
        with_part, subquery, main_query = query_split[0], query_split[1], query_split[2]
        subquery = subquery.strip()
        subquery = "SELECT " + subquery[:-1]  # removing the closing parentheses and adding select-clause back

        # TODO reset benchmark file
        tpcds_benchmark_file = f"{LpBoundPaths.BENCHMARKS_DIR}/workloads/tpcds/tpcdsQueries.sql"
        with open(tpcds_benchmark_file, "a") as fd:
            print("writing: ", subquery)
            fd.write(subquery + "\n")


def plot_full_query_estimations(data_estimates=None, x_labels=("1", "30", "34")):
    if data_estimates is None:
        data_estimates = {
            'True Cardinality': (49933, 636, 353),
            'Estimate': (81041, 18542, 240000),
            'Estimate single group-bys': (81041, 18542, 240000),
            'Estimate no gby': (81041, 18542, 2750554),
        }
    plt.figure(dpi=1200)

    labels = list(data_estimates.keys())
    data = np.array(list(data_estimates.values()))

    x = np.arange(len(x_labels))
    width = 0.15

    fig, ax = plt.subplots()

    for i, label in enumerate(labels):
        ax.bar(x + (i - 1) * width, data[i], width, label=label, alpha=0.75)

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("TPC-DS Queries")
    ax.set_ylabel("Estimated Cardinality")
    # ax.set_yscale("log")
    ax.legend()
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    plt.yscale("log")
    plt.tight_layout()

    export_figure(fig, f"{LpBoundPaths.OUTPUT_DIR}/figures/barplot.pdf")


# from https://stackoverflow.com/a/73248888
def get_values_with_key_from_nested_json(data, key):
    if isinstance(data, list):
        # check nested elements
        for item in data:
            yield from get_values_with_key_from_nested_json(item, key)

    elif isinstance(data, dict):
        # check key in dictionary
        if key in data.keys():
            yield data[key]

        # check nested elements
        for item in data.values():
            yield from get_values_with_key_from_nested_json(item, key)


def count_join_occurrences():
    # TODO need schemas for the other stackoverflow versions...
    for benchmark in ["joblight", "sqlstorm_tpc-ds",
                      "sqlstorm_tpc-h",
                      "sqlstorm_stackoverflow", "sqlstorm_job",
                      "sqlstorm_stackoverflow", "sqlstorm_job",
                      "tpcds"
                      ]:
        benchmark_to_schema = {
            # "sqlstorm_tpc-ds" : "tpcds",
            "sqlstorm_tpc-h": "tpch",
            "sqlstorm_stackoverflow": "stats",
            "sqlstorm_job": "joblight",
        }
        if benchmark in benchmark_to_schema:
            benchmark_schema_name = benchmark_to_schema[benchmark]
        else:
            benchmark_schema_name = benchmark
        schema_path = f"{LpBoundPaths.SCHEMAS_DIR}/{benchmark_schema_name}_schema.json"
        with open(schema_path, "r") as f:
            schema_data: BenchmarkSchema = json.load(f)
        db_manager = DatabaseManager(benchmark_schema=schema_data)
        con = db_manager.create_or_load_db(read_only=False)
        queries_file = f"{LpBoundPaths.WORKLOADS_DIR}/{benchmark}/{benchmark}Queries.sql"
        with open(queries_file, "r") as f:
            queries = f.readlines()

        global_join_types_to_count = {}
        join_types_to_number_queries = {}
        num_counted = 0
        count_skipped = 0
        i = 0
        for query in queries:
            i = i + 1
            try:
                _, res = con.execute("explain (format JSON)" + query).fetchone()
            except Exception as e:
                # print(f"cannot handle {benchmark} query: {query}")
                count_skipped += 1
                # print(e)
                continue
            num_counted += 1
            json_data = json.loads(res)
            join_list = list(get_values_with_key_from_nested_json(json_data, "Join Type"))
            join_types = set(join_list)

            cur_join_types_to_count = {join_type: len([x for x in join_list if x == join_type]) for join_type in
                                       join_types}

            for key, count in cur_join_types_to_count.items():
                if key not in join_types_to_number_queries:
                    global_join_types_to_count[key] = count
                    join_types_to_number_queries[key] = 1
                else:
                    global_join_types_to_count[key] += count
                    join_types_to_number_queries[key] += 1
        print(benchmark)
        print("count join types total", global_join_types_to_count)
        print("count queries with join types", join_types_to_number_queries)
        print("count queries considered", num_counted)
        print("count queries not supported by DuckDB (or schema)", count_skipped)
        print("")
        print("")


def convert_joblight_to_nested_CTEs():
    benchmark = "joblight"
    workload_file = f"{LpBoundPaths.WORKLOADS_DIR}/{benchmark}/{benchmark}Queries.sql"
    schema_path = f"{LpBoundPaths.BENCHMARKS_DIR}/schemas/{benchmark}_schema.json"
    output_file = f"{LpBoundPaths.WORKLOADS_DIR}/{benchmark}/{benchmark}Queries_as_CTEs.sql"
    with open(schema_path, "r") as fd:
        schema_data = json.load(fd)
    with open(workload_file, "r") as f:
        queries = f.readlines()

    query_ids = range(1, len(queries) + 1)
    output_queries = []
    for query_id in tqdm(range(len(query_ids))):
        cur_query = queries[query_id - 1]
        new_sql = convert_query_to_nested_CTEs(cur_query, schema_data['relations'])
        new_sql.strip()
        assert new_sql
        output_queries.append(new_sql)
    assert len(queries) == len(output_queries)
    with open(output_file, "w") as f:
        f.writelines("\n".join(output_queries) + "\n")


def convert_query_to_nested_CTEs(query, schema_data):
    ast = parse_one(query)

    alias_to_join_column_map = {}
    for eq_pred in ast.find_all(exp.EQ):
        if isinstance(eq_pred.left, exp.Column) and isinstance(eq_pred.right, exp.Column):
            # join
            alias_to_join_column_map[eq_pred.left.table] = eq_pred.left.this.this
            alias_to_join_column_map[eq_pred.right.table] = eq_pred.right.this.this

    list_predicates_remaining: list[exp.EQ | exp.GT | exp.GTE | exp.LT | exp.LTE | exp.Between] = []
    list_tables_remaining = [t for t in ast.find_all(exp.Table)]
    where_clause = ast.find(exp.Where)
    for predicate_type in [exp.EQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Between]:
        list_predicates_remaining += [p for p in where_clause.find_all(predicate_type)]

    # converting it to nested CTEs
    # (all joins are on a single join column/pool: t.id)
    # first pick two tables, turn their join into a CTE move all related predicates.
    # Then always take 1 table combine it with the previous CTE into a new CTE move all remaining related predicates there...

    if len(list_tables_remaining) <= 2:
        return query.replace("\n", " ")  # No need for CTEs
    sql_output = "WITH "
    tables_CTE = []
    predicates_cur_CTE = []

    cte_counter = 0
    # initialize with title.id as that is a PK
    prev_CTE_name = "title"
    aliases_in_CTE = ["t"]
    table_node = None
    for table in list_tables_remaining:
        if table.this.this == prev_CTE_name:
            table_node = table
    assert table_node is not None
    list_tables_remaining.remove(table_node)
    tables_CTE.append(table_node)

    for predicate in list_predicates_remaining[:]:
        if isinstance(predicate.left, exp.Column) and predicate.left.table in aliases_in_CTE:
            if isinstance(predicate.right, exp.Literal) or (
                    isinstance(predicate.right, exp.Column) and predicate.right.table in aliases_in_CTE):
                list_predicates_remaining.remove(predicate)
                predicates_cur_CTE.append(predicate)

    for table_main in list_tables_remaining[:]:
        list_tables_remaining.remove(table_main)
        table_name = table_main.this.this
        table_alias = table_main.alias

        for predicate in list_predicates_remaining[:]:
            if isinstance(predicate.left, exp.Column) and (
                    predicate.left.table in aliases_in_CTE or predicate.left.table == table_alias) and (
                    isinstance(predicate.right, exp.Literal) or (isinstance(predicate.right, exp.Column) and (
                    predicate.right.table in aliases_in_CTE or predicate.right.table == table_alias))):
                # if all aliases used in the predicate are present between the CTE and the new table to add, move the predicate to the new CTE
                list_predicates_remaining.remove(predicate)
                predicates_cur_CTE.append(predicate)

        for predicate in predicates_cur_CTE:
            if predicate.left.table in aliases_in_CTE:
                predicate.left.set("table", exp.to_identifier(prev_CTE_name))
            if isinstance(predicate.right, exp.Column) and predicate.right.table in aliases_in_CTE:
                predicate.right.set("table", exp.to_identifier(prev_CTE_name))

        select_stmts = [f"{alias}.{column} as {column}" for (alias, column) in alias_to_join_column_map.items() if
                        alias == table_alias]
        select_stmts += [f"{prev_CTE_name}.{column} as {column}" for (alias, column) in alias_to_join_column_map.items()
                         if alias in aliases_in_CTE]
        CTE_ast = (
            exp
            .select(*select_stmts)
            .from_(f"{prev_CTE_name} as {prev_CTE_name}")
            .join(f"{table_name} as {table_alias}")
        )
        if predicates_cur_CTE:
            combined_predicates = exp.and_(*predicates_cur_CTE)
            CTE_ast.where(combined_predicates, copy=False)
        else:
            assert False
        prev_CTE_name = "cte" + str(cte_counter)
        cte_counter += 1
        aliases_in_CTE.append(table_alias)
        predicates_cur_CTE = []

        if len(list_predicates_remaining) > 0:
            sql_output += f" {prev_CTE_name} AS ({CTE_ast.sql()}),"
        else:
            # remove the comma from the last CTE
            sql_output = sql_output[:-1]

            # last CTE becomes main query.
            # The main query needs select *
            main_query = CTE_ast.sql()
            select, rest = main_query.split(" FROM ", maxsplit=1)
            main_query = "SELECT * FROM " + rest
            sql_output += " " + main_query

    return sql_output


sql_storm_semi_query = """SELECT COUNT(*)                AS total_sales,
                                 SUM(ws_ext_sales_price) AS total_revenue,
                                 AVG(ws_quantity)        AS avg_quantity_per_sale
                          FROM web_sales
                          -- WHERE ws_sold_date_sk BETWEEN 2450000 AND 2450500 -- no entries in that range. lowest is 2450816 (on SF=10)
                          WHERE ws_sold_date_sk BETWEEN 2450000 AND 2450817
                            AND ws_ship_mode_sk IN
                              -- (SELECT sm_ship_mode_sk FROM ship_mode WHERE sm_type = 'Standard') -- no sm_type 'Standard' either. Could e.g. be 'EXPRESS'
                                (SELECT sm_ship_mode_sk FROM ship_mode WHERE sm_type = 'EXPRESS')
                          GROUP BY ws_ship_mode_sk
--ORDER BY total_revenue DESC;"""

tpcds_q3 = """select dt.d_year
                   , item.i_brand_id     brand_id
                   , item.i_brand        brand
                   , sum(ss_sales_price) sum_agg
              from date_dim dt
                 , store_sales
                 , item
              where dt.d_date_sk = store_sales.ss_sold_date_sk
                and store_sales.ss_item_sk = item.i_item_sk
                and item.i_manufact_id = 816
                and dt.d_moy = 11
              group by dt.d_year
                     , item.i_brand
                     , item.i_brand_id
              order by dt.d_year
                     , sum_agg desc
                     , brand_id limit 100; """

PARAMETERS = {'parts': 0, 'l0_theta': 1, 'K': 2, 'hh_theta': 3, 'max_p': 4}
PARAMETER_LABELS = {'parts': 'Partitions', 'l0_theta': 'Light-Theta precision',
                    'K': 'Heavy-key cap K', 'hh_theta': 'Heavy-Theta precision', 'max_p': 'Maximum norm order'}
MODES = ('estimated', 'actual', 'clipped')
LABELS = {'estimated': 'Estimated', 'actual': 'Actual', 'clipped': 'Clipped'}
COLORS = {'estimated': '#718096', 'actual': '#FFC0CB', 'clipped': '#D3D3D3'}
STATS_COMPONENTS = ['l0_stats', 'lp_stats', 'hh_stats']
STATS_COLORS = {'l0_stats': '#277da1', 'lp_stats': '#43aa8b', 'hh_stats': '#e69f00'}
FONT_SIZES = {'title': 20, 'axis_label': 20, 'tick': 20, 'legend': 25, 'base': 20}


def configure_style():
    """Use the PGF/Palatino style from fig2-plot.ipynb."""
    if shutil.which('pdflatex') is None:
        raise RuntimeError('pdflatex is required for LaTeX PDFs.')
    matplotlib.use("pgf")

    matplotlib.rcParams.update({
        "pgf.texsystem": "pdflatex",
        "pgf.rcfonts": False,
        "font.family": "serif",
        "pgf.preamble": "\n".join([
            r"\usepackage{amsmath}",
            r"\usepackage{bm}",
            r"\usepackage{graphicx}",
            r"\usepackage{mathpazo}",
        ]),

        "axes.labelsize": FONT_SIZES["axis_label"],
        "axes.titlesize": FONT_SIZES["title"],
        "axes.titlepad": 6.0,
        "axes.labelpad": 4.0,
        "axes.linewidth": 0.75,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.edgecolor": "black",
        "axes.labelcolor": "black",

        "xtick.labelsize": FONT_SIZES["tick"],
        "ytick.labelsize": FONT_SIZES["tick"] - 3,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 0,
        "ytick.major.size": 2.5,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "ytick.minor.visible": True,

        "lines.linewidth": 3.0,
        "lines.markersize": 7.5,
        "lines.markeredgewidth": 0.8,

        "axes.spines.top": True,  # changed these to True, to get box/border ardound the figure
        "axes.spines.right": True,
        "axes.spines.left": True,
        "axes.spines.bottom": True,

        "legend.fontsize": FONT_SIZES["legend"],
        "legend.frameon": True,
        "legend.handlelength": 2.0,
        "legend.handletextpad": 0.3,
        "legend.columnspacing": 0.8,
        "legend.borderpad": 0.2,

        "font.size": FONT_SIZES["base"],
        "text.color": "black",
        "axes.titleweight": "normal",
        "axes.labelweight": "normal",
        "mathtext.fontset": "cm",
        'grid.linestyle': '--',
        'grid.linewidth': 0.6,
        'grid.alpha': 0.35,
    })


def export_figure(fig, path, preview_width=800):
    """Save an already laid-out figure as PDF, previewing when Poppler is installed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format='pdf', bbox_inches='tight', dpi=300)
    # if shutil.which('pdftoppm') is not None: # TODO could be nice to get to work
    #    preview = subprocess.run(
    #        ['pdftoppm', '-singlefile', '-png', '-scale-to', '1800', str(path)],
    #        check=True, capture_output=True,
    #    )
    #    display(Image(data=preview.stdout, width=preview_width))
    # else:
    #    print('Inline preview skipped: install poppler-utils (Debian/Ubuntu) or '
    #          'poppler (Homebrew) to provide pdftoppm.')
    print(f'PDF: {path}')
    plt.close(fig)
    return path


if __name__ == "__main__":
    # convert_joblight_to_nested_CTEs()
    # exit()
    count_joins = False
    if count_joins:
        count_join_occurrences()
        exit()

    paper_version = True
    # matplotlib.rcParams.update({'font.size': 18})
    if paper_version:
        configure_style()

    # enable once to build benchmarks
    rebuild_benchmarks = False
    if rebuild_benchmarks:
        build_benchmarks("joblight", groupby=False)
        # build_benchmarks("joblight", groupby=True)
        # build_benchmarks("jobrange", groupby=True)
        # build_benchmarks("tpcds", groupby=True)
        # build_benchmarks("tpcds", groupby=False)
    re_write_subqueries = False
    if re_write_subqueries:
        write_subqueries_to_file([1])

    run_tpcds_full_query_estimation = False
    if run_tpcds_full_query_estimation:
        schema_path = f"{LpBoundPaths.BENCHMARKS_DIR}/schemas/tpcds_schema.json"
        with open(schema_path, "r") as fd:
            schema_data = json.load(fd)

        method_to_args = {
            "Estimate": {"include_stats_conditioned_on_gby": True, "condition_on_single_gby_columns": False},
            "Estimate single group-bys": {"include_stats_conditioned_on_gby": True,
                                          "condition_on_single_gby_columns": True},
            "Estimate no gby": {"include_stats_conditioned_on_gby": False, "condition_on_single_gby_columns": False}
        }

        query_ids_to_process = ["1",
                                "1-2xCTE-dep",
                                "30", "34"
                                ]  # "4", "11", "24a", "29a" all take a long time
        true_cardinalities = {"1": 49933, "30": 636, "34": 353, "1-2xCTE": 49933, "1-2xCTE-dep": 34832, "24a": 2,
                              "39a": 45000, "46": 10240, "47": 661716377, "57": 3467601}
        result_dict = {
            "True Cardinality": [true_cardinalities[str(id)] for id in query_ids_to_process],
            "Estimate": [],
            "Estimate single group-bys": [],
            "Estimate no gby": [],
        }

        for query_id_to_run in query_ids_to_process:
            query_location = f"{LpBoundPaths.BENCHMARKS_DIR}/workloads/tpcds/individual_queries/{query_id_to_run}.sql"
            # shorted version with distinct instead of group-by
            with open(query_location, "r") as fd:
                query = fd.read()
            extract_vars_to_update_schema(query, schema_path)
            query_compact = bring_sql_into_format(query, schema_data)
            # TODO automate creating those stub tables?

            config = LpBoundConfig(
                benchmark_name="tpcds",
                num_mcvs=5000,
                num_buckets=128,
                p_max=10,
                enable_groupby=True,
            )

            lp_folder = f"{LpBoundPaths.OUTPUT_DIR}/lp_programs/tpcds_sub_query/"
            for method, args in method_to_args.items():
                card_est = estimate(query_compact, config, lp_folder, verbose=False, **args)
                # estimate_p_norms(query_compact, config, lp_folder, verbose=False, **args)
                result_dict[method].append(card_est)

        plot_full_query_estimations(result_dict, query_ids_to_process)
        exit()

    benchmarks_to_use = [
        "joblight"]  # "joblight", "stats", "jobrange", "jobjoin", "tpcds"] # "joblight_gby", "jobrange_gby"

    use_nested_CTEs = True

    for og_benchmark_name in benchmarks_to_use:
        if "gby" in og_benchmark_name:
            benchmark = og_benchmark_name.split("_")[0]  # jobrange_gby -> jobrange; joblight_gby -> joblight
            variant = "large"  # "small", "mixed", "large"
            workload_file = f"{LpBoundPaths.WORKLOADS_DIR}/{benchmark}_gby/{benchmark}_groupby_{variant}.sql"
            enable_groupby = True
        elif "subqueries" in og_benchmark_name:
            benchmark = og_benchmark_name.split("_")[0]
            workload_file = f"{LpBoundPaths.WORKLOADS_DIR}/{benchmark}/{benchmark}Subqueries.sql"
            enable_groupby = True
        else:
            benchmark = og_benchmark_name
            workload_file = None
            # workload_file = f"{LpBoundPaths.WORKLOADS_DIR}/joblight/joblightQueries_as_CTEs.sql"
            # workload_file = f"{LpBoundPaths.WORKLOADS_DIR}/joblight/joblightQueries.sql"
            enable_groupby = True if "tpcds" in benchmark else False
            enable_groupby = False  # for the case where there is a main query

        if use_nested_CTEs:
            benchmark = og_benchmark_name
            second_workload_file = f"{LpBoundPaths.WORKLOADS_DIR}/{benchmark}/{benchmark}Queries_as_CTEs.sql"
        else:
            second_workload_file = None

        # build_benchmarks(benchmark, enable_groupby)
        # for non group by benchmarks still need to manually add columns_to_compute_norms_for
        if enable_groupby == False and "job" in benchmark:
            overwrite_columns_to_compute_norms_for = [
                ("T", "id"), ]  # ("T", "kind_id")] #TODO revert? [("T", "production_year"), ]
        else:
            overwrite_columns_to_compute_norms_for = None

        verbose = False
        #estimation_benchmarks(benchmark, verbose=verbose, workload_file=workload_file, groupby=enable_groupby,
        #                      overwrite_columns_to_compute_norms_for=overwrite_columns_to_compute_norms_for,
        #                      second_workload_file=second_workload_file)
        with open(f"{LpBoundPaths.SCHEMAS_DIR}/{benchmark}_schema.json", "r") as f:
            schema_data: BenchmarkSchema = json.load(f)

        #compute_outputs_true_lp_norms(benchmark,
        #                              overwrite_columns_to_compute_norms_for=overwrite_columns_to_compute_norms_for,
        #                              workload_file=workload_file, schema_data=schema_data, )
        if overwrite_columns_to_compute_norms_for is not None:
            cols_to_compute = overwrite_columns_to_compute_norms_for[0][0] + "_" + \
                              overwrite_columns_to_compute_norms_for[0][1]
        else:
            cols_to_compute = ""
        plot_title = "accuracy_acyclic_" + og_benchmark_name + "_" + cols_to_compute
        if workload_file and "CTE" in workload_file:
            plot_title += "_nested_CTEs"
        compare_true_and_estimated_p_norms(benchmark, plot_loose_bounds=use_nested_CTEs, stop_plotting_early=True,
                                           stop_plotting_after=5, plot_title=plot_title, paper_version=paper_version,
                                           compare_CTEs=use_nested_CTEs)
