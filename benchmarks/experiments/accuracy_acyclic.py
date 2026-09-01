import json
import os
from math import ceil

import numpy as np
from duckdb import DuckDBPyConnection

from lpbound.acyclic.join_graph.sql_parser import parse_sql_query_to_join_graph
from lpbound.utils.types import AliasColPair
from matplotlib import pyplot as plt
from tqdm import tqdm
import sys
import duckdb
import pandas as pd

from lpbound.acyclic.stat_fetcher.main import fetch_statistics_for_query
from lpbound.duckdb_adapter.duckdb_manager import DatabaseManager
from lpbound.solver.basic_lp_solver import run_base_lp_solver
from lpbound.solver.main import run_solver

# add parent directory to the sys path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lpbound.config.benchmark_schema import load_benchmark_schema, BenchmarkSchema
from lpbound.config.lpbound_config import LpBoundConfig
from lpbound.config.paths import LpBoundPaths
from lpbound.acyclic.lpbound import build_lpbound_statistics, estimate_p_norms

from benchmarks.approaches.postgres.postgres import DatabaseConnection, get_dbConn
from benchmarks.approaches.duckdb_helper.duckdb_helper import (
    get_connection,
    get_duckdb_estimate,
    get_duckdb_estimate_with_time,
)

import sqlglot
from sqlglot import parse_one, exp
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer import build_scope, Scope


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
                          overwrite_columns_to_compute_norms_for=None):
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
        list(range(1, 11 + 1)))}  # the dictionary goes p -> list of p-norms with that specific p
    p_norms_per_p_loose_bound: dict[int | str, list[float]] = {p: [] for p in (
        list(range(1, 11 + 1)))}  # same structure but for the looser estimates that don't run another LP
    this_query_ids: list[str] = []

    timer_p_norms = Timer()
    timer_p_norms_fast = Timer()
    timer_lpbound = Timer()

    # estimating only the l1 norm, (so base LpBound)
    args_og_lp_bound = {"input_query_sql": 1,  # default, will be overwritten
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

    # estimating lp norms with a looser bound without resolving LPs for each norm
    args_fast_compute = args_og_lp_bound.copy()
    args_fast_compute["compute_p_norms"] = False
    args_fast_compute["compute_p_norms_fast"] = True
    args_fast_compute["timer"] = timer_p_norms_fast

    for arguments in [args_compute_p_norms, args_fast_compute, args_og_lp_bound]:
        for i in tqdm(range(len(query_ids))):
            query_id = query_ids[i]

            query_sql = queries[query_id - 1]

            if overwrite_columns_to_compute_norms_for is None and config.enable_groupby:
                columns_to_compute_norms_for = extract_groupby_vars_from_sql(query_sql, load_benchmark_schema(config))
                columns_to_compute_norms_for = [(alias, column.lower()) for (alias, column) in
                                                columns_to_compute_norms_for]
            else:
                columns_to_compute_norms_for = overwrite_columns_to_compute_norms_for

            use_multiple_columns_at_once = True  # TODO more like a temporary switcher. revert to just using all columns (or whatever is best)
            if use_multiple_columns_at_once:
                column_sets = [columns_to_compute_norms_for]
            else:
                column_sets = [[individual_column] for individual_column in columns_to_compute_norms_for]
            for column_set in column_sets:
                arguments["columns_to_compute_norms_for"] = column_set
                arguments["input_query_sql"] = query_sql
                arguments["dump_lp_program_file"] = f"{dump_lp_program_path}/{benchmark}_full_estimations_{query_id}.lp"

                # estimation with one of the methods
                this_estimate, p_norms = estimate_p_norms(**arguments)

                if arguments["compute_p_norms"] and not arguments["compute_p_norms_fast"]:
                    for alias_column_pair in sorted(p_norms.keys()):

                        # new query identifier combining id and for which war the norms are computed,
                        # as there are now multiple sets of p norms being saved per query
                        query_identifier = f"{query_id}__{alias_column_pair[0]}__{alias_column_pair[1]}"
                        this_query_ids.append(query_identifier)
                        estimates.append(this_estimate)

                        norms = p_norms[alias_column_pair]
                        for p, norm in norms.items():
                            p_norms_per_p[p].append(norm)

                if arguments["compute_p_norms_fast"]:
                    for alias_column_pair in sorted(p_norms.keys()):
                        norms = p_norms[alias_column_pair]
                        for p, p_norm_loose_bound in norms.items():
                            p_norms_per_p_loose_bound[p].append(p_norm_loose_bound)

    result_dictionary = {
        "QueryID": this_query_ids,
        "lpbound_Estimate": estimates,
    }
    for p, norms_list in p_norms_per_p.items():
        result_dictionary["l" + str(p)] = norms_list
    for p, norms_list in p_norms_per_p_loose_bound.items():
        result_dictionary["loose_est_l" + str(p)] = norms_list

    result = pd.DataFrame(result_dictionary)

    result.to_csv(f"{estimation_result_path}/lpbound_{benchmark}_full_estimations.csv", index=False)

    print("time spend solving additional LPs (incl. reg LP)", timer_p_norms.total_time)
    print("time spend computing norms fast (incl. reg LP)", timer_p_norms_fast.total_time)
    print("time spend solving reg LpBound LP only", timer_lpbound.total_time)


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
    if groupby:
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


def estimation_benchmarks(benchmark, verbose=False, workload_file=None, columns_to_compute_norms_for=None,
                          groupby: bool | None = None):
    # for benchmark in [  # "stats",
    #    "joblight"  # , "jobrange", "jobjoin",
    # "sqlstorm_job"
    # ]:
    if groupby:
        enable_groupby = groupby
    else:
        enable_groupby = True if benchmark in ["tpcds", "job_gby"] else False
    config = LpBoundConfig(
        benchmark_name=benchmark,
        p_max=10,
        enable_groupby=enable_groupby,
    )

    estimation_experiment(config, verbose=verbose, workload_file=workload_file,
                          overwrite_columns_to_compute_norms_for=columns_to_compute_norms_for)


def compute_true_norms_as_df(con, benchmark_query, query_id: int | str = 1):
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
                                  overwrite_columns_to_compute_norms_for: str | None = None,
                                  workload_file=None, schema_data: BenchmarkSchema = None):
    with open(f"{LpBoundPaths.SCHEMAS_DIR}/{benchmark}_schema.json", "r") as f:
        schema_data: BenchmarkSchema = json.load(f)
    db_manager = DatabaseManager(benchmark_schema=schema_data)
    con = db_manager.create_or_load_db(read_only=False)

    wrote_once = False
    if workload_file == None:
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
            modified_benchmark_query = benchmark_query.replace("SELECT *",
                                                               "SELECT " + column_to_compute_norms_for + " as jc, *")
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

            result_path = f"{LpBoundPaths.RESULTS_DIR}/accuracy_acyclic/{benchmark}/true_lp_norms.csv"
            if not wrote_once:
                result.to_csv(result_path, index=False, mode="w", header=True)
                wrote_once = True
            else:
                result.to_csv(result_path, index=False, mode="a", header=False)


def compare_true_and_estimated_p_norms(benchmark="joblight", plot_loose_bounds=False):
    # loads the estimated and true norms and plots the overestimation_quotient = estimated_norm / true_norm

    filepath_true_norms = f"{LpBoundPaths.RESULTS_DIR}/accuracy_acyclic/{benchmark}/true_lp_norms.csv"
    filepath_estimated_norms = f"{LpBoundPaths.RESULTS_DIR}/accuracy_acyclic/{benchmark}/lpbound_{benchmark}_full_estimations.csv"
    true_norms_df = pd.read_csv(filepath_true_norms)
    estimated_norms_df = pd.read_csv(filepath_estimated_norms)

    true_norms_dict = true_norms_df.to_dict()
    estimated_norms_dict = estimated_norms_df.to_dict()

    p_values = list(range(1, 11 + 1))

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

            check_for_underestimation = True  # TODO some temporary thing as well
            if overestimation_quotient < 1 - 0.001 and check_for_underestimation:

                print("overestimation for p=" + str(p) + ":   " + str(overestimation_quotient))
                print("true:  ", true_norm)
                print("estimated: ", estimated_norm)
                print("loose estimate ", estimated_norm_looser_bounds)
                print("difference: ", diff)
                print("")
                if p == 1:
                    print(query_id, "<-------")
                    # assert False

    plt.figure()
    for query_id in overestimation_dict.keys():
        plt.scatter([str(p) for p in p_values], [overestimation_dict[query_id][p] for p in p_values], color="red", )
        # label="using multiple LPs")
        if plot_loose_bounds:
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
    if plot_loose_bounds:
        plt.boxplot(
            [[overestimation_dict_looser_bounds[query_id][p] for query_id in overestimation_dict_looser_bounds.keys()]
             for p in p_values], label="reusing og LP solution variables", positions=positions_B, widths=0.25,
            boxprops=dict(color="red"))

    plt.xticks(np.arange(1, 12), [str(p) for p in range(1, 12)])
    plt.yscale('log')
    plt.ylabel("overestimation quotient (log-scale)")
    plt.legend()
    plt.show()

    plt.figure()

    for i in row_numbers:
        plt.scatter([str(p) for p in p_values], [true_norms_dict["l" + str(p)][i] for p in p_values], color="red",
                    label="true norm")
        plt.scatter([str(p) for p in p_values], [estimated_norms_dict["l" + str(p)][i] for p in p_values],
                    color="blue", label="estimated norm")

    plt.xticks(np.arange(1, 12), [str(p) for p in range(1, 12)])
    plt.yscale('log')
    plt.ylabel("p norms (log-scale)")
    plt.legend()
    plt.show()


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


def estimate_query_with_subqueries(query: str, config):
    """estimates the cardinality of a query containing a subquery/CTE.
    1. In the main query SQL replace those temp table's names and attributes' names with those of the stub tables inserted into schema/database
    2. estimate p-norms of all subqueries/CTEs
    3. Inject statistics (p-norms) of the subqueries for those stub tables into estimating the main queries' cardinality"""
    # TODO do it for each CTE and stuff later on
    query, _, _ = rename_cte_to_stubs(query)
    p_norms, mapping_columns_subquery_to_main_query = _estimate_subquery(query, config)
    norms_to_inject = {}
    for col_sub_query, col_main_query in mapping_columns_subquery_to_main_query.items():
        available_p_norms = sorted(list(p_norms[col_sub_query].keys()))
        # Kind of can't generate l0 norm for subquery (yet)
        # For (single attribute) group by queries we know that the group by vars support size is equal to the l1 norm (=cardinality).
        # domain size statistics should be support size (which should also be the l0 norm).

        # use l0 here in case there is a better estimate later on.
        if 0 not in available_p_norms:
            l0 = p_norms[col_sub_query][1]
            p_norms_list = [l0] + [p_norms[col_sub_query][p] for p in available_p_norms]
        else:
            p_norms_list = [p_norms[col_sub_query][p] for p in available_p_norms]

        col_main_query = col_main_query[0].upper(), col_main_query[1].upper()
        norms_to_inject[col_main_query] = p_norms_list
    # remove the CTEs
    ast = parse_one(query)
    ast.args.pop("with", None)
    # removing aliases TODO needed?
    for alias_node in ast.expressions:
        alias_node.set("alias", "")
    main_query = ast.sql()
    # removing "AS" in the from clause
    main_query = main_query.replace(" as ", " ")
    main_query = main_query.replace(" AS ", " ")
    print(main_query)
    print(norms_to_inject)
    card_est, _ = estimate_p_norms(main_query, config, verbose=False, compute_p_norms=False,
                                   injected_norms=norms_to_inject)
    print(card_est)
    return card_est


def _estimate_subquery(query: str, config):
    """"""
    # TODO also need to insert CTEs' computed norms into other CTEs
    ast = parse_one(query)
    scope_root = build_scope(ast)
    for CTE in ast.find_all(exp.CTE):
        subquery = CTE.find(exp.Select).sql()  # TODO what about multiple nested queries or similar

        table_to_its_aliases = {}
        CTE_table_name = CTE.alias
        table_identifier = exp.to_identifier(CTE_table_name)

        table_to_its_aliases[CTE_table_name] = []
        for table in ast.find_all(exp.Table):
            if table.this == table_identifier:
                table_to_its_aliases[CTE_table_name].append(table.alias)

        # finding the columns we need norms for. Those are all columns used in other queries
        columns_to_compute_norms_for = []
        mapping_columns_subquery_to_main_query: dict[AliasColPair, AliasColPair] = {}
        for column in ast.find_all(exp.Column):
            if column.table in table_to_its_aliases[CTE_table_name]:
                src_scope: Scope = scope_root.sources[
                    column.table]  # TODO check something like "src_scope == CTE.scope"
                for res in src_scope.walk():
                    if isinstance(res, exp.Alias):
                        if res.alias == column.this.this:
                            og_table_name = res.this.table
                            og_attribute_name = res.this.this.this
                            # add the alias of the original table, i.e. as it is used inside the CTE where we compute the norms on
                            columns_to_compute_norms_for.append((og_table_name.upper(), og_attribute_name))

                            mapping_columns_subquery_to_main_query[(og_table_name.upper(), og_attribute_name)] = (
                                column.table.upper(), column.this.this)
        # removing duplicates TODO might be suboptimal with mapping
        columns_to_compute_norms_for = list(set(columns_to_compute_norms_for))
        # remove aliases from select clause
        ast_subquery = parse_one(subquery)
        select_node = ast_subquery.find(exp.Select)
        for alias_node in select_node.expressions:
            alias_node.set("alias", "")

        subquery = ast_subquery.sql()
        _, p_norms = estimate_p_norms(subquery, config, columns_to_compute_norms_for=columns_to_compute_norms_for)
        return p_norms, mapping_columns_subquery_to_main_query


def rename_cte_to_stubs(query: str):
    """"""
    # TODO probably need that scope function from the parser
    ast = parse_one(query)
    ast = qualify(ast, quote_identifiers=False)

    CTE_to_stub = {}
    cur_stub = 0
    CTE_alias_to_stub_column = {}
    # finding all CTE names and aliases and assigning them stub tables/columns. Conveniently for TPC all CTEs' attributes get aliases
    for CTE in ast.find_all(
            exp.CTE):  # TODO also need subqueries -> potentially problematic because those could be unnamed
        # TODO subqueries in general need more handling
        table_name = CTE.alias
        table_identifier = exp.to_identifier(table_name)
        stub_table_name = "stub_table_" + str(cur_stub)
        stub_table_identifier = exp.to_identifier(stub_table_name)
        CTE_to_stub[table_name] = stub_table_name
        cur_stub += 1

        # renaming the CTE
        CTE.set("alias", stub_table_identifier)  # TODO idk if needed

        # renaming all usages of the CTE
        for table_occurrence in ast.find_all(exp.Table):
            if table_occurrence.this == table_identifier:
                table_occurrence.set("this", stub_table_identifier)

        CTE_alias_to_stub_column[table_name] = {}
        cur_column_stub = 0
        all_aliases = list(CTE.find(exp.Select).find_all(
            exp.Alias))  # TODO what if there is a "SELECT *" in the subquery? -> seems unlikely/impossible with tpcds CTE's

        for attr_alias in all_aliases:
            given_alias = attr_alias.alias
            alias_identifier = exp.to_identifier(given_alias)
            # TODO should really make more clear what exactly is fetched by each call (.this/.alias/.this.this/etc.) in this function (all functions with sqlglot ast)

            stub_attribute_name = "stub_attribute_" + str(cur_column_stub)
            stub_identifier = exp.to_identifier(stub_attribute_name)

            CTE_alias_to_stub_column[table_name][given_alias] = stub_attribute_name
            cur_column_stub += 1

            # renaming the attribute alias
            attr_alias.set("alias", stub_identifier)
            # renaming all usages of the attribute
            for attribute_occurrence in ast.find_all(exp.Column):
                if attribute_occurrence.this == alias_identifier:
                    attribute_occurrence.this.set("this", stub_identifier)

    return ast.sql(), CTE_to_stub, CTE_alias_to_stub_column


if __name__ == "__main__":
    config = LpBoundConfig(
        benchmark_name="tpcds",
        num_mcvs=5000,
        num_buckets=128,
        p_max=10,
        enable_groupby=True,
    )

    estimate_query_with_subqueries(tpcds_q1, config)
    exit()
    with open(f"{LpBoundPaths.SCHEMAS_DIR}/tpcds_schema.json", "r") as f:
        schema_data = json.load(f)

    ast = parse_one(tpcds_q1)
    ast = qualify(ast)  # TODO fix schema not having the expected format (schema=schema_data)
    print(ast.sql())
    # print(repr(ast))

    for CTE in ast.find_all(exp.CTE):
        all_aliases = CTE.find(exp.Select).find_all(exp.Alias)
        print([x.sql() for x in all_aliases])
    exit()
    print(ast.find_all("Subquery"))  # all subqueries
    print(ast.find_all("Cte"))  # CTEs
    # run_regular_lpbound()
    # estimate_tpcds_q1()
    # exit()
    # TODO TPC benchmark doesn't use aliases unless the same table is used multiple times
    # Would need some added logic to get the benchmark "LPBound-ready"

    # enable once to build benchmarks
    rebuild_benchmarks = False
    if rebuild_benchmarks:
        build_benchmarks("joblight", groupby=True)
        # build_benchmarks("jobrange", groupby=True)
        build_benchmarks("tpcds", groupby=True)

    benchmarks_to_use = [
        "joblight_gby"]  # "joblight", "stats", "jobrange", "jobjoin", "tpcds"] # "joblight_gby", "jobrange_gby"

    for benchmark in benchmarks_to_use:
        if "gby" in benchmark:
            benchmark = benchmark.split("_")[0]  # jobrange_gby -> jobrange; joblight_gby -> joblight
            variant = "large"  # "small", "mixed", "large"
            workload_file = f"{LpBoundPaths.WORKLOADS_DIR}/{benchmark}_gby/{benchmark}_groupby_{variant}.sql"
            enable_groupby = True
        else:
            workload_file = None
            enable_groupby = None

        # build_benchmarks(benchmark, enable_groupby)
        # for non group by benchmarks still need to manually add columns_to_compute_norms_for
        if enable_groupby == False:
            columns_to_compute_norms_for = [("T", "production_year"), ("T", "kind_id")]
        else:
            columns_to_compute_norms_for = None

        verbose = False
        estimation_benchmarks(benchmark, verbose=verbose, workload_file=workload_file, groupby=enable_groupby,
                              columns_to_compute_norms_for=columns_to_compute_norms_for)

        with open(f"{LpBoundPaths.SCHEMAS_DIR}/{benchmark}_schema.json", "r") as f:
            schema_data: BenchmarkSchema = json.load(f)

        compute_outputs_true_lp_norms(benchmark, overwrite_columns_to_compute_norms_for=columns_to_compute_norms_for,
                                      workload_file=workload_file,
                                      schema_data=schema_data, )
        compare_true_and_estimated_p_norms(benchmark)

    # TODO compare against self join solution
