import re

from lpbound.solver.subquery_handling import estimate_query_with_subqueries
from lpbound.config.lpbound_config import LpBoundConfig

# from lpbound.solver.lp_solver import run_solver
from lpbound.acyclic.stat_fetcher.main import fetch_statistics_for_query
from lpbound.acyclic.stat_generator.main import create_lpbound_statistics
from lpbound.solver.main import run_solver
from lpbound.utils.types import AliasColPair


def _add_count_to_distinct(sql_query: str) -> str:
    # Regular expression to match SELECT DISTINCT(...) pattern
    pattern = r"SELECT\s+DISTINCT\s*\((.*?)\)"

    # Function to replace the matched pattern
    def replace_with_count(match: re.Match[str]) -> str:
        distinct_content = match.group(1)
        return f"SELECT COUNT(DISTINCT({distinct_content}))"

    # Use re.sub to replace the pattern in the SQL query
    modified_query = re.sub(pattern, replace_with_count, sql_query, flags=re.IGNORECASE)

    return modified_query


def estimate(
        input_query_sql: str,
        config: LpBoundConfig,
        dump_lp_program_file: str | None = None,
        verbose: bool = False,
        include_stats_conditioned_on_gby=True,
        condition_on_single_gby_columns: bool = False
) -> float:
    card_estimate, _ = estimate_p_norms(input_query_sql, config, dump_lp_program_file=dump_lp_program_file,
                                        verbose=verbose, compute_p_norms=False,
                                        include_stats_conditioned_on_gby=include_stats_conditioned_on_gby,
                                        condition_on_single_gby_columns=condition_on_single_gby_columns)
    return card_estimate


def estimate_p_norms(
        input_query_sql: str,
        config: LpBoundConfig,
        dump_lp_program_file: str | None = None,
        verbose: bool = False,
        compute_p_norms: bool = True,
        compute_p_norms_fast: bool = False,
        timer=None,
        columns_to_compute_norms_for: list[AliasColPair] | None = None,
        injected_norms: dict[tuple[str, str], list[float]] | None = None,
        include_stats_conditioned_on_gby=True,
        condition_on_single_gby_columns: bool = False
) -> tuple[float, dict[AliasColPair, dict[int, float]]]:
    # handle non-inner joins with a specific function
    # if contains_exotic_join(input_query_sql): # TODO would need to fix circular import for this...
    # print("Using exotic join estimator")
    # assert columns_to_compute_norms_for
    # cardinality_estimate, p_norms = estimate_exotic_query(input_query_sql, config,
    #                                                      columns_to_compute_norms_for=columns_to_compute_norms_for)
    # return cardinality_estimate, p_norms
    # handle CTEs with a specific function
    if "with" in input_query_sql.lower():
        if not compute_p_norms:
            columns_to_compute_norms_for = None
        # pass arguments to the subquery handling function
        dump_lp_folder = dump_lp_program_file.split(".")[0] if dump_lp_program_file else None
        cardinality_estimate, p_norms = estimate_query_with_subqueries(query=input_query_sql,
                                                                       config=config,
                                                                       dump_lp_folder=dump_lp_folder,
                                                                       verbose=verbose,
                                                                       compute_p_norms=compute_p_norms,
                                                                       include_stats_conditioned_on_gby=include_stats_conditioned_on_gby,
                                                                       columns_to_compute_norms_for=columns_to_compute_norms_for)
        return cardinality_estimate, p_norms

    columns_to_compute_norms_for_to_join_pool = {}

    statistics, domain_size_statistics, jg = fetch_statistics_for_query(input_query_sql, config,
                                                                        injected_norms=injected_norms,
                                                                        columns_to_compute_norms_for=columns_to_compute_norms_for,
                                                                        output_dict_columns_to_compute_norms_for_to_join_pool=columns_to_compute_norms_for_to_join_pool,
                                                                        include_stats_conditioned_on_gby=include_stats_conditioned_on_gby,
                                                                        condition_on_single_gby_columns=condition_on_single_gby_columns)

    method = "base"  # if jg.is_groupby else "berge" #TODO only use base for now
    estimation, p_norms = run_solver(
        jg,
        statistics,
        domain_size_statistics,
        method=method,
        demo_mode=False,
        dump_lp_program_file=dump_lp_program_file,
        verbose=verbose,
        compute_p_norms=compute_p_norms,
        compute_p_norms_fast=compute_p_norms_fast,
        timer=timer,
        columns_to_compute_norms_for_to_join_pool=columns_to_compute_norms_for_to_join_pool
    )

    return estimation, p_norms


def contains_exotic_join(
        input_query_sql: str,
):
    keywords = [" LEFT ", " RIGHT ", " FULL ", " EXISTS ", " IN "]
    return any(keyword in input_query_sql.upper() for keyword in keywords)


def build_lpbound_statistics(lpbound_config: LpBoundConfig) -> dict[str, float]:
    """Build LPBound statistics for the given benchmark."""

    times_dict = create_lpbound_statistics(lpbound_config)
    return times_dict
