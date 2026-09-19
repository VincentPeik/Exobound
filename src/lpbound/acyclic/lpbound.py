import re

from lpbound.solver import subquery_handling

from lpbound.config.lpbound_config import LpBoundConfig

# from lpbound.solver.lp_solver import run_solver
from lpbound.acyclic.stat_fetcher.main import fetch_statistics_for_query, fetch_statistics_for_query_conditioned_on_gby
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
) -> float:
    card_estimate, _ = estimate_p_norms(input_query_sql, config, dump_lp_program_file=dump_lp_program_file,
                                        verbose=verbose, compute_p_norms=False)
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
) -> tuple[float, dict[AliasColPair, dict[int, float]]]:

    # handle subqueries(CTEs)
    if "with" in input_query_sql.lower():
        # pass arguments to the subquery handling
        subquery_handling.estimate_query_with_subqueries(**(locals()))

    # handle groupby queries
    query_sql = input_query_sql
    if "*" in input_query_sql:  # convert the * to COUNT(*)
        if "COUNT(*)" not in input_query_sql and "count(*)" not in input_query_sql:
            query_sql = input_query_sql.replace("*", "COUNT(*)")
    else:
        assert "DISTINCT" in input_query_sql  # the query must have DISTINCT
    # is_groupby_query = "DISTINCT" in query_sql
    # if is_groupby_query:
    #     # replace the DISTINCT(...) with COUNT(DISTINCT(...))
    #     query_sql = _add_count_to_distinct(query_sql)

    columns_to_compute_norms_for_to_join_pool = {}

    statistics, domain_size_statistics, jg = fetch_statistics_for_query(query_sql, config,
                                                                        injected_norms=injected_norms,
                                                                        columns_to_compute_norms_for=columns_to_compute_norms_for,
                                                                        mapping_container=columns_to_compute_norms_for_to_join_pool)
    use_conditioned_on_gby_stats = True # TODO
    if use_conditioned_on_gby_stats:
        statistics_conditioned_on_group_by_columns = fetch_statistics_for_query_conditioned_on_gby(jg, config, injected_norms=injected_norms)
        for keys in statistics_conditioned_on_group_by_columns.keys():
            if keys in statistics:
                assert False
        statistics.update(statistics_conditioned_on_group_by_columns)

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


def build_lpbound_statistics(lpbound_config: LpBoundConfig) -> dict[str, float]:
    """Build LPBound statistics for the given benchmark."""

    times_dict = create_lpbound_statistics(lpbound_config)
    return times_dict
