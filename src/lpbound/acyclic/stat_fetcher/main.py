from duckdb import DuckDBPyConnection

from lpbound.config.lpbound_config import LpBoundConfig
from lpbound.duckdb_adapter.duckdb_manager import DatabaseManager
from lpbound.config.benchmark_schema import load_benchmark_schema, BenchmarkSchema

from lpbound.acyclic.join_graph.sql_parser import parse_sql_query_to_join_graph
from lpbound.acyclic.join_graph.join_graph import JoinGraph
from lpbound.acyclic.stat_fetcher.join_pool_statistics import compute_join_pool_domain_sizes
from lpbound.acyclic.stat_fetcher.jg_pred_stats import fetch_groupby_domain_sizes, fetch_predicate_norms
from lpbound.acyclic.stat_fetcher.vertex_base_stats import fetch_base_norms
from lpbound.acyclic.stat_fetcher.vertex_local_pred_stats import compute_predicate_ids

from lpbound.utils.types import DomainSizeStats, Stats, AliasColPair


def fetch_statistics_for_query(query: str, config: LpBoundConfig,
                               injected_norms: dict[tuple[str, str], list[float]] | None = None,
                               columns_to_compute_norms_for: list[AliasColPair] | None = None,
                               output_dict_columns_to_compute_norms_for_to_join_pool: dict[
                                                                                          AliasColPair, int] | None = None,
                               include_stats_conditioned_on_gby: bool = False,
                               condition_on_single_gby_columns: bool = False,
                               use_prefix_trick=True, reduce_prefix_size_by_one_block=False) -> tuple[
    Stats, DomainSizeStats, JoinGraph]:
    """
    Fetch statistics for a given query.
    """
    # handle groupby queries
    if "*" in query:  # convert the * to COUNT(*)
        if "COUNT(*)" not in query and "count(*)" not in query:
            query = query.replace("*", "COUNT(*)")
    else:
        assert "DISTINCT" in query  # the query must have DISTINCT
    # is_groupby_query = "DISTINCT" in query_sql
    # if is_groupby_query:
    #     # replace the DISTINCT(...) with COUNT(DISTINCT(...))
    #     query_sql = _add_count_to_distinct(query_sql)

    schema_data: BenchmarkSchema = load_benchmark_schema(config)
    con: DuckDBPyConnection = DatabaseManager(schema_data).create_or_load_db(read_only=True)

    jg = parse_sql_query_to_join_graph(query, schema_data)

    # TODO maybe remove/relocate/integrate later on
    # adding "fake" join columns for all columns to compute norms for. That way they get individual LP variables and specific statistics fetched for them
    if columns_to_compute_norms_for:
        for pair in columns_to_compute_norms_for:
            # needs upper case column names here
            alias = pair[0]
            column = pair[1].upper()
            var_to_compute_norms_for = (alias, column)

            if var_to_compute_norms_for in jg.join_pool_map:
                # already a join column -> reuse the join pool
                cur_pool_id = jg.join_pool_map[var_to_compute_norms_for]
                assert output_dict_columns_to_compute_norms_for_to_join_pool is not None
                output_dict_columns_to_compute_norms_for_to_join_pool[pair] = cur_pool_id
                continue

            new_fake_pool_id = max(jg.join_pool_map.values()) + 1
            jg.join_pool_map[var_to_compute_norms_for] = new_fake_pool_id
            jg.join_pool_alias_map[alias].append(new_fake_pool_id)
            jg.vertices[alias].join_columns.add(column)

            assert output_dict_columns_to_compute_norms_for_to_join_pool is not None
            output_dict_columns_to_compute_norms_for_to_join_pool[pair] = new_fake_pool_id

    # Use the standalone fetch_statistics function
    statistics = _fetch_statistics(con, jg, config.p_max, injected_norms, use_prefix_trick=use_prefix_trick,
                                   reduce_prefix_size_by_one_block=reduce_prefix_size_by_one_block)

    if include_stats_conditioned_on_gby and not injected_norms:
        # TODO if injected norms are present -> stub tables -> don't need/have these added statistics? TODO Though if there are other joined tables for those it still makes sense
        # Also injecting extra stats conditioned on individual group by columns or similar could be helpful, idk...
        statistics_conditioned_on_group_by_columns = _fetch_statistics(con, jg, config.p_max, injected_norms,
                                                                       condition_on_group_by_vars=True,
                                                                       condition_on_single_gby_columns=condition_on_single_gby_columns,
                                                                       use_prefix_trick=use_prefix_trick,
                                                                       reduce_prefix_size_by_one_block=reduce_prefix_size_by_one_block)
        statistics.update(statistics_conditioned_on_group_by_columns)

    domain_size_statistics: DomainSizeStats = {}
    # TODO maybe check is_groupby and include_stats_conditioned_on_gby
    if jg.is_groupby:  # and include_stats_conditioned_on_gby: # TODO test some more here
        domain_size_statistics = fetch_groupby_domain_sizes(con, jg, condition_on_single_gby_columns, injected_norms)

        manually_add_domain_sizes = False  # TODO currently disabled. This section needs to be double checked
        # TODO check if here is the best place, maybe move to the fetch_groupby_domain_sizes function
        # using l1 norm as an upper bound on domain_size
        if injected_norms and manually_add_domain_sizes:
            lowest_l1_per_table = {}
            for (table, column) in injected_norms.keys():
                if any([table_alias == table for (table_alias, _) in domain_size_statistics.keys()]):
                    l0_upper_bound = int(injected_norms[(table, column)][1])
                    if table in lowest_l1_per_table:
                        lowest_l1_per_table[table] = min(lowest_l1_per_table[table], l0_upper_bound)
                    else:
                        lowest_l1_per_table[table] = l0_upper_bound
                    # TODO also check if the min of l0s/l1s is the correct thing for domain size? Like it should for the groupby_column
                    # TODO double check here, too...
            for table, domain_size in lowest_l1_per_table.items():
                domain_size_statistics[
                    table, "*"] = domain_size  # TODO probably doesn't help much as it is just reinjecting l1?
                # TODO probably get different sets for each possible conditioning?

    # print("----> domain_size_statistics: ", domain_size_statistics)
    for key, value in statistics.items():
        # print(key, value)
        assert len(value) > 0

    return statistics, domain_size_statistics, jg


def _fetch_statistics(con: DuckDBPyConnection, join_graph: JoinGraph, max_p: int,
                      injected_norms: dict[tuple[str, str], list[float]] | None = None,
                      condition_on_group_by_vars: bool = False, condition_on_single_gby_columns: bool = False,
                      use_prefix_trick=True, reduce_prefix_size_by_one_block=False) -> dict[
    tuple[str, str, str], list[float]]:
    """
    Main function to fetch all statistics for a join graph.
    Returns a dictionary mapping (alias, column) to statistics.
    """
    # # Print all vertices for debugging
    # for v in join_graph.vertices.values():
    #     print(v)

    # 1. Compute MCV and range IDs for all vertices
    compute_predicate_ids(con, join_graph)

    # 2. Fetch predicate norms for each join column
    statistics: dict[tuple[str, str, str], list[float]] = fetch_predicate_norms(con, join_graph, max_p,
                                                                                # injected_norms, TODO idk if we need to inject them here...
                                                                                condition_on_group_by_vars=condition_on_group_by_vars,
                                                                                condition_on_single_gby_columns=condition_on_single_gby_columns)

    # 3. Compute join pool domain sizes
    compute_join_pool_domain_sizes(con, join_graph, statistics, injected_norms)

    # 4. Compute base norms
    statistics = fetch_base_norms(con, join_graph, statistics, max_p, injected_norms,
                                  condition_on_group_by_vars=condition_on_group_by_vars,
                                  condition_on_single_gby_columns=condition_on_single_gby_columns,
                                  use_prefix_trick=use_prefix_trick,
                                  reduce_prefix_size_by_one_block=reduce_prefix_size_by_one_block)
    # print(statistics)
    return statistics
