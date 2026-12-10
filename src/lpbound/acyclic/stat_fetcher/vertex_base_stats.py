from duckdb import DuckDBPyConnection
from lpbound.acyclic.stat_fetcher import join_pool_statistics

from lpbound.acyclic.join_graph.join_graph import JoinGraph
from lpbound.acyclic.join_graph.vertex import Vertex
from lpbound.acyclic.stat_generator.sql_utils import ordered_non_dup_vars
from lpbound.utils.sql_execution import execute_fetchone_sql


def _produce_base_norms_sql(vertex: Vertex, join_column: str, prefix_value: int, max_p: int, is_groupby: bool,
                            groupby_vars_name_to_use=None) -> str:
    select_clauses = (
            ["MIN(l0)", "MIN(l1)"] + [f"POWER(MIN(l{p}), 1.0/{p})" for p in range(2, max_p + 1)] + ["MIN(l_inf)"])
    select_clause_str = ", ".join(select_clauses)

    pred_value_id = f"pred_value_id >= {prefix_value}" if prefix_value != -1 else "1 = 1"

    norm_table_name = "norms" if not is_groupby else "norms_groupby"

    groupby_sql = ""
    if groupby_vars_name_to_use:
        groupby_sql = f"AND groupby_vars_name = '{groupby_vars_name_to_use}'"

    return f"""-- base (prefix) norms for {vertex.relation_name}.{join_column}
                 SELECT {select_clause_str} FROM {norm_table_name} 
                 WHERE relation_name = '{vertex.relation_name}' 
                 AND join_var_name = '{join_column}'
                 AND aggregator_name = 'NOPRED'
                 AND {pred_value_id}
                 {groupby_sql}
                 ;"""


def fetch_base_norms(
        con: DuckDBPyConnection, join_graph: JoinGraph, statistics: dict[tuple[str, str, str], list[float]], max_p: int,
        injected_norms: dict[tuple[str, str], list[float]] | None = None, condition_on_group_by_vars: bool = False,
        condition_on_single_gby_columns: bool = False, use_prefix_trick=True, reduce_prefix_size_by_one_block=False) -> \
        dict[tuple[str, str, str], list[float]]:
    """
    Fetch base norms for all join columns.
    This function modifies the provided statistics dictionary and returns it.
    """
    for v in join_graph.vertices.values():
        for join_column in v.join_columns:
            if join_graph.is_groupby:
                if len(v.groupby_vars) > 0 and condition_on_group_by_vars:  # not *
                    if condition_on_single_gby_columns:
                        groupby_column_sets = v.groupby_vars
                    else:
                        groupby_column_sets = ["|".join(ordered_non_dup_vars(v.groupby_vars))]
                else:  # *
                    if condition_on_group_by_vars:
                        # No group by vars to condition on -> don't/can't fetch conditioned_on_gby_statistics
                        continue
                    else:
                        groupby_column_sets = ["*"]
            else:
                groupby_column_sets = [None]
            for groupby_vars_name_to_use in groupby_column_sets:

                # injecting precomputed norms instead of fetching
                if injected_norms and (v.alias, join_column) in injected_norms:
                    statistics[(v.alias, join_column, "*")] = injected_norms[(v.alias, join_column)]
                    continue  # skipping the usual logic, as it doesn't work anymore with injected domain size

                pool_id = join_graph.join_pool_map[(v.alias, join_column)]
                if use_prefix_trick:
                    prefix_value = join_graph.join_pool_domain_size[pool_id]

                    if reduce_prefix_size_by_one_block:
                        # As the prefix lengths are multiples of 2, dividing the prefix size by 2 will put it into the next smallest block/size.
                        # the prefix interval borders should be like [4, 8[, i.e. the power of 2 is still included in the previous interval
                        # Problem with e.g. 5: it is in the block ]4,8], gets halved to 2.5,rounded down to 2
                        # and then it is in the block ]1,2] and skipped the block ]2,4].
                        # We add +1 to the old prefix_value to fix these rounding errors.
                        # If the number is even -> no difference in outcome. Upper bound is always even, so no out of bounds problem there
                        # If it is on the lower border it fixes the problem. # TODO reduce comment length drastically here...
                        prefix_value = (prefix_value + 1) // 2

                else:
                    # use the base table's domain size for the prefix trick, i.e. nothing gets cut == no trick used
                    sql = join_pool_statistics.produce_domain_size_sql(v, join_column, join_graph.is_groupby)
                    domain_size_base_table = execute_fetchone_sql(con, sql)
                    assert domain_size_base_table is not None and len(domain_size_base_table) > 0
                    l0 = domain_size_base_table[0]
                    prefix_value = l0

                sql = _produce_base_norms_sql(v, join_column, prefix_value, max_p, join_graph.is_groupby,
                                              groupby_vars_name_to_use)
                # print(sql)
                norms = execute_fetchone_sql(con, sql)
                assert norms is not None and len(norms) > 0
                assert all(norms)  # checks for each norm not None

                if groupby_vars_name_to_use is None:
                    groupby_vars_name_to_use = "*"
                # outside the SQL tables, column names are lower case
                groupby_vars_name_to_use = groupby_vars_name_to_use.lower()

                # Take the MIN of these norms and existing norms
                result_norms: list[float] = []
                pred_norms = statistics.get((v.alias, join_column, groupby_vars_name_to_use), None)

                for i in range(len(norms)):
                    if pred_norms is not None and i < len(pred_norms):
                        result_norms.append(min(norms[i], pred_norms[i]))
                    else:
                        result_norms.append(norms[i])

                statistics[(v.alias, join_column, groupby_vars_name_to_use)] = result_norms

    return statistics
