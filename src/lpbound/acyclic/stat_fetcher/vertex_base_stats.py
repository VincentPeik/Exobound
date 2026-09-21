from duckdb import DuckDBPyConnection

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
        injected_norms: dict[tuple[str, str], list[float]] | None = None, condition_on_group_by_vars: bool = False) -> \
        dict[tuple[str, str, str], list[float]]:
    """
    Fetch base norms for all join columns.
    This function modifies the provided statistics dictionary and returns it.
    """
    for v in join_graph.vertices.values():
        for join_column in v.join_columns:
            groupby_vars = v.groupby_vars if join_graph.is_groupby and len(v.groupby_vars) > 0 else ["*"]
            for groupby_column in groupby_vars:

                # injecting precomputed norms instead of fetching
                if injected_norms and (v.alias, join_column) in injected_norms:
                    statistics[(v.alias, join_column, "*")] = injected_norms[(v.alias, join_column)]
                    continue  # skipping the usual logic, as it doesn't work anymore with injected domain size

                pool_id = join_graph.join_pool_map[(v.alias, join_column)]
                prefix_value = join_graph.join_pool_domain_size[pool_id]

                use_single_gby_columns = False  # TODO make function argument

                if join_graph.is_groupby:
                    if len(v.groupby_vars) > 0 and condition_on_group_by_vars:  # not *
                        if use_single_gby_columns:
                            groupby_vars_name_to_use = groupby_column
                        else:
                            groupby_vars_name_to_use = "|".join(ordered_non_dup_vars(v.groupby_vars))
                    else:  # *
                        if condition_on_group_by_vars:
                            # No group by vars to condition on -> don't/can't fetch conditioned_on_gby_statistics
                            continue
                        else:
                            groupby_vars_name_to_use = "*"
                else:
                    groupby_vars_name_to_use = None

                sql = _produce_base_norms_sql(v, join_column, prefix_value, max_p, join_graph.is_groupby,
                                              groupby_vars_name_to_use)
                # print(sql)
                norms = execute_fetchone_sql(con, sql)
                assert norms is not None and len(norms) > 0
                assert any(norms) #  checks for each norm not None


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
