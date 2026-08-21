from duckdb import DuckDBPyConnection

from lpbound.acyclic.join_graph.join_graph import JoinGraph
from lpbound.acyclic.join_graph.vertex import Vertex
from lpbound.acyclic.stat_generator.sql_utils import ordered_non_dup_vars
from lpbound.utils.sql_execution import execute_fetchone_sql


def _produce_base_norms_sql(vertex: Vertex, join_column: str, prefix_value: int, max_p: int, is_groupby: bool) -> str:
    args = locals()
    # select which version of the _produce_base_norms_sql function to use
    method_to_use = "og"  # "og", "fixed", "pred_inspired"
    # TODO maybe rename the functions/differentiations to the way they fetch the norms, so like og/max/groupby_specifying
    if not is_groupby:
        method_to_use = "og"

    if method_to_use == "og":
        return _og_produce_base_norms_sql(**args)
    if method_to_use == "fixed":
        return _fixed_produce_base_norms_sql(**args)
    if method_to_use == "pred_inspired":
        return _pred_inspired_produce_base_norms_sql(**args)

    raise ValueError(f"Unknown method: {method_to_use}")


def _fixed_produce_base_norms_sql(vertex: Vertex, join_column: str, prefix_value: int, max_p: int,
                                  is_groupby: bool) -> str:
    """
    Generate SQL to get base norms for a join column.
    Returns the SQL string.
    """
    # TODO only works for the norms_groupy table for now
    assert is_groupby
    select_clauses = ["max(l0)", "max(l1)"] + [f"POWER(max(l{p}), 1.0/{p})" for p in range(2, max_p + 1)] + [
        "max(l_inf)"]

    select_clause_str = ", ".join(select_clauses)

    pred_value_id = f"pred_value_id >= {prefix_value}" if prefix_value != -1 else "1 = 1"

    norm_table_name = "norms" if not is_groupby else "norms_groupby"

    base_constraints = f""" WHERE relation_name = '{vertex.relation_name}' 
             AND join_var_name = '{join_column}'
             AND aggregator_name = 'NOPRED'
             AND {pred_value_id}"""

    pred_value_id = "pred_value_id == (" + f"""SELECT MIN(pred_value_id) FROM {norm_table_name}""" + base_constraints + ")"

    sql_statement = f"""-- base (prefix) norms for {vertex.relation_name}.{join_column}
                   SELECT {select_clause_str} FROM {norm_table_name} 
                   """ + base_constraints + f"""
                   AND {pred_value_id}
                    ;"""
    return sql_statement


def _og_produce_base_norms_sql(vertex: Vertex, join_column: str, prefix_value: int, max_p: int,
                               is_groupby: bool) -> str:
    """
    Generate SQL to get base norms for a join column.
    Returns the SQL string.
    """
    select_clauses = ["l0", "l1"] + [f"POWER(l{p}, 1.0/{p})" for p in range(2, max_p + 1)] + ["l_inf"]
    select_clause_str = ", ".join(select_clauses)

    pred_value_id = f"pred_value_id >= {prefix_value}" if prefix_value != -1 else "1 = 1"

    norm_table_name = "norms" if not is_groupby else "norms_groupby"

    return f"""-- base (prefix) norms for {vertex.relation_name}.{join_column}
             SELECT {select_clause_str} FROM {norm_table_name} 
             WHERE relation_name = '{vertex.relation_name}' 
             AND join_var_name = '{join_column}'
             AND aggregator_name = 'NOPRED'
             AND {pred_value_id}
             ORDER BY pred_value_id ASC
             LIMIT 1
             ;"""


def _pred_inspired_produce_base_norms_sql(vertex: Vertex, join_column: str, prefix_value: int, max_p: int,
                                          is_groupby: bool) -> str:
    """
    Generate SQL to get base norms for a join column.
    Returns the SQL string.
    """
    select_clauses = ["l0", "l1"] + [f"POWER(l{p}, 1.0/{p})" for p in range(2, max_p + 1)] + ["l_inf"]
    select_clause_str = ", ".join(select_clauses)

    pred_value_id = f"pred_value_id >= {prefix_value}" if prefix_value != -1 else "1 = 1"

    norm_table_name = "norms" if not is_groupby else "norms_groupby"

    groupby_sql = ""
    if is_groupby:
        if len(vertex.groupby_vars) > 0:  # not *
            # TODO that doesn't work because it only takes the one on this vertex and as there is only one per vertex it doesn't take all
            groupby_vars_str = "|".join(ordered_non_dup_vars(vertex.groupby_vars))
            groupby_sql = f"AND groupby_vars_name = '{groupby_vars_str}'"
        else:  # *
            groupby_sql = "AND groupby_vars_name = '*'"

    return f"""-- base (prefix) norms for {vertex.relation_name}.{join_column}
                 SELECT {select_clause_str} FROM {norm_table_name} 
                 WHERE relation_name = '{vertex.relation_name}' 
                 AND join_var_name = '{join_column}'
                 AND aggregator_name = 'NOPRED'
                 AND {pred_value_id}
                 {groupby_sql}
                 ORDER BY pred_value_id ASC
                 LIMIT 1
                 ;"""


def fetch_base_norms(
        con: DuckDBPyConnection, join_graph: JoinGraph, statistics: dict[tuple[str, str], list[float]], max_p: int,
        injected_norms: dict[tuple[str, str], list[float]] | None = None) -> dict[tuple[str, str], list[float]]:
    """
    Fetch base norms for all join columns.
    This function modifies the provided statistics dictionary and returns it.
    """
    for v in join_graph.vertices.values():
        for join_column in v.join_columns:

            # injecting precomputed norms instead of fetching
            if injected_norms and (v.alias, join_column) in injected_norms:
                statistics[(v.alias, join_column)] = injected_norms[(v.alias, join_column)]
                continue  # skipping the usual logic, as it doesn't work anymore with injected domain size

            pool_id = join_graph.join_pool_map[(v.alias, join_column)]
            prefix_value = join_graph.join_pool_domain_size[pool_id]

            sql = _produce_base_norms_sql(v, join_column, prefix_value, max_p, join_graph.is_groupby)
            # print(sql)
            norms = execute_fetchone_sql(con, sql)
            assert norms is not None and len(norms) > 0

            # Take the MIN of these norms and existing norms
            result_norms: list[float] = []
            pred_norms = statistics.get((v.alias, join_column), None)

            for i in range(len(norms)):
                if pred_norms is not None and i < len(pred_norms):
                    result_norms.append(min(norms[i], pred_norms[i]))
                else:
                    result_norms.append(norms[i])

            statistics[(v.alias, join_column)] = result_norms

    return statistics
