from asyncio import InvalidStateError

from duckdb import DuckDBPyConnection

from lpbound.acyclic.join_graph.join_graph import JoinGraph
from lpbound.acyclic.join_graph.vertex import Vertex
from lpbound.utils.sql_execution import execute_fetchone_sql
from lpbound.utils.types import DomainSizeStats, Stats
from lpbound.acyclic.stat_generator.sql_utils import ordered_non_dup_vars


def _produce_predicate_norms_conditions(vertex: Vertex, join_graph: JoinGraph) -> list[str]:
    """
    Generate SQL conditions for predicate norms.
    Returns a list of SQL condition strings.
    """
    predicate_conditions: list[str] = []

    # Handle equality predicates
    for predicate in vertex.equalities:
        if predicate.mcv_id is not None:
            predicate_conditions.append(
                f" (pk_relation_name IS NULL AND aggregator_name = 'MCV' AND pred_col_name = '{predicate.col_id}' AND pred_value_id = {predicate.mcv_id}) "
            )
        else:  # NON-MCV
            # TODO problem when there is no non-mcv stats to fall back to
            predicate_conditions.append(
                f" (pk_relation_name IS NULL AND aggregator_name = 'NONMCV' AND pred_col_name = '{predicate.col_id}') "
            )

    # Handle range predicates
    for predicate in vertex.inequalities:
        if predicate.range_id is not None:
            predicate_conditions.append(
                f" (pk_relation_name IS NULL AND aggregator_name = 'RANGE' AND pred_col_name = '{predicate.col_id}' AND pred_value_id = {predicate.range_id}) "
            )

    # Handle FKPK joins
    for pk_alias, fk, pk in vertex.pk_fk_info:
        pk_vertex: Vertex = join_graph.vertices[pk_alias]
        pk_relation: str = pk_vertex.relation_name

        for predicate in pk_vertex.equalities:
            if predicate.mcv_id is not None:
                predicate_conditions.append(
                    f" (pk_relation_name = '{pk_relation}' AND fk_join_var_name = '{fk}' AND pk_join_var_name = '{pk}' AND aggregator_name = 'MCV' AND pred_col_name = '{predicate.col_id}' AND pred_value_id = {predicate.mcv_id}) "
                )
            else:  # NON-MCV
                predicate_conditions.append(
                    f" (pk_relation_name = '{pk_relation}' AND fk_join_var_name = '{fk}' AND pk_join_var_name = '{pk}' AND aggregator_name = 'NONMCV' AND pred_col_name = '{predicate.col_id}') "
                )

        for predicate in pk_vertex.inequalities:
            if predicate.range_id is not None:
                predicate_conditions.append(
                    f" (pk_relation_name = '{pk_relation}' AND fk_join_var_name = '{fk}' AND pk_join_var_name = '{pk}' AND aggregator_name = 'RANGE' AND pred_col_name = '{predicate.col_id}' AND pred_value_id = {predicate.range_id}) "
                )

    return predicate_conditions


def _produce_predicate_norms_sql(vertex: Vertex, join_column: str, max_p: int, join_graph: JoinGraph,
                                 groupby_vars_name_to_use=None) -> str | None:
    """
    Generate SQL to fetch predicate norms for a vertex's join column.
    Returns the SQL string or None if there are no predicates.
    """
    predicate_conditions = _produce_predicate_norms_conditions(vertex, join_graph)

    select_clauses = (
            ["MIN(l0)", "MIN(l1)"] + [f"POWER(MIN(l{p}), 1.0/{p})" for p in range(2, max_p + 1)] + ["MIN(l_inf)"])
    select_clause_str = ", ".join(select_clauses)

    # handle groupby
    norm_table_name = "norms" if not join_graph.is_groupby else "norms_groupby"
    groupby_sql = ""
    if groupby_vars_name_to_use:
        groupby_sql = f"AND groupby_vars_name = '{groupby_vars_name_to_use}'"

    sql = None
    if len(predicate_conditions) > 0:
        predicate_conditions_str = " OR ".join(predicate_conditions)
        sql = f"""-- equality norms for {vertex.relation_name}.{join_column}
                SELECT {select_clause_str} FROM {norm_table_name} 
                WHERE relation_name = '{vertex.relation_name}'
                AND join_var_name = '{join_column}'
                {groupby_sql}
                AND ({predicate_conditions_str})
                ;"""
    return sql


def fetch_predicate_norms(
        con: DuckDBPyConnection, join_graph: JoinGraph, max_p: int,
        injected_norms: dict[tuple[str, str], list[float]] | None = None, condition_on_group_by_vars: bool = False,
        condition_on_single_gby_columns: bool = False) -> \
        dict[tuple[str, str, str], list[float]]:
    """
    Fetch predicate norms for all join columns.
    Returns a dictionary mapping (alias, column) to norm values.
    """
    statistics: Stats = {}
    for v in join_graph.vertices.values():
        for join_column in v.join_columns:
            # TODO code duplicate, maybe could move this up into the general stats fetching function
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

                sql = _produce_predicate_norms_sql(v, join_column, max_p, join_graph, groupby_vars_name_to_use)

                if sql is not None:
                    # there are predicates
                    if injected_norms and (v.alias, join_column) in injected_norms:
                        # overwriting with injected norms
                        statistics[(v.alias, join_column, "*")] = injected_norms[(v.alias, join_column)]
                        continue

                    norms = execute_fetchone_sql(con, sql)

                    assert norms is not None and len(norms) > 0 # TODO potential problem location: eq-predicates that filter for non existing values, but all values had fit into a MCV list so no non-MCV fallback exists.
                    assert all(norms)  # checks for each norm not None

                    # outside the SQL tables, column names are lower case
                    if groupby_vars_name_to_use is None:
                        groupby_vars_name_to_use = "*"
                    groupby_vars_name_to_use = groupby_vars_name_to_use.lower()

                    statistics[(v.alias, join_column, groupby_vars_name_to_use)] = norms
    return statistics


def _produce_no_pred_conditions(vertex: Vertex, join_graph: JoinGraph) -> str:
    """
    Generate SQL conditions for no predicates.
    Returns a SQL condition string.
    """

    return " (aggregator_name = 'NOPRED') "


def _produce_groupby_domain_sizes_sql(vertex: Vertex, join_graph: JoinGraph, groupby_vars_str: str) -> str:
    """
    Generate SQL to fetch predicate norms for a vertex's join column.
    Returns the SQL string or None if there are no predicates.
    """
    predicate_conditions = _produce_predicate_norms_conditions(vertex, join_graph)
    no_pred_condition = _produce_no_pred_conditions(vertex, join_graph)
    predicate_conditions_str = " OR ".join(predicate_conditions + [no_pred_condition])

    sql = f"""-- groupby domain sizes for {vertex.relation_name}
            SELECT MIN(domain_size)
            FROM groupby_domain_sizes
            WHERE relation_name = '{vertex.relation_name}'
            AND groupby_vars_name = '{groupby_vars_str}'
            AND ({predicate_conditions_str})
            ;"""
    return sql


def fetch_groupby_domain_sizes(con: DuckDBPyConnection, join_graph: JoinGraph,
                               condition_on_single_gby_columns: bool = False,
                               injected_norms: dict[tuple[str, str], list[float]] | None = None) -> DomainSizeStats:
    """
    Fetch groupby domain sizes for all vertices.
    Returns a dictionary mapping [alias] -> domain_size
    """
    statistics: DomainSizeStats = {}
    for v in join_graph.vertices.values():
        # TODO use differentiate here
        use_differentiation = True
        if condition_on_single_gby_columns and use_differentiation:
            all_groupby_vars_strs = v.groupby_vars
        else:
            combined_groupby_vars_str = "|".join(ordered_non_dup_vars(v.groupby_vars))
            all_groupby_vars_strs = [combined_groupby_vars_str]
        # TODO alternatively/additionally include the condition_on_gby in general? Though it doesn't make much sense to have domain_size_stats and then not condition on gby
        # TODO does conditioning on individual tables even make sense here? -> Probably should work because it also only limits individual columns' vars' entropies
        # TODO, do I really want to change all this here? (half-heartedly). Maybe my other changes allow to drop this function entirely?
        for groupby_vars_str in all_groupby_vars_strs:
            if len(v.groupby_vars) > 0:

                if injected_norms and (v.alias, groupby_vars_str) in injected_norms:
                    # overwriting with injected norms
                    statistics[(v.alias, groupby_vars_str)] = int(injected_norms[(v.alias, groupby_vars_str)][0])
                else:
                    # TODO should never reach here if there are injected norms for this table/vertex v (?)
                    if injected_norms and any([inj_alias == v.alias for (inj_alias, _) in injected_norms.keys()]):
                        raise InvalidStateError
                    sql = _produce_groupby_domain_sizes_sql(v, join_graph, groupby_vars_str)
                    # print(sql)
                    domain_size: int = execute_fetchone_sql(con, sql)[0]
                    statistics[(v.alias, groupby_vars_str)] = domain_size
    return statistics
