"""Estimating Join types other than inner joins"""
import json
import pprint
import traceback

import matplotlib
import numpy as np
import pandas as pd
import sqlglot
from _duckdb import NotImplementedException, BinderException, ParserException, InternalException, CatalogException
from matplotlib import pyplot as plt
from sqlglot import parse_one, exp
from sqlglot.optimizer.qualify import qualify
from tqdm import tqdm

from benchmarks.experiments import accuracy_acyclic
import lpbound.acyclic.lpbound as lpbound_solver
from lpbound.acyclic.stat_fetcher.main import fetch_statistics_for_query
from lpbound.config.benchmark_schema import BenchmarkSchema, load_benchmark_schema
from lpbound.config.lpbound_config import LpBoundConfig
from lpbound.config.paths import LpBoundPaths
from lpbound.duckdb_adapter.duckdb_manager import DatabaseManager
from lpbound.utils.types import AliasColPair, Stats

# TODO could also just skip every node with 1 child node
explain_nodes_to_skip = ['PROJECTION', 'AGGREGATE', 'ORDER_BY', 'LIMIT', 'FILTER', 'TOP_N']


def estimate_duckdb_explain_json(json_dict: dict, config: LpBoundConfig,
                                 columns_to_compute_norms_for: list[AliasColPair]) -> dict[
    AliasColPair, list[float]]:
    """parses an optimized duck_db explain plan in JSON data format ('json_dict').
     Handles multiple joins and returns the output p-norms for the 'columns_to_compute_norms_for' """
    cur_node = json_dict

    schema_data = load_benchmark_schema(config)
    # skipping projections, aggregates, etc.
    while len(cur_node['children']) == 1 and cur_node['name'] in explain_nodes_to_skip:
        cur_node = cur_node['children'][0]

    if cur_node['name'] == 'COMPARISON_JOIN':
        assert len(cur_node['children']) == 2
        join_type = cur_node['extra_info']['Join Type']
        left_child_node = cur_node['children'][0]
        right_child_node = cur_node['children'][1]

        left_join_column, right_join_column = _extract_join_columns(cur_node)

        norms_to_inject = {}
        left_map_stub_col_to_real_col_name = {}
        right_map_stub_col_to_real_col_name = {}
        if _subtree_contains_join(left_child_node):
            left_table, left_join_column, left_norms_to_inject, left_map_stub_col_to_real_col_name = handle_subtree_join(
                "0", left_join_column, left_child_node, schema_data, columns_to_compute_norms_for, config)
            norms_to_inject.update(left_norms_to_inject)
            left_predicate_str = ""
        else:
            left_table, left_predicate_str = _find_base_table_in_duckdb_explain(left_child_node)

        if _subtree_contains_join(right_child_node):
            right_table, right_join_column, right_norms_to_inject, right_map_stub_col_to_real_col_name = handle_subtree_join(
                "1", right_join_column, right_child_node, schema_data, columns_to_compute_norms_for, config)
            norms_to_inject.update(right_norms_to_inject)
            right_predicate_str = ""
        else:
            right_table, right_predicate_str = _find_base_table_in_duckdb_explain(right_child_node)

        # renaming stub names back to the original names
        total_map_stub_col_to_real_col_name = left_map_stub_col_to_real_col_name
        total_map_stub_col_to_real_col_name.update(right_map_stub_col_to_real_col_name)

        for (stub_table, stub_column), (real_table, real_column) in total_map_stub_col_to_real_col_name.items():
            real_entry = (real_table, real_column.lower())
            if real_entry in columns_to_compute_norms_for:
                columns_to_compute_norms_for.remove(real_entry)
                columns_to_compute_norms_for.append((stub_table, stub_column))

        p_norms = exotic_join_estimator(join_type, left_table, right_table, left_join_column, right_join_column,
                                        left_predicate_str, right_predicate_str, config, columns_to_compute_norms_for,
                                        norms_to_inject)

        # renaming the norms back to the original names using the provided mappings from the subtrees
        output_norms = {}
        for (table, column), norms in p_norms.items():
            if (table, column) in total_map_stub_col_to_real_col_name:
                og_key = total_map_stub_col_to_real_col_name[(table, column)]
            else:
                og_key = (table, column)
            output_norms[og_key] = norms
        return output_norms
    else:
        raise Exception("Unexpected duckdb explain json node:", cur_node['name'])
    # raise Exception("Did not find a COMPARISON_JOIN node") # TODO maybe some handling for queries without joins?


def handle_subtree_join(stub_id: str, join_column: str, cur_node, schema_data, columns_to_compute_norms_for, config):
    """"""
    source_table_of_join_column = _find_source_table_name_to_column(join_column, cur_node, schema_data)
    assert source_table_of_join_column is not None

    subtree_columns_to_compute_norms_for = columns_to_compute_norms_for + [
        (source_table_of_join_column.upper(), join_column)]

    # recursively estimate the subtree's norms:
    p_norms = estimate_duckdb_explain_json(cur_node, config, subtree_columns_to_compute_norms_for)
    assert p_norms
    # estimate_duckdb_explain_json() always takes in columns_to_compute_norms_for as original table/column names.
    # However, for estimating subqueries, we need to inject the norms for stub_table_0/1, because we treat the entire subtree as one CTE/subquery (called stub_table_0/1)
    # Similarly, we rename the columns to stub_attribute_0/1/2/...
    # We build a mapping from the stub names back to the real names that the estimate_duckdb...() function uses
    # to convert them back to original table/column names
    stub_table_name = "STUB_TABLE_" + stub_id
    attr_alias_id = 0
    output_join_column_name = None
    new_mapping_stub_col_to_real_col_name: dict[AliasColPair, AliasColPair] = {}

    norms_to_inject = {}
    for (source_table_of_column, real_column_name), norms in p_norms.items():

        stub_col_name = "STUB_ATTRIBUTE_" + str(attr_alias_id)
        attr_alias_id += 1

        if real_column_name.lower() == join_column:
            assert output_join_column_name is None
            output_join_column_name = stub_col_name
        new_mapping_stub_col_to_real_col_name[stub_table_name, stub_col_name] = (source_table_of_column,
                                                                                 real_column_name)
        norms_to_inject[stub_table_name, stub_col_name] = norms

    assert output_join_column_name is not None
    return stub_table_name, output_join_column_name, norms_to_inject, new_mapping_stub_col_to_real_col_name


def _extract_join_columns(cur_node) -> tuple[str, str]:
    left_child_node = cur_node['children'][0]
    right_child_node = cur_node['children'][1]

    join_condition: str = cur_node['extra_info']['Conditions']
    assert (not isinstance(join_condition, list) and
            not " and " in join_condition.lower()), "Not supporting multiple join predicates, rn"
    assert "=" in join_condition, "Only supporting equality join predicates"  # TODO also catch >= and <=
    # assert ">=" not in join_condition # TODO could be fine to not check, idk. probably doesn't come up much. Not in my recreated benchmarks at least
    # assert "<=" not in join_condition
    # fixing the join condition. It often contains numbers (column indices) on one side, e.g. "#0", instead of column names.
    # This references the i-th column from that side.Often/always(?) there are projections on those tables, and we can take the i-th column from there.
    join_condition = join_condition.strip()
    if join_condition[0] == '(' and join_condition[-1] == ')':
        join_condition = join_condition[1:-1]
    left_column, right_column = join_condition.split("=", maxsplit=1)
    left_column = left_column.strip()
    right_column = right_column.strip()

    if left_column[0] == '#':
        left_column_index = int(left_column[1:])
        left_column = _resolve_column_index(left_child_node, left_column_index)
    if right_column[0] == '#':
        right_column_index = int(right_column[1:])
        right_column = _resolve_column_index(right_child_node, right_column_index)

    return left_column, right_column


def _subtree_contains_join(json_dict):
    cur_node = json_dict
    while cur_node['name'] != 'COMPARISON_JOIN' and len(cur_node['children']) == 1:
        cur_node = cur_node['children'][0]

    if cur_node['name'] == 'COMPARISON_JOIN':
        return True
    else:
        return False  # TODO case where other node-type has more than 1 children


def _resolve_column_index(cur_node, column_index):
    """parse down the tree until a projection is found, then return the i-th column of the projection, where i is the column_index """
    while len(cur_node['children']) == 1 and cur_node['name'] in explain_nodes_to_skip:
        # extracting exposed columns
        if cur_node['name'] == 'PROJECTION':
            exposed_columns = cur_node['extra_info']['Expressions']
            # make sure the output is always a list (the JSON field could be list or string)
            if isinstance(exposed_columns, str):
                exposed_columns = [exposed_columns]
            return exposed_columns[column_index]
        cur_node = cur_node['children'][0]
    if cur_node['name'] == 'SEQ_SCAN':
        raise Exception("Did not find a projection to base the column_index-resolution off of")
    else:
        raise Exception("Unexpected duckdb explain json node:", cur_node['name'])


def _find_source_table_name_to_column(column_to_resolve, cur_node, schema_data) -> str | None:
    """finds the base table a column comes from. TODO: edge case where it could come from multiple tables
    returns: the base table name or None if not found"""
    while len(cur_node['children']) == 1 and cur_node['name'] in explain_nodes_to_skip:
        if cur_node['name'] == 'Projection':
            if column_to_resolve not in cur_node['extra_info']['Expressions']:
                # This subtree does not expose that column -> cannot have the (true) source table.
                return None

        cur_node = cur_node['children'][0]

    if cur_node['name'] == 'COMPARISON_JOIN' or cur_node['name'] == 'CROSS_PRODUCT':
        left_res = _find_source_table_name_to_column(column_to_resolve, cur_node['children'][0], schema_data)
        right_res = _find_source_table_name_to_column(column_to_resolve, cur_node['children'][1], schema_data)
        # TODO this function currently doesn't work for benchmarks like JOB(IMDB) with non-unique column names
        assert (left_res is None) ^ (right_res is None)  # XOR: exactly one result should be None
        if left_res is not None:
            return left_res
        else:
            return right_res

    if cur_node['name'] == 'SEQ_SCAN':
        base_table_name = cur_node['extra_info']['Table'].split(".")[-1]
        tables_columns = schema_data['relations'][base_table_name.upper()].keys()
        if column_to_resolve.upper() in tables_columns:
            return base_table_name
        else:
            return None

    raise Exception("Unexpected duckdb explain json node:", cur_node['name'])


def _find_base_table_in_duckdb_explain(json_dict):
    cur_node = json_dict

    found_filter = False
    filter_content: str | list[str] = ""

    # skipping projections, aggregates, etc., except for the first filter
    while len(cur_node['children']) == 1 and cur_node['name'] in explain_nodes_to_skip:

        if cur_node['name'] == 'FILTER' and not found_filter:
            filter_content = cur_node['extra_info']['Expressions']
            if "optional:" in filter_content:
                filter_content = ""
            else:
                found_filter = True
                # print("filterstr", filter_content)
                # print(repr(filter_content))
                # print("_")  # TODO test/debug some more...

        cur_node = cur_node['children'][0]

    # end of the while loop -> found a suitable node
    if cur_node['name'] == 'SEQ_SCAN':
        base_table_name = cur_node['extra_info']['Table'].split(".")[-1]
        if not found_filter and 'Filters' in cur_node['extra_info']:
            filter_content = cur_node['extra_info']['Filters']

        if isinstance(filter_content, list):
            filter_str = " AND ".join(filter_content)
        else:
            filter_str = filter_content

        if "optional:" in filter_str:
            filter_str = ""
        return base_table_name, filter_str
    else:
        raise Exception("Unexpected duckdb explain json node:", cur_node['name'])


def exotic_join_estimator(join_type, left_table, right_table, left_join_column, right_join_column,
                          left_table_predicate_str, right_table_predicate_str, config,
                          columns_to_compute_norms_for: list[AliasColPair], norms_to_inject) -> dict[
    AliasColPair, list[float]]:
    schema_path = f"{LpBoundPaths.SCHEMAS_DIR}/{config.benchmark_name}_schema.json"
    with open(schema_path, "r") as f:
        schema_data: BenchmarkSchema = json.load(f)

    join_condition = f"{left_table}.{left_join_column} = {right_table}.{right_join_column}"
    join_query = convert_explain_graph_parts_to_query(left_table, right_table, join_condition,
                                                      left_table_predicate_str, right_table_predicate_str, schema_data)

    # TODO later just use schema_data here already, but we still need to update the schema for the new queries...
    accuracy_acyclic.extract_vars_to_update_schema(join_query, schema_path)

    # reduce columns_to_compute_norms_for to just the columns in the current join, i.e. only from the left/right table
    cur_columns_to_compute_norms_for = columns_to_compute_norms_for.copy()
    for table, column in columns_to_compute_norms_for:
        if not table.upper() == left_table.upper() and not table.upper() == right_table.upper():
            cur_columns_to_compute_norms_for.remove((table, column))

    args = {"query": join_query, "left_table_alias": left_table.upper(), "right_table_alias": right_table.upper(),
            "columns_to_compute_norms_for": cur_columns_to_compute_norms_for, "config": config,
            "injected_norms": norms_to_inject}

    match join_type:
        case "SEMI":
            return left_semi_join_estimation(**args)
        case "RIGHT_SEMI":
            return right_semi_join_estimation(**args)
        case "ANTI":
            return anti_join_estimation(**args)
        case "RIGHT_ANTI":
            return right_anti_join_estimation(**args)
        case "INNER":
            # delegate back to the regular solver
            _, p_norms = lpbound_solver.estimate_p_norms(join_query, config,
                                                         columns_to_compute_norms_for=cur_columns_to_compute_norms_for,
                                                         injected_norms=norms_to_inject)
            # convert from the norms themselves being in dict form to list form
            # in this file, norms are always handled as lists (as they are also injected as lists) # TODO change it to that version everywhere maybe
            p_norms_list = {}
            for (table_alias, column), norms_dict in p_norms.items():
                p_norms_list[(table_alias, column.upper())] = [norms_dict[p] for p in sorted(norms_dict.keys())]
            return p_norms_list
            # TODO need to make sure that when injecting norms, both table_alias and column_name are in full UPPER case
        case "LEFT":
            args["left_join_column"] = left_join_column
            args["right_join_column"] = right_join_column
            return left_outer_join_estimation(**args)
        case "RIGHT":
            args["left_join_column"] = left_join_column
            args["right_join_column"] = right_join_column
            return right_outer_join_estimation(**args)
        case "FULL":
            args["left_join_column"] = left_join_column
            args["right_join_column"] = right_join_column
            return full_outer_join_estimation(**args)
        case _:
            raise ValueError(f"Unexpected join type {join_type}")


def convert_explain_graph_parts_to_query(left_table, right_table, join_condition,
                                         left_table_predicate_str, right_table_predicate_str,
                                         schema_data: BenchmarkSchema):
    """Aggregates the info from the explain graph into a simple SQL query with one join that then can be used by the
    fetch_stats function to build a join graph. """

    predicate_str = join_condition
    if left_table_predicate_str:
        predicate_str += " AND " + left_table_predicate_str
    if right_table_predicate_str:
        predicate_str += " AND " + right_table_predicate_str
    join_query = f"""
                        SELECT COUNT(*) 
                        FROM {left_table} , {right_table} 
                        WHERE {predicate_str}
    """

    # qualify everything here, as the lpbound framework expects aliases, etc.
    ast = parse_one(join_query)

    if schema_data is not None:
        relations_schema = schema_data["relations"]
    ast = qualify(ast, quote_identifiers=False, schema=relations_schema)
    join_query = ast.sql()
    return join_query


def create_exotic_query(left_table, right_table, join_condition,
                        left_table_predicate_str, right_table_predicate_str,
                        schema_data: BenchmarkSchema, join_type="SEMI", qualify_query=True, select_star=False):
    """Aggregates the info from the explain graph into a simple exotic SQL query (DuckDB dialect) with one non-inner join """
    if join_type == "RIGHT_SEMI":
        # DuckDB seems to only support left semi joins.
        # -> for right semi joins, flip the left and right side.
        left_join_column, right_join_column = join_condition.split("=", maxsplit=1)
        updated_join_condition = f"{right_join_column} = {left_join_column}"
        return create_exotic_query(left_table=right_table, right_table=left_table,
                                   join_condition=updated_join_condition,
                                   left_table_predicate_str=right_table_predicate_str,
                                   right_table_predicate_str=left_table_predicate_str, schema_data=schema_data,
                                   join_type="SEMI")
    predicate_parts = []
    if left_table_predicate_str:
        predicate_parts.append(left_table_predicate_str)
    if right_table_predicate_str:
        if join_type == "SEMI":
            # need to include right table's predicates in the join condition
            join_condition += " AND " + right_table_predicate_str
        else:
            predicate_parts.append(right_table_predicate_str)

    if predicate_parts:
        predicate_str = "WHERE " + " AND ".join(predicate_parts)
    else:
        predicate_str = ""

    # select clause will be used to extract the columsns_to_compute_norms for

    left_join_column = join_condition.upper().split("=")[0]
    left_join_column = left_join_column.strip()
    if select_star:
        select_clause = " * "  # TODO gets expanded as a list of each column by the qualify() function which isn't great either...
    else:
        select_clause = left_join_column + " AS jc "

    join_query = f"""
                    SELECT {select_clause}
                    FROM {left_table} JOIN {right_table} ON ({join_condition})
                    {predicate_str}"""

    if qualify_query:
        # qualify everything here, as the lpbound framework expects aliases, etc.
        ast = parse_one(join_query)

        if schema_data is not None:
            relations_schema = schema_data["relations"]
        ast = qualify(ast, expand_stars=False, quote_identifiers=False,
                      schema=relations_schema)  # TODO double check expand-stars =False doesn't break stuff
        join_query = ast.sql()

    # the sqlglot parser cannot handle "Semi join" as a join type -> qualify with inner join, then add the join type later
    join_type_str = join_type.replace("_", " ")
    join_query = join_query.replace("JOIN", f"{join_type_str} JOIN ")

    return join_query


def left_semi_join_estimation(query, left_table_alias, right_table_alias,
                              columns_to_compute_norms_for: list[AliasColPair], config, injected_norms):
    """Left Semi-join: just pass the statistics of the left table through with the prefix trick applied"""
    # fetch statistics applies the prefix trick automatically on joining tables -> need to give a query with a regular join
    mapping_container = {}  # Only need that container if we are actually running the solver.
    statistics, domain_size_statistics, jg = fetch_statistics_for_query(query, config,
                                                                        columns_to_compute_norms_for=columns_to_compute_norms_for,
                                                                        output_dict_columns_to_compute_norms_for_to_join_pool=mapping_container,
                                                                        injected_norms=injected_norms,
                                                                        use_prefix_trick=True)
    output_statistics = {}
    for _, column_to_compute in columns_to_compute_norms_for:
        for table_key, column_key, cond_key in statistics.keys():
            if table_key == left_table_alias and column_key == column_to_compute.upper():
                # dropping the cond key. Output p_norms (and p_norms to inject) are currently only AliasColPairs.
                # (TODO this could change if we also output (and then inject) p-norms conditioned on subsets of the columns)
                output_statistics[(table_key, column_key)] = statistics[(table_key, column_key, cond_key)]
                # TODO returning p_norms here as a list instead of p-norms as dict as p -> norm. Can maybe unify that a bit?
                # We want to use them for the inject_norms which use the list version, just as the regular Stats
                # TODO -> maybe convert the regular estimate_p_norms output to be the list version as well...

    return output_statistics


def right_semi_join_estimation(query, left_table_alias, right_table_alias,
                               columns_to_compute_norms_for: list[AliasColPair], config, injected_norms):
    # switching left and right sides and then estimate as a left semi-join
    return left_semi_join_estimation(query, left_table_alias=right_table_alias, right_table_alias=left_table_alias,
                                     columns_to_compute_norms_for=columns_to_compute_norms_for, config=config,
                                     injected_norms=injected_norms)


def anti_join_estimation(query, left_table_alias, right_table_alias,
                         columns_to_compute_norms_for: list[AliasColPair], config, injected_norms):
    """Anti-join: just pass the statistics of the left base table through (no prefix trick based on the other table)
    TODO: kind of equivalent to deleting the anti-join from the join graph entirely..."""
    mapping_container = {}
    statistics, domain_size_statistics, jg = fetch_statistics_for_query(query, config,
                                                                        columns_to_compute_norms_for=columns_to_compute_norms_for,
                                                                        output_dict_columns_to_compute_norms_for_to_join_pool=mapping_container,
                                                                        injected_norms=injected_norms,
                                                                        use_prefix_trick=False)
    output_statistics = {}
    for _, column_to_compute in columns_to_compute_norms_for:
        for table_key, column_key, cond_key in statistics.keys():
            if table_key == left_table_alias and column_key == column_to_compute:
                output_statistics[(table_key, column_key)] = statistics[(table_key, column_key, cond_key)]
    # TODO could also simply return "statistics" (the non matching key ones wouldn't be used, so doesn't matter that they are included).
    return output_statistics  # TODO do we also want to pass domain_size_statistics??


def right_anti_join_estimation(query, left_table_alias, right_table_alias,
                               columns_to_compute_norms_for: list[AliasColPair], config, injected_norms):
    # switching left and right sides and then estimate as a left anti-join
    return anti_join_estimation(query, left_table_alias=right_table_alias, right_table_alias=left_table_alias,
                                columns_to_compute_norms_for=columns_to_compute_norms_for, config=config,
                                injected_norms=injected_norms)


def left_outer_join_estimation(query, left_table_alias, right_table_alias,
                               columns_to_compute_norms_for: list[AliasColPair], config, injected_norms,
                               left_join_column, right_join_column):
    columns_to_compute_norms_for_to_join_pool = {}
    statistics, domain_size_statistics, jg = fetch_statistics_for_query(query, config,
                                                                        columns_to_compute_norms_for=columns_to_compute_norms_for,
                                                                        output_dict_columns_to_compute_norms_for_to_join_pool=columns_to_compute_norms_for_to_join_pool,
                                                                        injected_norms=injected_norms,
                                                                        use_prefix_trick=True)

    statistics_no_prefix_trick, _, _ = fetch_statistics_for_query(query, config,
                                                                  columns_to_compute_norms_for=columns_to_compute_norms_for,
                                                                  output_dict_columns_to_compute_norms_for_to_join_pool={},
                                                                  injected_norms=injected_norms, use_prefix_trick=False)
    # TODO use domain_size stats later on?
    statistics_smaller_prefix_trick, _, _ = fetch_statistics_for_query(query, config,
                                                                       columns_to_compute_norms_for=columns_to_compute_norms_for,
                                                                       output_dict_columns_to_compute_norms_for_to_join_pool={},
                                                                       injected_norms=injected_norms,
                                                                       use_prefix_trick=True,
                                                                       reduce_prefix_size_by_one_block=True)

    _, inner_join_p_norms = lpbound_solver.run_solver(jg, statistics, domain_size_statistics, "base",
                                                      compute_p_norms=True,
                                                      columns_to_compute_norms_for_to_join_pool=columns_to_compute_norms_for_to_join_pool)
    left_table_is_CTE = "STUB_TABLE" in left_table_alias
    right_table_is_CTE = "STUB_TABLE" in right_table_alias
    if left_table_is_CTE or right_table_is_CTE:
        # using the base table as the left_over_norms, as we cannot apply a prefix trick to distinguish between inner and outer part.
        left_over_p_norms = {}
        for (table_key, column_key, cond_key), p_norms in statistics_no_prefix_trick.items():
            left_over_p_norms[(table_key, column_key)] = p_norms
    else:
        left_over_p_norms = calculate_left_over_norms(statistics_smaller_prefix_trick, statistics_no_prefix_trick)

    # the inner join estimation outputs the minimum l0 between left and right side. However, for a left outer join no degrees are cut
    # so the l0 norm stays the same... This wouldn't be a problem if the prefix trick would get an exact l0 norm, but it is just an approximation
    l0_left_side = statistics[(left_table_alias, left_join_column.upper(), "*")][0]
    left_key = (left_table_alias, left_join_column)
    # overwriting the computed l0 norms with the prefix trimmed l0 norm
    if left_key in inner_join_p_norms:  # TODO a better/similar check would be that the key is similar to the columns_to_compute_norms_for
        # TODO Could skip this part now as the problem got solved via using a smaller prefix. However, this way it should be a better bound.
        inner_join_p_norms[left_key][0] = l0_left_side

    output_statistics = {}
    for table_to_compute_for, column_to_compute in columns_to_compute_norms_for:
        new_col_key = column_to_compute.upper()

        for table_key, column_key in inner_join_p_norms.keys():
            if table_key == table_to_compute_for and column_key.upper() == column_to_compute.upper():
                cur_inner_norms_dict = inner_join_p_norms[(table_key, column_key)]
                cur_outer_norms_list = left_over_p_norms[(table_key, new_col_key)]

                cond_keys = [cond_key for (table, column, cond_key) in statistics_no_prefix_trick.keys() if
                             table == table_key and column == new_col_key]
                assert len(cond_keys) == 1
                cond_key = cond_keys[0]
                cur_base_table_norms_list = statistics_no_prefix_trick[(table_key, new_col_key, cond_key)]

                if column_to_compute == right_join_column or column_to_compute == left_join_column:
                    # need to add the inner norms and the norms of the remaining tuples
                    # TODO need to do some fallback stuff if we want it for the right join column -> maybe just replace it with the left join column early on?
                    summed_norms_list = [cur_inner_norms_dict[p] + cur_outer_norms_list[p] for p in
                                         range(len(cur_inner_norms_dict))]
                    output_statistics[(table_key, new_col_key)] = summed_norms_list
                elif table_to_compute_for == right_table_alias:
                    # return only the results of the inner norms, as null values don't propagate
                    output_statistics[(table_key, new_col_key)] = [cur_inner_norms_dict[p] for p in
                                                                   range(len(cur_inner_norms_dict))]
                else:
                    # left table, but not a join column -> don't have prefix trick information -> add inner join + base table.
                    summed_norms_list = [cur_inner_norms_dict[p] + cur_base_table_norms_list[p] for p in
                                         range(len(cur_inner_norms_dict))]
                    output_statistics[(table_key, new_col_key)] = summed_norms_list
                # TODO we could at least overwrite the l1 to always match? -> wanting to get the cardinality would otherwise differ based on the column used
                # TODO in particular if it were a non-joining column of the right side...

    return output_statistics


def right_outer_join_estimation(query, left_table_alias, right_table_alias,
                                columns_to_compute_norms_for: list[AliasColPair], config, injected_norms,
                                left_join_column,
                                right_join_column):
    # switching left and right sides and then estimate as a left outer join
    return left_outer_join_estimation(query, left_table_alias=right_table_alias, right_table_alias=left_table_alias,
                                      columns_to_compute_norms_for=columns_to_compute_norms_for, config=config,
                                      injected_norms=injected_norms, left_join_column=right_join_column,
                                      right_join_column=left_join_column)


def full_outer_join_estimation(query, left_table_alias, right_table_alias,
                               columns_to_compute_norms_for: list[AliasColPair], config, injected_norms,
                               left_join_column, right_join_column):
    fetch_res = fetch_statistics_for_query(query, config, columns_to_compute_norms_for=columns_to_compute_norms_for,
                                           output_dict_columns_to_compute_norms_for_to_join_pool={},
                                           injected_norms=injected_norms, use_prefix_trick=False)
    statistics_no_prefix_trick, domain_size_statistics_no_prefix_trick, _ = fetch_res
    # find out which join side has the larger l0. Full outer worst case is equivalent to a left (right) outer join when
    # the left (right) side has more degrees.
    left_join_column = left_join_column.upper()  # using them to access output statistics which have everything in upper case
    right_join_column = right_join_column.upper()
    l0_left_side = statistics_no_prefix_trick[(left_table_alias, left_join_column, "*")][0]
    l0_right_side = statistics_no_prefix_trick[(right_table_alias, right_join_column, "*")][0]
    if l0_left_side > l0_right_side:
        output_statistics = left_outer_join_estimation(query, left_table_alias, right_table_alias,
                                                       columns_to_compute_norms_for,
                                                       config, injected_norms, left_join_column, right_join_column)
        min_l0 = l0_right_side
    else:
        output_statistics = right_outer_join_estimation(query, left_table_alias, right_table_alias,
                                                        columns_to_compute_norms_for,
                                                        config, injected_norms, left_join_column, right_join_column)
        min_l0 = l0_left_side

    # Updating the norms of the join columns. We add the l0 again as individual degrees of 1 to account for them being in the outer part...
    # The highest l0 norm for the join column gets produced when no values join. Then the l0 is l0_left + l0_right
    left_key = (left_table_alias, left_join_column)
    right_key = (right_table_alias, right_join_column)

    for join_col_key in [left_key, right_key]:
        if join_col_key in output_statistics:  # TODO a better/similar check would be that the key is similar to the columns_to_compute_norms_for
            output_statistics[join_col_key][0] = l0_left_side + l0_right_side
            # this even applies to all degrees, just with less impact -> add the l0 everywhere
            for p in range(1, len(output_statistics[join_col_key]) - 1):
                cur_norm = output_statistics[join_col_key][p]
                sum_of_powers = cur_norm ** p
                sum_of_powers += min_l0
                output_statistics[join_col_key][p] = sum_of_powers ** (1 / p)
            output_statistics[join_col_key][0] += min_l0

    # TODO check if/how we can update outputs for non-joining columns as well... maybe add the l0 for the join column there as well?

    return output_statistics


def calculate_left_over_norms(statistics_after_prefix_trick: Stats, statistics_before_prefix_trick: Stats):
    """calculates the norms of the tuples matched wih null values by outer joins. This is based on what is cut by the prefix trick"""
    output_norms = {}
    for (table_key, column_key, cond_key), p_norms in statistics_after_prefix_trick.items():
        output_cur_col_p_norms = []
        p_norms_before_trick = statistics_before_prefix_trick[(table_key, column_key, cond_key)]
        p_norms_after_trick = statistics_after_prefix_trick[(table_key, column_key, cond_key)]
        for p in range(len(p_norms)):
            if p == 0 or p == 1:
                output_norm = p_norms_before_trick[p] - p_norms_after_trick[p]
            elif p < len(p_norms) - 1:
                # not l_inf norm TODO: ideally get info whether l_inf exists from config?
                # output_norm ^ p = norm_before_trick ^ p - norm_after_trick ^p
                # -> take the p-th root on both sides to get output_norm
                output_norm = ((p_norms_before_trick[p] ** p) - (p_norms_after_trick[p] ** p)) ** (1 / p)

            else:
                # l_inf. can't compute that via the above formula -> take the largest p's norm as an overestimate
                output_norm = output_cur_col_p_norms[len(p_norms) - 2]

            output_cur_col_p_norms.append(output_norm)

        output_norms[(table_key, column_key)] = output_cur_col_p_norms

    return output_norms


sql_storm_semi_query_in = """SELECT ws_ship_mode_sk AS jc
                             FROM web_sales
                             -- WHERE ws_sold_date_sk BETWEEN 2450000 AND 2450500 --# no entries in that range. lowest is 2450816 (on SF=10)
                             WHERE -- ws_sold_date_sk BETWEEN 2450000 AND 2450817
                                   -- AND
                                   ws_ship_mode_sk IN
                                       -- (SELECT sm_ship_mode_sk FROM ship_mode WHERE sm_type = 'Standard') -- no sm_type 'Standard' either. Could e.g. be 'EXPRESS'
                                   (SELECT sm_ship_mode_sk FROM ship_mode WHERE sm_type = 'EXPRESS')"""

sql_storm_semi_query_in_extra_join = """SELECT --COUNT(*)                AS total_sales,
                                               --SUM(ws_ext_sales_price) AS total_revenue,
                                               --AVG(ws_quantity)        AS avg_quantity_per_sale
                                               ws_ship_mode_sk AS jc
                                        FROM web_sales,
                                             item
                                        -- WHERE ws_sold_date_sk BETWEEN 2450000 AND 2450500 --# no entries in that range. lowest is 2450816 (on SF=10)
                                        WHERE                      -- ws_sold_date_sk BETWEEN 2450000 AND 2450817
                                            ws_item_sk = i_item_sk --# new artificial join introduced

                                          AND ws_ship_mode_sk IN
                                            -- (SELECT sm_ship_mode_sk FROM ship_mode WHERE sm_type = 'Standard') -- no sm_type 'Standard' either. Could e.g. be 'EXPRESS'
                                              (SELECT sm_ship_mode_sk FROM ship_mode WHERE sm_type = 'EXPRESS')"""
"""                                     -- GROUP BY ws_ship_mode_sk
                                        -- ORDER BY total_revenue DESC 
                                        --;"""
sql_storm_semi_query_in_extra_join_non_pk_fk = """SELECT ws_ship_mode_sk AS jc
                                                  FROM web_sales,
                                                       catalog_returns
                                                  WHERE cr_item_sk = ws_item_sk --# new artificial join introduced. This time both FKs

                                                    AND ws_ship_mode_sk IN
                                                        (SELECT sm_ship_mode_sk FROM ship_mode WHERE sm_type = 'EXPRESS')"""

sql_storm_semi_query_exists = """SELECT COUNT(*)                AS total_sales,
                                        SUM(ws_ext_sales_price) AS total_revenue,
                                        AVG(ws_quantity)        AS avg_quantity_per_sale
                                 FROM web_sales
                                 -- WHERE ws_sold_date_sk BETWEEN 2450000 AND 2450500 --# no entries in that range. lowest is 2450816 (on SF=10)
                                 WHERE -- ws_sold_date_sk BETWEEN 2450000 AND 2450817
                                       -- AND
                                       -- ws_ship_mode_sk IN
                                       -- (SELECT sm_ship_mode_sk FROM ship_mode WHERE sm_type = 'Standard') -- no sm_type 'Standard' either. Could e.g. be 'EXPRESS'
                                       -- (SELECT sm_ship_mode_sk FROM ship_mode WHERE sm_type = 'EXPRESS')
                                       EXISTS(select *
                                              FROM ship_mode
                                              WHERE sm_type = 'EXPRESS'
                                                and ws_ship_mode_sk = sm_ship_mode_sk)
                                 GROUP BY ws_ship_mode_sk
                                 ORDER BY total_revenue DESC;"""
sql_storm_semi_query_explicit_semi_kw = """SELECT ws_ship_mode_sk AS jc
                                           FROM web_sales SEMI
                                                    JOIN ship_mode
                                                         ON (ws_ship_mode_sk = sm_ship_mode_sk and sm_type = 'EXPRESS')
                                        """

sql_storm_left_query = """SELECT web_sales.ws_item_sk AS jc
                          FROM web_sales AS web_sales
                                   LEFT JOIN web_returns AS web_returns
                                             ON (web_sales.ws_item_sk = web_returns.wr_item_sk)"""

tpcds_q16 = """-- TPC-DS Query 16
select count(distinct cs_order_number) as "order count"
--, sum(cs_ext_ship_cost)           as "total shipping cost"
--, sum(cs_net_profit)              as "total net profit"
from catalog_sales cs1
   , date_dim
   , customer_address
   , call_center
where d_date between '2002-2-01' and
    -- (cast('2002-2-01' as date) + interval '60 days')
    '2002-4-02' -- replaced with literal
  and cs1.cs_ship_date_sk = d_date_sk
  and cs1.cs_ship_addr_sk = ca_address_sk
  and ca_state = 'WA'
  and cs1.cs_call_center_sk = cc_call_center_sk
  --and cc_county in ('Ziebach County', 'Walker County', 'Williamson County', 'Walker County',
  --                  'Ziebach County'
  and (cc_county = 'Ziebach County' or cc_county = 'Walker County' or cc_county = 'Williamson County' or
       cc_county = 'Walker County')

  and exists(select *
             from catalog_sales cs2
             where cs1.cs_order_number = cs2.cs_order_number
               and cs1.cs_warehouse_sk <> cs2.cs_warehouse_sk)
  and not exists(select *
                 from catalog_returns cr1
                 where cs1.cs_order_number = cr1.cr_order_number)
  --and cs1.cs_order_number not in (select cr1.cr_order_number --# alternative with a simple anti-join with the 'IN' formulation for now, as the other produces a DELIM join (?)
  --                                from catalog_returns cr1)
--order by count(distinct cs_order_number)
    limit 100;"""


def extract_special_join_queries_from_explain_tree(cur_node, schema_data, join_type="SEMI", depth=1) -> list[
    tuple[str, list[str], str]]:
    """finds all such joins that build leaves of the tree. I.e. joins of that type that operate only on base tables.
    :returns a list of all SQL statements representing those joins
    the join_order field is filled with [top join, bottom join] (if depth is 2)"""
    # skipping projections, aggregates, etc.
    while len(cur_node['children']) == 1 and cur_node['name'] in explain_nodes_to_skip:
        cur_node = cur_node['children'][0]

    if cur_node['name'] == 'COMPARISON_JOIN' or cur_node['name'] == 'CROSS_PRODUCT':
        assert len(cur_node['children']) == 2
        if cur_node['name'] == 'CROSS_PRODUCT':
            cur_join_type = "CROSS_PRODUCT"  # doesn't get handled as a join, more to keep iterating through the tree
        else:
            cur_join_type = cur_node['extra_info']['Join Type']
        left_child_node = cur_node['children'][0]
        right_child_node = cur_node['children'][1]
        left_result: list[tuple[str, list[str], str]] = []
        right_result: list[tuple[str, list[str], str]] = []
        if _subtree_contains_join(left_child_node):
            try:
                left_result = extract_special_join_queries_from_explain_tree(left_child_node, schema_data, join_type,
                                                                             depth=depth)
            except Exception as e:
                # if the subtree cannot be parsed, just skip it and continue with the other subtree
                print("exception occurred, dropping subtree")
                print(e, type(e))
                left_result = []
        if _subtree_contains_join(right_child_node):
            try:
                right_result = extract_special_join_queries_from_explain_tree(right_child_node, schema_data, join_type,
                                                                              depth=depth)
            except Exception as e:
                print("exception occurred, dropping subtree")
                print(e, type(e))
                right_result = []

        if cur_join_type == "CROSS_PRODUCT":
            return left_result + right_result
        if depth > 1:
            left = False
            right = False
            if left_result and not right_result and len(left_result) == 1:
                prev_res = left_result[0]
                if isinstance(prev_res, tuple):  # TODO more robust handling
                    prev_res: tuple[str, list[str], str] = prev_res
                    base_query, prev_join_types, pk_fk_status = prev_res
                else:
                    base_query = prev_res
                    prev_join_types = []
                    pk_fk_status = ""
                left = True
            elif right_result and not left_result and len(right_result) == 1:
                prev_res = right_result[0]
                if isinstance(prev_res, tuple):  # TODO more robust handling
                    prev_res: tuple[str, list[str], str] = prev_res
                    base_query, prev_join_types, pk_fk_status = prev_res
                else:
                    base_query = prev_res
                    prev_join_types = []
                    pk_fk_status = ""
                right = True
            else:
                base_query = None
                prev_join_types = []
                pk_fk_status = ""

            if base_query and (cur_join_type == join_type or join_type == "ANY"):
                if "WITH" in base_query:
                    return [(base_query, prev_join_types, pk_fk_status)]

                left_join_column, right_join_column = _extract_join_columns(cur_node)
                if left:
                    left_table = "STUB_TABLE_0"
                    left_predicate_str = ""
                    right_table, right_predicate_str = _find_base_table_in_duckdb_explain(right_child_node)
                else:
                    assert right
                    right_table = "STUB_TABLE_0"
                    right_predicate_str = ""
                    left_table, left_predicate_str = _find_base_table_in_duckdb_explain(left_child_node)

                # TODO also need to include aliases for the case where the left and right side are the same base table, but different versions (?)
                # TODO also for the case where there are actual aliases involved
                join_condition = f"{left_table}.{left_join_column} = {right_table}.{right_join_column}"

                join_sql = create_exotic_query(left_table, right_table, join_condition, left_predicate_str,
                                               right_predicate_str, schema_data, cur_join_type, qualify_query=False,
                                               select_star=False)
                join_sql = " ".join(join_sql.split())
                combined_query = f"WITH STUB_TABLE_0 AS ({base_query}) {join_sql}"  # TODO qualify this
                # TODO make it a select count(*) query
                # TODO subquery needs to select all columns (though maybe not really...?)
                # TODO track join types and pass it up/track to add to jsonl file as tag or similar...
                left_is_FK = check_FK(left_table, left_join_column)
                right_is_FK = check_FK(right_table, right_join_column)
                if left_is_FK and right_is_FK:
                    pk_fk_status = "FK-FK"
                elif pk_fk_status == "":
                    pk_fk_status = "PK-FK"
                else:
                    # keep old status
                    pass
                    # pk_fk_status = pk_fk_status
                return [(combined_query, [cur_join_type] + prev_join_types, pk_fk_status)]

        combined_result = left_result + right_result

        if combined_result:
            return combined_result
        elif cur_join_type == join_type or join_type == "ANY":
            # subtree searches didn't find any more joins -> probably a leaf join TODO could also be that the subtree wasn't parsable/supported...
            left_join_column, right_join_column = _extract_join_columns(cur_node)
            left_table, left_predicate_str = _find_base_table_in_duckdb_explain(left_child_node)
            right_table, right_predicate_str = _find_base_table_in_duckdb_explain(right_child_node)
            # TODO also need to include aliases for the case where the left and right side are the same base table, but different versions (?)
            # TODO also for the case where there are actual aliases involved
            join_condition = f"{left_table}.{left_join_column} = {right_table}.{right_join_column}"

            select_star = True if depth > 1 else False
            join_sql = create_exotic_query(left_table, right_table, join_condition, left_predicate_str,
                                           right_predicate_str, schema_data, cur_join_type, select_star=select_star)
            join_sql = " ".join(join_sql.split())

            left_is_FK = check_FK(left_table, left_join_column)
            right_is_FK = check_FK(right_table, right_join_column)
            if left_is_FK and right_is_FK:
                pk_fk_status = "FK-FK"
            else:
                pk_fk_status = "PK-FK"

            return [(join_sql, [cur_join_type], pk_fk_status)]
        else:
            return []

    return []


def check_FK(table_name, column_name, path_to_PK_FK_schema=None):
    if path_to_PK_FK_schema is None:
        path_to_PK_FK_schema = f"{LpBoundPaths.SCHEMAS_DIR}/tpcds-PK-FK-schema.json"
    with open(path_to_PK_FK_schema) as fd:
        schema_dict = json.load(fd)

    for table_dict in schema_dict["tables"]:
        if table_dict["name"].lower() != table_name.lower():
            continue
        if "column" in table_dict["primary key"] and table_dict["primary key"]["column"].lower() == column_name.lower():
            return False  # is a primary key
        elif "foreign keys" in table_dict:
            for foreign_key_dict in table_dict["foreign keys"]:
                if ("column" in foreign_key_dict and foreign_key_dict["column"].lower() == column_name.lower()) or (
                        "columns" in foreign_key_dict and column_name.lower() in foreign_key_dict["columns"]):
                    # its called "columns" if there is more than one column forming a FK -> kind of still means it is not a PK
                    # print("declared foreign key")
                    return True  # FK

    # TODO case of neither?
    # assert False, "column could neither be identified as primary key nor foreign key"
    # print("not declared as PK or FK")
    return True  # -> Fallback to FK should be fine. FK is likely closer to undeclared key. PKs should always be declared


joblight_q1 = """SELECT *
                 FROM movie_companies AS mc,
                      title AS t,
                      movie_info_idx AS mi_idx
                 WHERE t.id = mc.movie_id
                   AND t.id = mi_idx.movie_id
                   AND mi_idx.info_type_id = 112
                   AND mc.company_type_id = 2;"""


def print_explain_tree(query, con):
    con.execute("PRAGMA explain_output = 'optimized_only';")
    con.execute("SET disabled_optimizers = 'join_filter_pushdown,statistics_propagation';")
    # join_filter_pushdown would create some additional range predicates based on propagating a join partners min, max values
    # similar for statistics_propagation. It converts internal statistics from DuckDB on the tables to filter predicates in the plan which then end up in the reconstructed SQL

    query = query.replace(";", "")
    plan_type, plan = con.execute("explain  " + query).fetchone()
    print(str(plan).replace("\\n", "\n"))


def produce_explain_plan_as_json(query_to_run, config):
    schema_data = load_benchmark_schema(config)
    db_manager = DatabaseManager(benchmark_schema=schema_data)
    con = db_manager.create_or_load_db(read_only=True)

    con.execute("PRAGMA explain_output = 'optimized_only';")
    con.execute("SET disabled_optimizers = 'join_filter_pushdown,statistics_propagation';")
    # print(str(con.execute("explain  " + query_to_run).fetchone()).replace("\\n", "\n"))
    _, json_str = con.execute("explain (format JSON) " + query_to_run).fetchone()
    json_dict = json.loads(json_str)[0]
    return json_dict


def estimate_exotic_query(query_to_run: str, config: LpBoundConfig, columns_to_compute_norms_for: list[AliasColPair]):
    json_dict = produce_explain_plan_as_json(query_to_run, config)

    return estimate_duckdb_explain_json(json_dict, config, columns_to_compute_norms_for)


def build_special_join_benchmark(benchmark="sqlstorm_tpc-ds", join_types_to_handle=None, use_jsonl=False, depth=1,
                                 mark_PK_FK=True):
    if join_types_to_handle is None:
        join_types_to_handle = ["SEMI", "RIGHT_SEMI"]
    config = LpBoundConfig(
        benchmark_name=benchmark,
        num_mcvs=5000,
        num_buckets=128,
        p_max=10,
        enable_groupby=False,
    )

    schema_data = load_benchmark_schema(config)
    db_manager = DatabaseManager(benchmark_schema=schema_data)
    con = db_manager.create_or_load_db(read_only=True)

    schema_data = load_benchmark_schema(config)
    if use_jsonl:
        workload_file = f"{LpBoundPaths.WORKLOADS_DIR}/{benchmark}/{benchmark}_queries_ids.jsonl"
    else:
        workload_file = f"{LpBoundPaths.WORKLOADS_DIR}/{benchmark}/{benchmark}Queries.sql"

    number_skipped_queries = 0
    # read the query from the workload file

    for join_type in join_types_to_handle:
        depth_label = "" if depth == 1 else ("_" + str(depth))
        new_benchmark_name = benchmark + "_" + join_type + depth_label
        if use_jsonl:
            output_file = f"{LpBoundPaths.WORKLOADS_DIR}/{new_benchmark_name}/{new_benchmark_name}_queries_ids.jsonl"
        else:
            output_file = f"{LpBoundPaths.WORKLOADS_DIR}/{new_benchmark_name}/{new_benchmark_name}Queries.sql"
        # emptying output file
        with open(output_file, "w") as _:
            pass
        all_special_join_queries = {}
        next_id = 0
        with open(workload_file, "r") as f:
            for line in f:
                if use_jsonl:
                    json_obj = json.loads(line)
                    query_id = json_obj["id"]
                    query_to_process = json_obj["query"]
                else:
                    query_id = next_id
                    next_id += 1
                    query_to_process = line
                # for query_id, query_to_process in ids_queries:
                try:
                    json_dict = produce_explain_plan_as_json(query_to_process, config)
                    cur_special_join_queries = extract_special_join_queries_from_explain_tree(json_dict, schema_data,
                                                                                              join_type, depth=depth)
                    if use_jsonl:
                        cur_special_join_queries = [(query_id, query) for query in cur_special_join_queries]
                    if depth == 1 or not use_jsonl:
                        for query_id, (query_sql, query_join_list, pk_fk_status) in cur_special_join_queries:
                            if query_sql in all_special_join_queries:
                                # already got this exact query -> skip it
                                pass
                            else:
                                all_special_join_queries[query_sql] = (query_id, query_join_list, pk_fk_status)
                    else:  # Too many queries to store in memory? -> TODO double check if we can revert to one output file in the end
                        # TODO filtering out duplicate queries here somehow?
                        output = []
                        for query_id, query_body in cur_special_join_queries:
                            if len(query_body) == 3:
                                query_sql, query_join_list, pk_fk_status = query_body
                                if len(query_join_list) < depth:
                                    # query contains too few join (only 1 join, but depth 2) -> skip
                                    continue
                            else:
                                query_sql = query_body
                                query_join_list = None
                                pk_fk_status = ""
                            if use_jsonl:
                                combine_outer = False
                                if combine_outer:
                                    for i in range(len(query_join_list)):
                                        cur_join_type = query_join_list[i]
                                        if cur_join_type in ["LEFT", "RIGHT", "FULL"]:
                                            query_join_list[i] = "OUTER"
                                data_dict = {"id": query_id, "query": query_sql, "join_list": query_join_list,
                                             "pk_fk_status": pk_fk_status}
                                json_str = json.dumps(data_dict)
                                output.append(json_str)
                            else:
                                output.append(query_sql)

                        if not output:
                            continue  # no queries produced
                        with open(output_file, "a") as f:
                            f.writelines("\n".join(output) + "\n")

                except Exception as e:
                    number_skipped_queries += 1
                    print("Exception on query: ", query_id)
                    print(type(e), e)
                    # traceback.print_exc() TODO disabled for memory/runtime concerns? -> check if actually a problem
                    if len(e.args) > 0 and e.args[0] == "Unexpected duckdb explain json node:":
                        print("unexpected json node", e.args[1])
                        # print_explain_tree(query_to_process, con)
                    elif isinstance(e, NotImplementedException) or isinstance(e, InternalException):
                        print("Unsupported query by duckdb optimizer")
                    elif isinstance(e, sqlglot.errors.OptimizeError) and "Unknown column: rowid" in str(e):
                        print("duckdb optimizer converted something into a condition based on rowids?")
                    elif isinstance(e, AssertionError):
                        traceback.print_exc()
                        print("Assertion error")
                    # elif isinstance(e, BinderException):
                    # print("Likely problem with SQLStorm query")
                    # if "Referenced table " in str(e) and " not found!" in str(e):
                    #    print("table not appearing in FROM clause")
                    # elif "must appear in the GROUP BY clause or must be part of an aggregate function" in str(e):
                    #     print("used column not appearing in GROUP BY clause")
                    elif isinstance(e, CatalogException) and "Scalar Function with name" in str(
                            e) and " does not exist!" in str(e):
                        print("function not supported by duckdb")
                    elif isinstance(e, sqlglot.errors.ParseError) or isinstance(e, sqlglot.errors.OptimizeError):
                        print("Cannot be parsed by SQLGlot")
                    else:
                        # pass
                        query = query_to_process.replace(";", "")
                        print(query)
                        try:
                            con.execute(query)

                            # print_explain_tree(query, con)
                        except Exception:
                            print(
                                "DuckDB can't handle the query, either the query has errors or uses unsupported parts",
                                query)
                        else:
                            # The problem is not with the query itself/DuckDB's part
                            # raise e # TODO revert back to raising the error?
                            pass
                    # skip this query and continue
                    continue

        if depth > 1:
            # already wrote to file earlier...
            return

        print(f"skipped {number_skipped_queries} queries that caused exceptions")

        # removing duplicate queries

        if use_jsonl:
            output = []
            unique_queries = set()
            for query_sql, (query_id, query_join_list, pk_fk_status) in all_special_join_queries.items():
                if query_sql in unique_queries:
                    continue
                else:
                    unique_queries.add(query_sql)
                data_dict = {"id": query_id, "query": query_sql, "join_list": query_join_list,
                             "pk_fk_status": pk_fk_status}
                json_str = json.dumps(data_dict)
                output.append(json_str)
        else:
            output = list(set(all_special_join_queries.keys()))

        assert output, ("no queries produced...?" + join_type)
        with open(output_file, "w") as f:
            f.writelines("\n".join(output))


def estimate_benchmark(benchmark="sqlstorm_tpc-ds_SEMI", update_schema=False, use_jsonl=False, rebuild_stats=True,
                       use_base_schema=False, specific_join_order_to_use=None, only_PK_FK=False, only_FK_FK=False):
    if use_base_schema:
        true_benchmark_name = benchmark
        base_schema_name = "sqlstorm_tpc-ds"
        benchmark = base_schema_name
    config = LpBoundConfig(
        benchmark_name=benchmark,
        num_mcvs=5000,
        num_buckets=128,
        p_max=10,
        enable_groupby=False,
    )
    # TODO all use the tpcds_duckdb benchmark. So either need to always rebuild for each benchmark or need to
    #  create .db files for each or need to use one schema for all of them...
    if rebuild_stats:
        lpbound_solver.build_lpbound_statistics(config)

    if use_base_schema:
        schema_path = f"{LpBoundPaths.SCHEMAS_DIR}/sqlstorm_tpc-ds_schema.json"
        benchmark = true_benchmark_name
    else:
        schema_path = f"{LpBoundPaths.SCHEMAS_DIR}/{benchmark}_schema.json"
    with open(schema_path, "r") as f:
        schema_data: BenchmarkSchema = json.load(f)

    db_manager = DatabaseManager(benchmark_schema=schema_data)
    con = db_manager.create_or_load_db(read_only=True)

    if use_jsonl:
        workload_file = f"{LpBoundPaths.WORKLOADS_DIR}/{benchmark}/{benchmark}_queries_ids.jsonl"
    else:
        workload_file = f"{LpBoundPaths.WORKLOADS_DIR}/{benchmark}/{benchmark}Queries.sql"
    result_path_true_norms = f"{LpBoundPaths.RESULTS_DIR}/exotic_joins/{benchmark}/true_lp_norms.csv"
    wrote_true_norms_once = False
    # read the queries from the workload file
    with open(workload_file, "r") as f:
        all_lines = f.readlines()

    p_norms_per_p: dict[int, list[float]] = {p: [] for p in (list(range(0, 11 + 1)))}
    effective_query_names = []  # one for each column of a query we compute norms for...
    estimates = []
    cur_query_id = 0
    for cur_line in tqdm(all_lines):
        if use_jsonl:
            json_dict = json.loads(cur_line)
            query_id = int(json_dict["id"])
            query_sql = json_dict["query"]
            pk_fk_status = json_dict["pk_fk_status"] if "pk_fk_status" in json_dict else ""
            if (specific_join_order_to_use and "join_list" in json_dict and
                    json_dict["join_list"] != specific_join_order_to_use
                    and not specific_join_order_to_use == ["ANY_2"]):
                continue
            if (pk_fk_status == "PK-FK" and only_FK_FK) or (pk_fk_status == "FK-FK" and only_PK_FK):
                continue
        else:
            query_id = cur_query_id
            cur_query_id += 1
            query_sql = cur_line
        if update_schema:
            accuracy_acyclic.extract_vars_to_update_schema(query_sql, schema_path)  # TODO disable after running once...
            continue

        # TODO columns_to_compute_norms_for -> maybe just all columns from the select clause
        #  but then we would need all those columns declared in the schema.
        #  Ideally find out which columns are actually used further up the tree
        # columns_to_compute_norms_for = get_all_columns_of_query(query_sql, schema_data)
        # using the select clause for getting the cols
        select_column = query_sql.split(" ")[1]  # select clause should look like: "SELECT table.col alias"
        if "." in select_column:
            table, column = select_column.split(".", maxsplit=1)
        else:
            try:
                ast = parse_one(query_sql)
                ast = qualify(ast, schema=schema_data['relations'], quote_identifiers=False)
            except Exception as e:
                print("Error when qualifying query: ", query_id)
                print(str(e))
                continue

            try:
                select_node = ast.find(exp.Select)
                one_column_alias = select_node.expressions[0]
                if isinstance(one_column_alias, exp.Alias):
                    column_node = one_column_alias.this
                else:
                    assert isinstance(one_column_alias, exp.Column)
                    column_node = one_column_alias

                table = column_node.table
                column = column_node.this.this
                # checking if the table name is an alias (the alias of a CTE) and resolving it to the base table name
                CTE = ast.find(exp.CTE)
                if CTE and CTE.alias.upper() == table.upper():
                    json_plan = produce_explain_plan_as_json(query_sql, config)
                    base_table_name = _find_source_table_name_to_column(column.upper(), cur_node=json_plan,
                                                                        schema_data=schema_data)
                    table = base_table_name

            except Exception as e:
                print("Could not derive columns_to_compute_norms_for for query", query_id)
                print(e)
                continue

        columns_to_compute_norms_for = [(table.upper(), column.lower())]

        # estimate while catching exceptions caused by unsupported queries
        try:
            p_norms = estimate_exotic_query(query_sql, config, columns_to_compute_norms_for)
        except Exception as e:
            # TODO disable exception catching and address the individual problems. Likely incomplete schemas and assertion errors in my code...

            print("for query: ", query_id)
            print(type(e), e)
            traceback.print_exc()
            if (isinstance(e, ValueError) or
                    isinstance(e, BinderException) or isinstance(e, ParserException) or
                    (len(e.args) > 0 and e.args[0] == "Unexpected duckdb explain json node:")
            ):
                print("cont.")
                continue
            if len(e.args) > 0: print(e.args[0])
            if isinstance(e, AssertionError):
                traceback.print_exc()

            # raise e
            continue
        for alias_column_pair in sorted(p_norms.keys()):
            # TODO should only have 1 alias_col_pair currently
            # new query identifier combining id and for which var the norms are computed,
            # as there are now multiple sets of p norms being saved per query
            query_identifier = f"{query_id}__{alias_column_pair[0]}__{alias_column_pair[1]}"
            effective_query_names.append(query_identifier)
            estimates.append(p_norms[alias_column_pair][1])

            norms = p_norms[alias_column_pair]
            for p, norm in enumerate(norms):
                p_norms_per_p[p].append(norm)

            # col_to_compute is already in the select clause with "as jc" (inserted in the build_exotic_sql function)
            true_norms_df = accuracy_acyclic.compute_true_norms_as_df(con, query_sql, query_id=query_identifier)
            if not wrote_true_norms_once:
                true_norms_df.to_csv(result_path_true_norms, index=False, mode="w", header=True)
                wrote_true_norms_once = True
            else:
                true_norms_df.to_csv(result_path_true_norms, index=False, mode="a", header=False)

    if not wrote_true_norms_once:
        print("no queries estimated?")
        return False
    result_dictionary = {
        "QueryID": effective_query_names,
        "lpbound_Estimate": estimates,
    }
    for p, norms_list in p_norms_per_p.items():
        result_dictionary["l" + str(p)] = norms_list

    result = pd.DataFrame(result_dictionary)
    result.sort_values("QueryID", inplace=True)

    df = pd.read_csv(result_path_true_norms)
    df.sort_values("QueryID", inplace=True)
    df.to_csv(result_path_true_norms, index=False)

    estimation_result_path = f"{LpBoundPaths.RESULTS_DIR}/exotic_joins/{benchmark}"
    result.to_csv(f"{estimation_result_path}/lpbound_{benchmark}_full_estimations.csv", index=False)
    return True


def get_all_columns_of_query(query, schema_data):
    """returns a list of AliasCol pairs, one for each column that is present in the query result. This can be used to fill
    out columns_to_compute_norms_for"""
    ast = parse_one(query)
    ast.find(exp.Select).set("expressions", [exp.Star()])
    qualify(ast, expand_stars=True, quote_identifiers=False, schema=schema_data["relations"])

    all_alias_exp = ast.find(exp.Select).args["expressions"]

    output_alias_col_pairs = []
    for alias in all_alias_exp:
        column_name = alias.this.this.this
        table_name = alias.this.table
        table_name = table_name.upper()
        output_alias_col_pairs.append((table_name, column_name))

    return output_alias_col_pairs


query_semi_15_exact = "SELECT COUNT(*) FROM web_sales AS web_sales, customer AS customer WHERE web_sales.ws_bill_customer_sk = customer.c_customer_sk AND (customer.c_customer_sk >= 2)"
query_8674_exact = "WITH CustomerSales AS ( SELECT c.c_customer_sk, COUNT(ws.ws_order_number) AS total_orders, SUM(ws.ws_net_paid) AS total_spent, cd.cd_gender, hd.hd_income_band_sk FROM customer c JOIN web_sales ws ON c.c_customer_sk = ws.ws_ship_customer_sk JOIN customer_demographics cd ON c.c_current_cdemo_sk = cd.cd_demo_sk JOIN household_demographics hd ON cd.cd_demo_sk = hd.hd_demo_sk WHERE ws.ws_sold_date_sk BETWEEN (SELECT MIN(d_date_sk) FROM date_dim WHERE d_year = 2022) AND (SELECT MAX(d_date_sk) FROM date_dim WHERE d_year = 2022) GROUP BY c.c_customer_sk, cd.cd_gender, hd.hd_income_band_sk ), SalesSummary AS ( SELECT cd_gender, hd_income_band_sk, COUNT(c_customer_sk) AS num_customers, AVG(total_orders) AS avg_orders_per_customer, AVG(total_spent) AS avg_spent_per_customer FROM CustomerSales GROUP BY cd_gender, hd_income_band_sk ) SELECT s.cd_gender, s.hd_income_band_sk, s.num_customers, s.avg_orders_per_customer, s.avg_spent_per_customer, d.d_year, d.d_month_seq FROM SalesSummary s JOIN date_dim d ON d.d_date_sk = (SELECT MAX(ws_sold_date_sk) FROM web_sales WHERE ws_ship_customer_sk IN (SELECT c_customer_sk FROM customer)) ORDER BY s.cd_gender, s.hd_income_band_sk;"
sql_duck_db_adds_rndm_inequalities = "WITH CustomerStats AS ( SELECT c.c_customer_sk, c.c_first_name, c.c_last_name, cd.cd_gender, cd.cd_marital_status, COALESCE(NULLIF(cd.cd_credit_rating, ''), 'No Rating') AS credit_rating, ca.ca_city, ca.ca_state, COUNT(DISTINCT ws.ws_order_number) AS total_orders, SUM(ws.ws_net_paid) AS total_spent, AVG(ws.ws_net_paid) AS avg_spent, DENSE_RANK() OVER (PARTITION BY ca.ca_state ORDER BY SUM(ws.ws_net_paid) DESC) AS state_rank FROM customer AS c LEFT JOIN customer_demographics AS cd ON c.c_current_cdemo_sk = cd.cd_demo_sk LEFT JOIN customer_address AS ca ON c.c_current_addr_sk = ca.ca_address_sk LEFT JOIN web_sales AS ws ON c.c_customer_sk = ws.ws_bill_customer_sk GROUP BY c.c_customer_sk, c.c_first_name, c.c_last_name, cd.cd_gender, cd.cd_marital_status, credit_rating, ca.ca_city, ca.ca_state ), TopSpendingCustomers AS ( SELECT cs.c_customer_sk, cs.c_first_name, cs.c_last_name, cs.total_orders, cs.total_spent, ROW_NUMBER() OVER (ORDER BY cs.total_spent DESC) AS spend_rank FROM CustomerStats AS cs WHERE cs.total_orders > 5 AND cs.total_spent > 1000 ), ProductSales AS ( SELECT i.i_item_sk, i.i_item_id, SUM(ws.ws_quantity) AS total_quantity_sold, SUM(ws.ws_net_paid) AS total_sales FROM item AS i JOIN web_sales AS ws ON i.i_item_sk = ws.ws_item_sk GROUP BY i.i_item_sk, i.i_item_id ) SELECT tsc.c_first_name, tsc.c_last_name, tsc.total_orders, tsc.total_spent, ps.i_item_id, ps.total_quantity_sold, ps.total_sales, CASE WHEN ps.total_sales > 5000 THEN 'High Volume' WHEN ps.total_sales BETWEEN 1000 AND 5000 THEN 'Medium Volume' ELSE 'Low Volume' END AS sales_volume_category FROM TopSpendingCustomers AS tsc JOIN ProductSales AS ps ON tsc.c_customer_sk IN ( SELECT ws.ws_bill_customer_sk FROM web_sales AS ws WHERE ws.ws_sold_date_sk IN ( SELECT d.d_date_sk FROM date_dim AS d WHERE d.d_year = 2023 AND d.d_month_seq = 6 ) ) ORDER BY tsc.total_spent DESC, ps.total_sales DESC;"


def manually_test_query(query):
    """some tests/inspections why a query is getting estimated exactly"""
    config = LpBoundConfig(
        benchmark_name="sqlstorm_tpc-ds",
        num_mcvs=5000,
        num_buckets=128,
        p_max=10,
        enable_groupby=False,
    )
    columns_to_compute_norms_for = [("WEB_SALES", "ws_bill_customer_sk")]  # ("WEB_SALES", "ws_bill_customer_sk")
    statistics, domain_size_statistics, jg = fetch_statistics_for_query(query, config,
                                                                        columns_to_compute_norms_for=columns_to_compute_norms_for,
                                                                        output_dict_columns_to_compute_norms_for_to_join_pool={},
                                                                        injected_norms=None,
                                                                        use_prefix_trick=True)
    pprint.pprint(statistics)
    card_est = lpbound_solver.estimate(query, config)
    print(card_est)


def test_tpcds():
    benchmark = "tpcds"
    estimated_queries = estimate_benchmark(benchmark, update_schema=False, use_jsonl=False,
                                           rebuild_stats=True)
    assert estimated_queries
    accuracy_acyclic.compare_true_and_estimated_p_norms(benchmark, plot_loose_bounds=False,
                                                        test_type="exotic_joins", stop_plotting_early=True,
                                                        stop_plotting_after=-1, plot_title="TPCDS")


if __name__ == "__main__":
    # matplotlib.rcParams.update({'font.size': 18})
    accuracy_acyclic.configure_style()

    # test_tpcds()
    # manually_test_query(query_semi_15_exact)
    # exit()
    config = LpBoundConfig(
        benchmark_name="sqlstorm_tpc-ds",
        # benchmark_name="joblight",
        num_mcvs=5000,
        num_buckets=128,
        p_max=10,
        enable_groupby=False,  # TODO later build with both True and False
    )
    schema_data = load_benchmark_schema(config)

    benchmark_est = True
    use_jsonl = True

    # db_manager = DatabaseManager(benchmark_schema=schema_data)
    # con = db_manager.create_or_load_db(read_only=True)
    # building queries with 2 joins
    # build_special_join_benchmark(join_types_to_handle=["ANY"], use_jsonl=use_jsonl, depth=2)
    # exit()
    # TODO test base SQLStorm-TPC-DS benchmark
    # print_explain_tree(query_8674_exact, con)
    # ast = parse_one(query_8674_exact)
    # print(repr(ast))
    # exit()
    if benchmark_est:
        join_types = [
            # "SEMI",
            # "RIGHT_SEMI",
            # "ANTI", #"RIGHT_ANTI",
            # TODO double check if these exist at all in SQLStorm -> a few exist, but I guess also get thrown out or smth?
            # "LEFT",
            # "RIGHT",
            "FULL"
        ]
        # build_special_join_benchmark(join_types_to_handle=join_types, use_jsonl=True, mark_PK_FK=True)
        # exit()
        use_ANY_2 = True
        if use_ANY_2:
            join_types = ["ANY_2"]
        for join_type in join_types:
            print(join_type)
            benchmark = "sqlstorm_tpc-ds" + "_" + join_type

            group_specific_join_orderings = True
            if group_specific_join_orderings:
                all_join_types = ["INNER",
                                  "SEMI", "RIGHT_SEMI",
                                  # "ANTI", "RIGHT_ANTI",
                                  "LEFT", "RIGHT", "FULL",
                                  # "OUTER"
                                  ]
                # for simplified graph that only shows inner + outer combinations
                # all_join_types = ["INNER", "OUTER"]
                all_join_orderings = [[type1, type2] for type1 in ["FULL"] for type2 in all_join_types]
                #all_join_orderings.remove(["INNER", "INNER"])  # takes too long to estimate. TODO add back for full est.
                # all_join_orderings = [["INNER", "RIGHT"]]
                # for other_type in all_join_types:
                #    all_join_orderings.remove([other_type, "INNER"])
                accuracy_acyclic.plot_overestimation_comparison(benchmark, test_type="exotic_joins", all_join_orderings=all_join_orderings,)
                exit()
            else:
                all_join_orderings = [[join_type]]

            # use_base_schema = True if join_type == "ANY_2" else False
            use_base_schema = True  # Always use the sqlstorm-tpcds base schema to save on rebuilding the stats...
            if use_base_schema:  # TODO build stats only once to save time
                rebuild_stats = False
            else:
                rebuild_stats = True
            # TODO write an estimate benchmark function that just measures l1?
            only_PK_FK = False
            only_FK_FK = False
            for join_order in all_join_orderings:
                print("current join order", join_order)
                estimated_queries = estimate_benchmark(benchmark, update_schema=False, use_jsonl=use_jsonl,
                                                       rebuild_stats=rebuild_stats,
                                                       use_base_schema=use_base_schema,
                                                       specific_join_order_to_use=join_order, only_PK_FK=only_PK_FK,
                                                       only_FK_FK=only_FK_FK)
                if not estimated_queries:
                    continue
                plot_title = " + ".join(join_order) + " Joins"
                if only_PK_FK:
                    plot_title += "_PK-FK only"
                elif only_FK_FK:
                    plot_title += "_FK-FK only"

                try:
                    accuracy_acyclic.compare_true_and_estimated_p_norms(benchmark, plot_loose_bounds=False,
                                                                        test_type="exotic_joins",
                                                                        stop_plotting_early=True,
                                                                        stop_plotting_after=2, plot_title=plot_title,
                                                                        paper_version=True)

                except Exception as e:
                    traceback.print_exc()
                    print(e)
                    print(type(e))
                    continue
            if use_ANY_2:
                accuracy_acyclic.plot_overestimation_comparison(benchmark, test_type="exotic_joins",
                                                                all_join_orderings=all_join_orderings)
        exit()

    db_manager = DatabaseManager(benchmark_schema=schema_data)
    con = db_manager.create_or_load_db(read_only=True)

    print_explain_tree(query_8674_exact, con)
    exit()

    query_to_run = sql_storm_semi_query_in_extra_join  # tpcds_q16, sql_storm_semi_query_in, sql_storm_semi_query_exists, sql_storm_semi_query_in_extra_join, sql_storm_semi_query_explicit_semi_kw, sql_storm_left_query
    # query_to_run = "SELECT COUNT(*) AS _col_0 FROM web_sales AS web_sales SEMI JOIN  ship_mode AS ship_mode ON (web_sales.ws_ship_mode_sk = ship_mode.sm_ship_mode_sk AND ship_mode.sm_type = 'EXPRESS') WHERE 1 = 1"

    use_lpts = False
    if use_lpts:
        con.execute("INSTALL lpts FROM community;")
        con.execute("LOAD lpts;")
        # lpts needs strings with 2x single quotes?
        formated_query = sql_storm_semi_query_in_extra_join.replace("'", "''")
        formated_query = formated_query.replace('"', "''")
        res = con.execute(f"SELECT ast FROM print_ast_query('{formated_query}')").fetchone()[0].replace("\\n", "\n")
        print(res)
        exit()

    include_true_norms = True
    if include_true_norms:
        df = accuracy_acyclic.compute_true_norms_as_df(con, query_to_run)

    # query_output = con.execute(query_to_run).fetchall()
    # print(query_output)
    p_values = list(range(0, 12))
    columns_to_compute_norms_for = [
        ("WEB_SALES", "ws_ship_mode_sk")]  # col needs to be lowercase ws_ship_mode_sk, ws_item_sk

    res = estimate_exotic_query(query_to_run, config, columns_to_compute_norms_for)

    key = ("WEB_SALES", "WS_SHIP_MODE_SK")  # needs to upper case when accessing output... WS_SHIP_MODE_SK, WS_ITEM_SK
    estimated_norms = [res[key][p] for p in p_values]
    if include_true_norms:
        true_norms = [df.to_dict()["l" + str(p)][0] for p in p_values]

        overestimation = [estimated_norms[p] / true_norms[p] for p in p_values]

    plt.figure()
    width = 0.4
    positions_A = [i - width for i in p_values]
    positions_B = [i + width for i in p_values]

    x_arrangement = np.arange(0, 12)
    if include_true_norms:
        plt.bar(x_arrangement - width / 2, true_norms, width=width, label="true norms")
    plt.bar(x_arrangement + width / 2, estimated_norms, width=width, label="estimated norms")
    plt.xticks(x_arrangement, [str(p) for p in p_values])
    plt.yscale('log')
    plt.ylabel("norms (log scale)")
    plt.legend()
    plt.tight_layout()

    plt.show()

    if include_true_norms:
        plt.figure()
        plt.bar(p_values, overestimation, width=0.6, label="overestimation")
        plt.yscale('log')
        plt.ylabel("overestimation quotient (log scale)")
        plt.legend()
        plt.show()

# TODO: anti-join and right-semi join sometimes have different join conditions in the explain plan, e.g. "is not distinct from"
# seems to happen with "DELIM" joins, which seem to be caused by the "where exists (...)" formulation of semi/anti joins

# Duckdb always unnests subqueries... kind of clashes with the previous thesis section. On the other hand, could also
# compare the 2 approaches. To fully support the duckdb version, would need to estimate those special join types.
# On the other hand, those special join types are only needed (at least in theory) for correlated subqueries, which my subquery handling doesn't support, either.
# https://duckdb.org/2023/05/26/correlated-subqueries-in-sql

# print(con.execute("""SELECT * FROM duckdb_optimizers();""").fetchall())
# gives:
# [('expression_rewriter',), ('filter_pullup',), ('filter_pushdown',), ('empty_result_pullup',), ('cte_filter_pusher',), ('regex_range',), ('in_clause',),
# ('join_order',), ('deliminator',), ('unnest_rewriter',), ('unused_columns',), ('statistics_propagation',), ('common_subexpressions',), ('common_aggregate',),
# ('column_lifetime',), ('limit_pushdown',), ('row_group_pruner',), ('top_n',), ('top_n_window_elimination',), ('build_side_probe_side',), ('compressed_materialization',),
# ('duplicate_groups',), ('reorder_filter',), ('sampling_pushdown',), ('join_filter_pushdown',), ('extension',), ('materialized_cte',), ('sum_rewriter',),
# ('late_materialization',), ('cte_inlining',), ('common_subplan',), ('join_elimination',), ('window_self_join',)]
