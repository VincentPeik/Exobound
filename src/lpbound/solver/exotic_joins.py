"""Estimating Join types other than inner joins"""
import json
import pprint

import numpy as np
from matplotlib import pyplot as plt
from sqlglot import parse_one
from sqlglot.optimizer.qualify import qualify

from benchmarks.experiments import accuracy_acyclic
import lpbound.acyclic.lpbound as lpbound_solver
from lpbound.acyclic.stat_fetcher.main import fetch_statistics_for_query
from lpbound.config.benchmark_schema import BenchmarkSchema, load_benchmark_schema
from lpbound.config.lpbound_config import LpBoundConfig
from lpbound.config.paths import LpBoundPaths
from lpbound.duckdb_adapter.duckdb_manager import DatabaseManager
from lpbound.utils.types import AliasColPair

explain_nodes_to_skip = ['PROJECTION', 'AGGREGATE', 'ORDER_BY', 'LIMIT',
                         'FILTER']  # TODO could also just skip every node with 1 child node


def estimate_duckdb_explain_json(json_dict, config: LpBoundConfig, columns_to_compute_norms_for: list[AliasColPair]):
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

        left_join_column, right_join_column = extract_join_columns(cur_node)

        norms_to_inject = {}
        left_map_stub_col_to_real_col_name = {}
        right_map_stub_col_to_real_col_name = {}
        if subtree_contains_join(left_child_node):
            left_table, left_join_column, left_norms_to_inject, left_map_stub_col_to_real_col_name = handle_subtree_join(
                "0", left_join_column, left_child_node, schema_data)
            norms_to_inject.update(left_norms_to_inject)
            left_predicate_str = ""
        else:
            left_table, left_predicate_str = find_base_table_in_duckdb_explain(left_child_node)

        if subtree_contains_join(right_child_node):
            right_table, right_join_column, right_norms_to_inject, right_map_stub_col_to_real_col_name = handle_subtree_join(
                "1", right_join_column, right_child_node, schema_data)
            norms_to_inject.update(right_norms_to_inject)
            right_predicate_str = ""
        else:
            right_table, right_predicate_str = find_base_table_in_duckdb_explain(right_child_node)

        join_condition = f"{left_table}.{left_join_column} = {right_table}.{right_join_column}"

        # renaming stub names back to the original names
        total_map_stub_col_to_real_col_name = left_map_stub_col_to_real_col_name
        total_map_stub_col_to_real_col_name.update(right_map_stub_col_to_real_col_name)

        for (stub_table, stub_column), (real_table, real_column) in total_map_stub_col_to_real_col_name.items():
            if (real_table, real_column) in columns_to_compute_norms_for:
                columns_to_compute_norms_for.remove((real_table, real_column))
                columns_to_compute_norms_for.append((stub_table, stub_column))

        p_norms = exotic_join_estimator(join_type, left_table, right_table, join_condition, left_predicate_str,
                                        right_predicate_str, config, columns_to_compute_norms_for, norms_to_inject)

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


def handle_subtree_join(stub_id: str, join_column: str, cur_node, schema_data):
    """"""
    source_table_of_join_column = find_source_table_name_to_column(join_column, cur_node, schema_data)
    assert source_table_of_join_column is not None

    subtree_columns_to_compute_norms_for = columns_to_compute_norms_for + [
        (source_table_of_join_column.upper(), join_column)]

    # recursively estimate the subtree's norms:
    p_norms = estimate_duckdb_explain_json(cur_node, config, subtree_columns_to_compute_norms_for)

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


def extract_join_columns(cur_node) -> tuple[str, str]:
    left_child_node = cur_node['children'][0]
    right_child_node = cur_node['children'][1]

    join_condition: str = cur_node['extra_info']['Conditions']
    assert not isinstance(join_condition, list)
    assert not " and " in join_condition.lower()  # Not supporting multiple join predicates, rn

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
        left_column = resolve_column_index(left_child_node, left_column_index)
    if right_column[0] == '#':
        right_column_index = int(right_column[1:])
        right_column = resolve_column_index(right_child_node, right_column_index)

    return left_column, right_column


def subtree_contains_join(json_dict):
    cur_node = json_dict
    while cur_node['name'] != 'COMPARISON_JOIN' and len(cur_node['children']) == 1:
        cur_node = cur_node['children'][0]

    if cur_node['name'] == 'COMPARISON_JOIN':
        return True
    else:
        return False  # TODO case where other node-type has more than 1 children


def resolve_column_index(cur_node, column_index):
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

    raise Exception("Did not find a projection to base the column_index-resolution off of")


def find_prev_source_CTE_to_column(column_to_resolve, cur_node, schema_data) -> str | None:
    """finds what the source CTE/table 1 level deeper is called of a column.
    I.e., what the source was in the previous node.
     stub_table_0 or stub_table_1 if the previous node was a CTE/join, depending on which side it came from or the base table if the node before was a SEQ_SCAN
     """
    if subtree_contains_join(cur_node):
        while len(cur_node['children']) == 1 and cur_node['name'] in explain_nodes_to_skip:
            cur_node = cur_node['children'][0]
        left_child = cur_node['children'][0]
        right_child = cur_node['children'][1]
        left_res = find_source_table_name_to_column(column_to_resolve, left_child, schema_data)
        right_res = find_source_table_name_to_column(column_to_resolve, right_child, schema_data)

        assert (left_res is None) ^ (right_res is None)  # XOR: exactly one result should be None
        if left_res is not None:
            # the column comes from the left subtree
            if subtree_contains_join(left_child):
                # return the name of the CTE
                return "stub_table_0"
            else:
                # return base table name
                return left_res
        else:
            if subtree_contains_join(right_child):
                # return the name of the CTE
                return "stub_table_1"
            else:
                # return base table name
                return right_res


def find_source_table_name_to_column(column_to_resolve, cur_node, schema_data) -> str | None:
    """finds the base table a column comes from. TODO: edge case where it could come from multiple columns
    returns: the base table name or None if not found"""
    while len(cur_node['children']) == 1 and cur_node['name'] in explain_nodes_to_skip:
        if cur_node['name'] == 'Projection':
            if column_to_resolve not in cur_node['extra_info']['Expressions']:
                # This subtree does not expose that column -> cannot have the (true) source table.
                return None

        cur_node = cur_node['children'][0]

    if cur_node['name'] == 'COMPARISON_JOIN':
        left_res = find_source_table_name_to_column(column_to_resolve, cur_node['children'][0], schema_data)
        right_res = find_source_table_name_to_column(column_to_resolve, cur_node['children'][1], schema_data)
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


def find_base_table_in_duckdb_explain(json_dict):
    cur_node = json_dict

    found_filter = False
    filter_str = ""

    # skipping projections, aggregates, etc., except for the first filter
    while len(cur_node['children']) == 1 and cur_node['name'] in explain_nodes_to_skip:

        if cur_node['name'] == 'FILTER' and not found_filter:
            found_filter = True
            filter_str = cur_node['extra_info']['Expressions']
            print("filterstr", filter_str)
            print(repr(filter_str))
            print("_")  # TODO test/debug some more...

        cur_node = cur_node['children'][0]

    # end of the while loop -> found a suitable node
    if cur_node['name'] == 'SEQ_SCAN':
        base_table_name = cur_node['extra_info']['Table'].split(".")[-1]
        if not found_filter:
            filter_str = cur_node['extra_info'][
                'Filters']  # TODO probably better to get the filters from the dedicated filter node, too (if it exists). Problem: additional nesting with 'optional'
        return base_table_name, filter_str
    else:
        raise Exception("Unexpected duckdb explain json node:", cur_node['name'])


def exotic_join_estimator(join_type, left_table, right_table, join_condition,
                          left_table_predicate_str, right_table_predicate_str, config,
                          columns_to_compute_norms_for: list[AliasColPair], norms_to_inject) -> dict[
    AliasColPair, dict[int, float]]:
    schema_path = f"{LpBoundPaths.SCHEMAS_DIR}/{config.benchmark_name}_schema.json"
    with open(schema_path, "r") as f:
        schema_data: BenchmarkSchema = json.load(f)
    join_query = convert_explain_graph_parts_to_query(left_table, right_table, join_condition,
                                                      left_table_predicate_str, right_table_predicate_str, schema_data)

    # TODO later just use schema_data here already, but we still need to update the schema for the new queries...
    accuracy_acyclic.extract_vars_to_update_schema(join_query, schema_path)

    args = {"query": join_query, "left_table_alias": left_table, "right_table_alias": right_table,
            "columns_to_compute_norms_for": columns_to_compute_norms_for, "config": config,
            "injected_norms": norms_to_inject}

    match join_type:
        case "SEMI":
            return left_semi_join_estimation(**args)
        case "RIGHT_SEMI":
            return right_semi_join_estimation(**args)
        case "INNER":
            # delegate back to the regular solver
            _, p_norms = lpbound_solver.estimate_p_norms(join_query, config,
                                                         columns_to_compute_norms_for=columns_to_compute_norms_for,
                                                         injected_norms=norms_to_inject)
            return p_norms
        case "LEFT":
            return left_outer_join_estimation(**args)
        case "RIGHT":
            return right_outer_join_estimation(**args)
        case "FULL":
            return full_outer_join_estimation(**args)
        case _:
            raise ValueError(f"Unexpected join type {join_type}")
        # TODO handle/catch those "SINGLE"/"MARK" joins somehow...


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


def left_semi_join_estimation(query, left_table_alias, right_table_alias,
                              columns_to_compute_norms_for: list[AliasColPair], config, injected_norms):
    """Left Semi-join: just pass the statistics of the left table through with the prefix trick applied"""
    # fetch statistics applies the prefix trick automatically on joining tables -> need to give a query with a regular join
    mapping_container = {}  # Only need use that container if we are actually running the solver.
    statistics, domain_size_statistics, jg = fetch_statistics_for_query(query, config,
                                                                        columns_to_compute_norms_for=columns_to_compute_norms_for,
                                                                        mapping_container=mapping_container,
                                                                        injected_norms=injected_norms,
                                                                        use_prefix_trick=True)
    output_statistics = {}
    for _, column_to_compute in columns_to_compute_norms_for:
        for table_key, column_key, cond_key in statistics.keys():
            if table_key == left_table_alias.upper() and column_key == column_to_compute.upper():
                # dropping the cond key. Output p_norms (and p_norms to inject) are currently only AliasColPairs.
                # (TODO this could change if we also output (and then inject) p-norms conditioned on subsets of the columns)
                output_statistics[(table_key, column_key)] = statistics[(table_key, column_key, cond_key)]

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
                                                                        mapping_container=mapping_container,
                                                                        injected_norms=injected_norms,
                                                                        use_prefix_trick=False)
    output_statistics = {}
    for _, column_to_compute in columns_to_compute_norms_for:
        for table_key, column_key, cond_key in statistics.keys():
            if table_key == left_table_alias and column_key == column_to_compute:
                output_statistics[(table_key, column_key, cond_key)] = statistics[(table_key, column_key, cond_key)]
    # TODO could also simply return "statistics" (the non matching key ones wouldn't be used, so doesn't matter that they are included).
    return output_statistics  # TODO do we also want to pass domain_size_statistics??


def right_anti_join_estimation(query, left_table_alias, right_table_alias,
                               columns_to_compute_norms_for: list[AliasColPair], config, injected_norms):
    # switching left and right sides and then estimate as a left anti-join
    return anti_join_estimation(query, left_table_alias=right_table_alias, right_table_alias=left_table_alias,
                                columns_to_compute_norms_for=columns_to_compute_norms_for, config=config,
                                injected_norms=injected_norms)


def left_outer_join_estimation(query, left_table_alias, right_table_alias,
                               columns_to_compute_norms_for: list[AliasColPair], config, injected_norms):
    raise NotImplementedError


def right_outer_join_estimation(query, left_table_alias, right_table_alias,
                                columns_to_compute_norms_for: list[AliasColPair], config, injected_norms):
    # switching left and right sides and then estimate as a left outer join
    return left_outer_join_estimation(query, left_table_alias=right_table_alias, right_table_alias=left_table_alias,
                                      columns_to_compute_norms_for=columns_to_compute_norms_for, config=config,
                                      injected_norms=injected_norms)


def full_outer_join_estimation(query, left_table_alias, right_table_alias,
                               columns_to_compute_norms_for: list[AliasColPair], config, injected_norms):
    raise NotImplementedError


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

joblight_q1 = """SELECT *
                 FROM movie_companies AS mc,
                      title AS t,
                      movie_info_idx AS mi_idx
                 WHERE t.id = mc.movie_id
                   AND t.id = mi_idx.movie_id
                   AND mi_idx.info_type_id = 112
                   AND mc.company_type_id = 2;"""


def estimate_exotic_query(query_to_run, config, columns_to_compute_norms_for):
    db_manager = DatabaseManager(benchmark_schema=schema_data)
    con = db_manager.create_or_load_db(read_only=True)

    con.execute("PRAGMA explain_output = 'optimized_only';")

    print(str(con.execute("explain  " + query_to_run).fetchone()).replace("\\n", "\n"))
    _, json_str = con.execute("explain (format JSON)" + query_to_run).fetchone()
    con.close()
    json_dict = json.loads(json_str)[0]

    return estimate_duckdb_explain_json(json_dict, config, columns_to_compute_norms_for)


if __name__ == "__main__":
    config = LpBoundConfig(
        benchmark_name="sqlstorm_tpc-ds",
        # benchmark_name="joblight",
        num_mcvs=5000,
        num_buckets=128,
        p_max=10,
        enable_groupby=False,  # TODO later build with both True and False
    )
    # lpbound_solver.build_lpbound_statistics(config)
    schema_data = load_benchmark_schema(config)

    db_manager = DatabaseManager(benchmark_schema=schema_data)
    con = db_manager.create_or_load_db(read_only=True)

    query_to_run = sql_storm_semi_query_in_extra_join  # tpcds_q16, sql_storm_semi_query_in, sql_storm_semi_query_exists, sql_storm_semi_query_in_extra_join

    include_true_norms = True
    if include_true_norms:
        df = accuracy_acyclic.compute_true_norms_as_df(con, query_to_run)

    # query_output = con.execute(query_to_run).fetchall()
    # print(query_output)
    p_values = list(range(0, 12))
    columns_to_compute_norms_for = [("WEB_SALES", "WS_SHIP_MODE_SK")]
    res = estimate_exotic_query(query_to_run, config, columns_to_compute_norms_for)

    estimated_norms = [res[("WEB_SALES", "WS_SHIP_MODE_SK")][p] for p in p_values]

    print(res)
    print(estimated_norms)
    if include_true_norms:
        print(df)
        true_norms = [df.to_dict()["l" + str(p)][0] for p in p_values]

        overestimation = [estimated_norms[p] / true_norms[p] for p in p_values]

        print(true_norms)

        print(overestimation)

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
    plt.ylabel("norms (log-scale)")
    plt.legend()
    plt.tight_layout()

    plt.show()

    if include_true_norms:
        plt.figure()
        plt.bar(p_values, overestimation, width=0.6, label="overestimation")
        plt.yscale('log')
        plt.ylabel("overestimation quotient (log-scale)")
        plt.legend()
        plt.show()

# TODO optimized vs physical plan layout:
# optimized_only: has some less different nodes, join is called Comparison_join, sometimes gets an extra Filter Node
# physical only: more nodes, join is called Hash_join (or maybe sometimes other type of join used), also sometimes gets extra filter node. Projections are directly in the Seq_scan table

# TODO: anti-join and right-semi join sometimes have different join conditions in the explain plan, e.g. "is not distinct from"
# seems to happen with "DELIM" joins, which seem to be caused by the "where exists (...)" formulation of semi/anti joins

# Duckdb always unnests subqueries... kind of clashes with the previous thesis section. On the other hand, could also
# compare the 2 approaches. To fully support the duckdb version, would need to estimate those special join types.
# On the other hand, those special join types are only needed (at least in theory) for correlated subqueries, which my subquery handling doesn't support, either.
# https://duckdb.org/2023/05/26/correlated-subqueries-in-sql

# TODO TODO: update pyproject.toml to include a higher DuckDB version that supports "explain (format JSON)"
