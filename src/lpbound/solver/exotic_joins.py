"""Handling Join types other than inner joins"""
import json
import pprint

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

explain_nodes_to_skip = ['PROJECTION', 'AGGREGATE', 'ORDER_BY', 'LIMIT', 'FILTER']  # TODO 'AGGREGATE'?


def estimate_duckdb_explain_json(json_dict, config: LpBoundConfig, columns_to_compute_norms_for: list[AliasColPair]):
    """"""
    cur_node = json_dict
    # skipping projections, aggregates, etc.
    while len(cur_node['children']) == 1 and cur_node['name'] in explain_nodes_to_skip:
        cur_node = cur_node['children'][0]

    if cur_node['name'] == 'COMPARISON_JOIN':
        assert len(cur_node['children']) == 2
        join_type = cur_node['extra_info']['Join Type']
        left_child_node = cur_node['children'][0]
        right_child_node = cur_node['children'][1]
        if sub_tree_contains_join(left_child_node):
            left_table = "stub_table_0"
            left_predicate_str = ""
            exposed_columns_left = ""  # TODO
        else:
            left_table, left_predicate_str, exposed_columns_left = find_base_table_in_duckdb_explain(left_child_node)
        if sub_tree_contains_join(right_child_node):
            left_table = "stub_table_1"
            left_predicate_str = ""
            exposed_columns_left = ""  # TODO
            subtree_columns_to_compute_norms_for = []  # TODO should be the relevant columns_to_compute_norms_for + any used in join conditions...
            norms_to_inject = estimate_duckdb_explain_json(cur_node, config, columns_to_compute_norms_for)
        else:
            right_table, right_predicate_str, exposed_columns_right = find_base_table_in_duckdb_explain(
                right_child_node)
        # TODO (keep recursively) parse(ing) these as well. In case there are more joins further down -> use subquery handling stuff

        join_condition = cur_node['extra_info']['Conditions']  # TODO make sure it is just 1 condition(?)

        # fixing the join condition. It often contains numbers on one side, e.g. "#0", instead of column names.
        # They reference the i-th column from that side.
        # Often/always(?) there are projections on those tables, and we can take the i-th column from there.
        assert not " and " in join_condition.lower()  # Not supporting multiple join predicates, rn
        join_condition = join_condition.strip()
        if join_condition[0] == '(' and join_condition[-1] == ')':
            join_condition = join_condition[1:-1]
        left_column, right_column = join_condition.split("=", maxsplit=1)
        left_column = left_column.strip()
        right_column = right_column.strip()

        if left_column[0] == '#':
            left_column_index = int(left_column[1:])
            left_column = exposed_columns_left[left_column_index]
        right_column = right_column.strip()
        if right_column[0] == '#':
            right_column_index = int(right_column[1:])
            right_column = exposed_columns_right[right_column_index]

        join_condition = f"{left_column} = {right_column}"

        return exotic_join_estimator(join_type, left_table, right_table, join_condition, left_predicate_str,
                                     right_predicate_str, config, columns_to_compute_norms_for)
    else:
        raise Exception("Unexpected duckdb explain json node:", cur_node['name'])
    # raise Exception("Did not find a COMPARISON_JOIN node") # TODO maybe some handling for queries without joins?


def sub_tree_contains_join(json_dict):
    cur_node = json_dict
    while cur_node['name'] != 'COMPARISON_JOIN' and len(cur_node['children']) == 1:
        cur_node = cur_node['children'][0]

    if cur_node['name'] == 'COMPARISON_JOIN':
        return True
    else:
        return False  # TODO case where other node-type has more than 1 chils


def find_base_table_in_duckdb_explain(json_dict):
    cur_node = json_dict

    found_projection = False
    exposed_columns = []
    found_filter = False
    filter_str = ""

    # skipping projections, aggregates, etc., except for the first projection and the first filter
    while len(cur_node['children']) == 1 and cur_node['name'] in explain_nodes_to_skip:
        # extracting exposed columns
        if cur_node['name'] == 'PROJECTION' and not found_projection:
            found_projection = True
            exposed_columns = cur_node['extra_info']['Expressions']
            # make sure the output is always a list (the JSON field could be list or string)
            if isinstance(exposed_columns, str):
                exposed_columns = [exposed_columns]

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
        return base_table_name, filter_str, exposed_columns

    else:
        raise Exception("Unexpected duckdb explain json node:", cur_node['name'])

    # else: # another join in the tree
    # TODO would need to handle this somewhat differently. Maybe recursively call the estimate function, but then we already need to return estimates/norms to inject..
    # TODO maybe move to another function estimate_sub_tree, as it would also return different things, needs to know config, columns_to_compute_norms_for, etc.
    # output = estimate_duckdb_explain_json(cur_node, config, columns_to_compute_norms_for)
    # return output


def exotic_join_estimator(join_type, left_table, right_table, join_condition,
                          left_table_predicate_str, right_table_predicate_str, config,
                          columns_to_compute_norms_for: list[AliasColPair]):
    schema_path = f"{LpBoundPaths.SCHEMAS_DIR}/{config.benchmark_name}_schema.json"
    with open(schema_path, "r") as f:
        schema_data: BenchmarkSchema = json.load(f)
    join_query = convert_explain_graph_parts_to_query(left_table, right_table, join_condition,
                                                      left_table_predicate_str, right_table_predicate_str, schema_data)

    # TODO later just use schema_data here already, but we still need to update the schema for the new queries...
    accuracy_acyclic.extract_vars_to_update_schema(join_query, schema_path)

    args = {"query": join_query, "left_table_alias": left_table, "right_table_alias": right_table,
            "columns_to_compute_norms_for": columns_to_compute_norms_for, "config": config}

    match join_type:
        case "SEMI":
            return left_semi_join_estimation(**args)
        case "RIGHT_SEMI":
            return right_semi_join_estimation(**args)
        case "INNER":
            # TODO somehow delegate back to the regular solver
            return lpbound_solver.estimate_p_norms(join_query, config,
                                                   columns_to_compute_norms_for=columns_to_compute_norms_for)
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

    predicates = join_condition
    if left_table_predicate_str:
        predicates += " AND " + left_table_predicate_str
    if right_table_predicate_str:
        predicates += " AND " + right_table_predicate_str
    join_query = f"""
                        SELECT COUNT(*) 
                        FROM {left_table} , {right_table} 
                        WHERE {predicates}
    """

    # qualify everything here, as the lpbound framework expects aliases, etc.
    ast = parse_one(join_query)
    # TODO add schema data
    if schema_data is not None:
        relations_schema = schema_data["relations"]
    ast = qualify(ast, quote_identifiers=False, schema=relations_schema)
    join_query = ast.sql()
    return join_query


def left_semi_join_estimation(query, left_table_alias, right_table_alias,
                              columns_to_compute_norms_for: list[AliasColPair], config):
    """Left Semi-join: just pass the statistics of the left table through with the prefix trick applied"""
    # fetch statistics applies the prefix trick automatically on joining tables -> need to give a query with a regular join
    mapping_container = {}  # Only need use that container if we are actually running the solver.
    statistics, domain_size_statistics, jg = fetch_statistics_for_query(query, config,
                                                                        columns_to_compute_norms_for=columns_to_compute_norms_for,
                                                                        mapping_container=mapping_container,
                                                                        use_prefix_trick=True)
    output_statistics = {}
    for _, column_to_compute in columns_to_compute_norms_for:
        for table_key, column_key, cond_key in statistics.keys():
            if table_key == left_table_alias.upper() and column_key == column_to_compute.upper():
                output_statistics[(table_key, column_key, cond_key)] = statistics[(table_key, column_key, cond_key)]

    return output_statistics


def right_semi_join_estimation(query, left_table_alias, right_table_alias,
                               columns_to_compute_norms_for: list[AliasColPair], config):
    # switching left and right sides and then estimate as a left semi-join
    return left_semi_join_estimation(query, left_table_alias=right_table_alias, right_table_alias=left_table_alias,
                                     columns_to_compute_norms_for=columns_to_compute_norms_for, config=config)


def anti_join_estimation(query, left_table_alias, right_table_alias,
                         columns_to_compute_norms_for: list[AliasColPair], config):
    """Anti-join: just pass the statistics of the left base table through (no prefix trick based on the other table)
    TODO: kind of equivalent to deleting the anti-join from the join graph entirely..."""
    mapping_container = {}
    statistics, domain_size_statistics, jg = fetch_statistics_for_query(query, config,
                                                                        columns_to_compute_norms_for=columns_to_compute_norms_for,
                                                                        mapping_container=mapping_container,
                                                                        use_prefix_trick=False)
    output_statistics = {}
    for _, column_to_compute in columns_to_compute_norms_for:
        for table_key, column_key, cond_key in statistics.keys():
            if table_key == left_table_alias and column_key == column_to_compute:
                output_statistics[(table_key, column_key, cond_key)] = statistics[(table_key, column_key, cond_key)]
    # TODO could also simply return "statistics" (the non matching key ones wouldn't be used, so doesn't matter that they are included).
    return output_statistics  # TODO do we also want to pass domain_size_statistics?


def right_anti_join_estimation(query, left_table_alias, right_table_alias,
                               columns_to_compute_norms_for: list[AliasColPair], config):
    # switching left and right sides and then estimate as a left anti-join
    return anti_join_estimation(query, left_table_alias=right_table_alias, right_table_alias=left_table_alias,
                                columns_to_compute_norms_for=columns_to_compute_norms_for, config=config)


def left_outer_join_estimation(query, left_table_alias, right_table_alias,
                               columns_to_compute_norms_for: list[AliasColPair], config):
    raise NotImplementedError


def right_outer_join_estimation(query, left_table_alias, right_table_alias,
                                columns_to_compute_norms_for: list[AliasColPair], config):
    # switching left and right sides and then estimate as a left outer join
    return left_outer_join_estimation(query, left_table_alias=right_table_alias, right_table_alias=left_table_alias,
                                      columns_to_compute_norms_for=columns_to_compute_norms_for, config=config)


def full_outer_join_estimation(query, left_table_alias, right_table_alias,
                               columns_to_compute_norms_for: list[AliasColPair], config):
    raise NotImplementedError


# TODO for left outer joins: prefix tricking should always be better than the anti-join approximation...

sql_storm_semi_query_in = """SELECT   ws_ext_sales_price              AS jc
                             FROM web_sales
                             -- WHERE ws_sold_date_sk BETWEEN 2450000 AND 2450500 --# no entries in that range. lowest is 2450816 (on SF=10)
                             WHERE -- ws_sold_date_sk BETWEEN 2450000 AND 2450817
                                   -- AND
                                   ws_ship_mode_sk IN
                                       -- (SELECT sm_ship_mode_sk FROM ship_mode WHERE sm_type = 'Standard') -- no sm_type 'Standard' either. Could e.g. be 'EXPRESS'
                                   (SELECT sm_ship_mode_sk FROM ship_mode WHERE sm_type = 'EXPRESS')"""

sql_storm_semi_query_in_extra_join = """SELECT COUNT(*)                AS total_sales,
                                        SUM(ws_ext_sales_price) AS total_revenue,
                                        AVG(ws_quantity)        AS avg_quantity_per_sale
                                        FROM web_sales,
                                             item
                                        -- WHERE ws_sold_date_sk BETWEEN 2450000 AND 2450500 --# no entries in that range. lowest is 2450816 (on SF=10)
                                        WHERE                      -- ws_sold_date_sk BETWEEN 2450000 AND 2450817
                                            ws_item_sk = i_item_sk --# new artificial join introduced
                                          AND ws_ship_mode_sk IN
                                            -- (SELECT sm_ship_mode_sk FROM ship_mode WHERE sm_type = 'Standard') -- no sm_type 'Standard' either. Could e.g. be 'EXPRESS'
                                              (SELECT sm_ship_mode_sk FROM ship_mode WHERE sm_type = 'EXPRESS')
                                         GROUP BY ws_ship_mode_sk
                                        ORDER BY total_revenue DESC;"""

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

if __name__ == "__main__":
    config = LpBoundConfig(
        benchmark_name="sqlstorm_tpc-ds",
        num_mcvs=5000,
        num_buckets=128,
        p_max=10,
        enable_groupby=False,  # TODO later build with both True and False
    )
    # build_lpbound_statistics(config)
    schema_data = load_benchmark_schema(config)

    db_manager = DatabaseManager(benchmark_schema=schema_data)
    con = db_manager.create_or_load_db(read_only=False)
    query_to_run = tpcds_q16  # tpcds_q16, sql_storm_semi_query_in, sql_storm_semi_query_exists, sql_storm_semi_query_in_extra_join

    #df = accuracy_acyclic.compute_true_norms_as_df(con, query_to_run)
    #print(df)
    query_output = con.execute(query_to_run).fetchall()
    # print(query_output)
    con.execute(
        "PRAGMA explain_output = 'optimized_only';")  # TODO check if optimized_only has advantages/disadvantages to physical_only for us
    # con.execute("PRAGMA explain_output = 'physical_only';")
    print(str(con.execute("explain  " + query_to_run).fetchone()).replace("\\n", "\n"))
    _, json_str = con.execute("explain (format JSON)" + query_to_run).fetchone()
    con.close()
    json_dict = json.loads(json_str)[0]
    pprint.pprint(json_dict)
    columns_to_compute_norms_for = [("WEB_SALES", "ws_ext_sales_price")]
    res = estimate_duckdb_explain_json(json_dict, config, columns_to_compute_norms_for)
    pprint.pprint(res)

# TODO optimized vs physical plan layout:
# optimized_only: has some less different nodes, join is called Comparison_join, sometimes gets an extra Filter Node
# physical only: more nodes, join is called Hash_join (or maybe sometimes other type of join used), also sometimes gets extra filter node. Projections are directly in the Seq_scan table

# TODO: anti-join and right-semi join sometimes have different join conditions in the explain plan, e.g. "is not distinct from"
# seems to happen with "DELIM" joins, which seem to be caused by the "where exists (...)" formulation of semi/anti joins

# Duckdb always unnests subqueries... kind of clashes with the previous thesis section. On the other hand, could also
# compare the 2 approaches. To fully support the duckdb version, would need to estimate those special join types.
# On the other hand, those special join types are only needed (at least in theory) for correlated subqueries, which my subquery handling doesn't support, either.
# https://duckdb.org/2023/05/26/correlated-subqueries-in-sql
