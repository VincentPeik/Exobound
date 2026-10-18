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


def estimate_duckdb_explain_json(json_dict, config: LpBoundConfig, columns_to_compute_norms_for: list[AliasColPair]):
    """"""
    cur_node = json_dict
    # skipping projections, aggregates, etc.
    while len(cur_node['children']) == 1 and cur_node['name'] in ['PROJECTION', 'AGGREGATE']:
        cur_node = cur_node['children'][0]
        print("next node", cur_node['name'])

    if cur_node['name'] == 'COMPARISON_JOIN':
        assert len(cur_node['children']) == 2
        join_type = cur_node['extra_info']['Join Type']
        left_table, left_predicate_str, exposed_columns_left = find_base_table_in_duckdb_explain(
            cur_node['children'][0])
        right_table, right_predicate_str, exposed_columns_right = find_base_table_in_duckdb_explain(
            cur_node['children'][1])
        # TODO (keep recursively) parse(ing) these as well. In case there are more joins further down -> use subquery handling stuff

        join_condition = cur_node['extra_info']['Conditions']  # TODO make sure it is just 1 condition(?)

        # fixing the join condition. It often contains numbers on one side, e.g. "#0", instead of column names.
        # They reference the i-th column from that side.
        # Often/always(?) there are projections on those tables, and we can take the i-th column from there.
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


def find_base_table_in_duckdb_explain(json_dict):
    cur_node = json_dict

    found_projection = False
    exposed_columns = []

    # skipping projections, aggregates, etc., except for the first projection
    while len(cur_node['children']) == 1 and cur_node['name'] in ['PROJECTION', 'AGGREGATE']:
        # extracting exposed columns
        if cur_node['name'] == 'PROJECTION' and not found_projection:
            found_projection = True
            exposed_columns = cur_node['extra_info']['Expressions']
            # make sure the output is always a list
            if isinstance(exposed_columns, str):
                exposed_columns = [exposed_columns]

        cur_node = cur_node['children'][0]

    # end of the while loop -> found a suitable node
    if cur_node['name'] == 'SEQ_SCAN':
        base_table_name = cur_node['extra_info']['Table'].split(".")[-1]
        filter_str = cur_node['extra_info']['Filters']
        return base_table_name, filter_str, exposed_columns

    elif len(cur_node['children']) == 1:
        raise Exception("Unexpected duckdb explain json node:", repr(cur_node))

    # else: # another join in the tree
    # TODO would need to handle this somewhat differently. Maybe recursively call the estimate function, but then we already need to return estimates/norms to inject..
    raise NotImplementedError


def exotic_join_estimator(join_type, left_table, right_table, join_condition,
                          left_table_predicate_str, right_table_predicate_str, config,
                          columns_to_compute_norms_for: list[AliasColPair]):
    schema_path = f"{LpBoundPaths.SCHEMAS_DIR}/{config.benchmark_name}_schema.json"
    with open(schema_path, "r") as f:
        schema_data: BenchmarkSchema = json.load(f)
    join_query = convert_explain_graph_parts_to_query(left_table, right_table, join_condition,
                                                      left_table_predicate_str, right_table_predicate_str, schema_data)

    # TODO later just use schema data here already, but we still need to update the schema here...
    accuracy_acyclic.extract_vars_to_update_schema(join_query, schema_path)

    args = {"query": join_query, "left_table_alias": left_table, "right_table_alias": right_table,
            "columns_to_compute_norms_for": columns_to_compute_norms_for, "config": config}
    print("args", args)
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
    print(join_query)
    # qualify everything here, as the lpbound framework expects aliases, etc.
    ast = parse_one(join_query)
    # TODO add schema data
    if schema_data is not None:
        relations_schema = schema_data["relations"]
    ast = qualify(ast, quote_identifiers=False,
                  schema=relations_schema)  # TODO edge cases where we need to manually qualify attributes?
    join_query = ast.sql()
    print("qualified query", join_query)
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

sql_storm_semi_query = """SELECT COUNT(*)                AS total_sales,
                                 SUM(ws_ext_sales_price) AS total_revenue,
                                 AVG(ws_quantity)        AS avg_quantity_per_sale
                          FROM web_sales
                          -- WHERE ws_sold_date_sk BETWEEN 2450000 AND 2450500 --# no entries in that range. lowest is 2450816 (on SF=10)
                          WHERE -- ws_sold_date_sk BETWEEN 2450000 AND 2450817
                                -- AND
                                ws_ship_mode_sk IN
                                    -- (SELECT sm_ship_mode_sk FROM ship_mode WHERE sm_type = 'Standard') -- no sm_type 'Standard' either. Could e.g. be 'EXPRESS'
                                (SELECT sm_ship_mode_sk FROM ship_mode WHERE sm_type = 'EXPRESS')
                          GROUP BY ws_ship_mode_sk
--ORDER BY total_revenue DESC;"""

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
    query_output = con.execute(sql_storm_semi_query).fetchall()
    print(query_output)
    con.execute(
        "PRAGMA explain_output = 'optimized_only';")  # TODO check if optimized_only has advantages to physical_only for us
    _, json_str = con.execute("explain (format JSON)" + sql_storm_semi_query).fetchone()
    con.close()
    json_dict = json.loads(json_str)[0]
    pprint.pprint(json_dict)
    columns_to_compute_norms_for = [("WEB_SALES", "ws_ext_sales_price")]
    res = estimate_duckdb_explain_json(json_dict, config, columns_to_compute_norms_for)
    pprint.pprint(res)
