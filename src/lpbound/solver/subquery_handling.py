from lpbound.acyclic.stat_fetcher.main import fetch_statistics_for_query
from lpbound.solver.main import run_solver
from lpbound.utils.types import AliasColPair

from lpbound.config.lpbound_config import LpBoundConfig

from sqlglot import parse_one, exp
from sqlglot.optimizer.qualify import qualify


def convert_p_norms_to_main_query_names(p_norms, mapping_columns_subquery_to_list_main_query) -> dict[
    AliasColPair, list[float | int]]:
    norms_to_inject = {}
    for col_sub_query, col_main_query_list in mapping_columns_subquery_to_list_main_query.items():
        for col_main_query in col_main_query_list:
            available_p_norms = sorted(list(p_norms[col_sub_query].keys()))
            # Kind of can't generate l0 norm for subquery (yet)
            # For (single attribute) group by queries we know that the group by vars support size is equal to the l1 norm (=cardinality).
            # domain size statistics should be support size (which should also be the l0 norm).

            # use l0 here in case there is a better estimate later on.
            if 0 not in available_p_norms:
                l0 = p_norms[col_sub_query][1]
                p_norms_list = [l0] + [p_norms[col_sub_query][p] for p in available_p_norms]
            else:
                p_norms_list = [p_norms[col_sub_query][p] for p in available_p_norms]

            col_main_query = col_main_query[0].upper(), col_main_query[1].upper()
            norms_to_inject[col_main_query] = p_norms_list
    return norms_to_inject


def estimate_query_with_subqueries(query: str, config: LpBoundConfig, dump_lp_folder: str | None = None, verbose=False,
                                   compute_p_norms: bool = False,
                                   include_stats_conditioned_on_gby: bool = False,
                                   condition_on_single_gby_columns: bool = False,
                                   columns_to_compute_norms_for: list[AliasColPair] | None = None):
    """estimates the cardinality of a query containing a subquery/CTE.
    1. In the main query SQL replace those temp table's names and attributes' names with those of the stub tables inserted into schema/database
    2. estimate p-norms of all subqueries/CTEs
    3. Inject the computed statistics (p-norms) of the subqueries for those stub tables into estimating the main queries' cardinality"""
    query, _, CTE_alias_to_stub_column = _rename_cte_to_stubs(query)  # TODO add schema here, maybe
    # adjusting columns_to_compute_norms_for
    if columns_to_compute_norms_for:
        for i, (alias, column) in enumerate(columns_to_compute_norms_for):
            # TODO check if alias needs renaming? Somehow not?
            column = CTE_alias_to_stub_column[alias.lower()][column]
            new_column_tuple = (alias, column)
            columns_to_compute_norms_for[i] = new_column_tuple

    if verbose:
        print(query)
    p_norms = _estimate_subqueries(query, config, dump_lp_folder, verbose=verbose,
                                   include_stats_conditioned_on_gby=include_stats_conditioned_on_gby,
                                   condition_on_single_gby_columns=condition_on_single_gby_columns)

    norms_to_inject = p_norms
    # remove the CTEs
    ast = parse_one(query)
    with_keyword = "with"
    if "with_" in ast.args:
        with_keyword = "with_"
    ast.args.pop(with_keyword, None)
    # removing aliases
    for alias_node in ast.expressions:
        alias_node.set("alias", "")
    main_query = ast.sql()
    # removing "AS" in the from clause. E.g." title as t" -> "title t", which is the format Lpbound expects
    main_query = main_query.replace(" as ", " ")
    main_query = main_query.replace(" AS ", " ")

    if dump_lp_folder:
        dump_lp_program_file = dump_lp_folder + "main_query.lp"
    else:
        dump_lp_program_file = None

    select_node = parse_one(main_query).find(exp.Select)

    if compute_p_norms:
        if columns_to_compute_norms_for:
            columns_to_compute_norms_for_to_join_pool = {}
        else:
            if select_node.args["expressions"] == [exp.Star()]:
                assert False, "cannot have select * in subquery, need to be able to infer columns_to_compute from select stmt"
            columns_to_compute_norms_for = []
            for alias_node in select_node.args["expressions"]:
                if isinstance(alias_node, exp.Alias):
                    column_node = alias_node.this
                else:
                    assert isinstance(alias_node, exp.Column)
                    column_node = alias_node
                og_table_name = column_node.table
                og_attribute_name = column_node.this.this
                mapping_key = (og_table_name.upper(), og_attribute_name)
                columns_to_compute_norms_for.append(mapping_key)
            columns_to_compute_norms_for_to_join_pool = {}
    else:
        columns_to_compute_norms_for = None
        columns_to_compute_norms_for_to_join_pool = None
    statistics, domain_size_statistics, jg = fetch_statistics_for_query(main_query, config,
                                                                        injected_norms=norms_to_inject,
                                                                        columns_to_compute_norms_for=columns_to_compute_norms_for,
                                                                        output_dict_columns_to_compute_norms_for_to_join_pool=columns_to_compute_norms_for_to_join_pool,
                                                                        include_stats_conditioned_on_gby=include_stats_conditioned_on_gby,
                                                                        condition_on_single_gby_columns=condition_on_single_gby_columns)

    method = "base"  # if jg.is_groupby else "berge" #TODO only use base for now

    card_est, p_norms = run_solver(
        jg,
        statistics,
        domain_size_statistics,
        method=method,
        demo_mode=False,
        dump_lp_program_file=dump_lp_program_file,
        verbose=verbose,
        compute_p_norms=compute_p_norms,
        compute_p_norms_fast=False,
        columns_to_compute_norms_for_to_join_pool=columns_to_compute_norms_for_to_join_pool,
    )

    return card_est, p_norms


def _estimate_subqueries(query: str, config: LpBoundConfig, dump_lp_folder: str | None = None, verbose=False,
                         include_stats_conditioned_on_gby: bool = False,
                         condition_on_single_gby_columns: bool = False) -> \
        dict[tuple[str, str], list[float | int]]:
    """"""
    ast = parse_one(query)
    p_norms = {}

    for CTE in ast.find_all(exp.CTE):
        subquery = CTE.find(exp.Select).sql()
        ast_subquery = parse_one(subquery)
        table_to_its_aliases = {}
        CTE_table_name = CTE.alias
        table_identifier = exp.to_identifier(CTE_table_name)

        table_to_its_aliases[CTE_table_name] = []
        for table in ast.find_all(exp.Table):
            if table.this == table_identifier:
                table_to_its_aliases[CTE_table_name].append(table.alias)

        cur_mapping_columns_subquery_to_list_main_query: dict[AliasColPair, list[AliasColPair]] = {}

        for column in ast.find_all(exp.Column):
            # check for columns that are used in the main query.
            if column.table in table_to_its_aliases[CTE_table_name]:

                for res in ast_subquery.find_all(exp.Alias):
                    if isinstance(res, exp.Alias):
                        if res.alias == column.this.this:
                            og_table_name = res.this.table
                            og_attribute_name = res.this.this.this
                            mapping_key = (og_table_name.upper(), og_attribute_name)
                            tuple_to_add = (column.table.upper(), column.this.this)
                            if mapping_key not in cur_mapping_columns_subquery_to_list_main_query:
                                cur_mapping_columns_subquery_to_list_main_query[mapping_key] = [tuple_to_add]
                            else:
                                cur_mapping_columns_subquery_to_list_main_query[mapping_key].append(tuple_to_add)
        select_node = ast_subquery.find(exp.Select)

        # TODO columns_to_compute_norms_for is currently more of a list of the group_by variables
        # finding group by variables and then removing aliases from select clause # TODO check how this works with select col1, col2, ... ? -> regular select should always be select *. How does that work?
        columns_to_compute_norms_for = []
        for alias_node in select_node.args["expressions"]:
            if isinstance(alias_node, exp.Alias):
                column_node = alias_node.this
            else:
                assert isinstance(alias_node, exp.Column)
                column_node = alias_node

            og_table_name = column_node.table
            og_attribute_name = column_node.this.this
            mapping_key = (og_table_name.upper(), og_attribute_name)
            columns_to_compute_norms_for.append(mapping_key)
            # remove the alias
            alias_node.set("alias", "")

        subquery = ast_subquery.sql()
        # need to replace the select columns entirely if it isn't a group-by query
        if not "distinct" in subquery.lower():
            select_node.set("expressions", [exp.Star()])
            subquery = ast_subquery.sql()
        if dump_lp_folder:
            dump_lp_program_file = dump_lp_folder + "sub_query.lp"
        else:
            dump_lp_program_file = None
        if verbose:
            print(subquery)
        columns_to_compute_norms_for_to_join_pool = {}

        # add norms to inject from prev subqueries
        if p_norms:
            norms_to_inject = p_norms
        else:
            norms_to_inject = None
        statistics, domain_size_statistics, jg = fetch_statistics_for_query(subquery, config,
                                                                            injected_norms=norms_to_inject,
                                                                            columns_to_compute_norms_for=columns_to_compute_norms_for,
                                                                            output_dict_columns_to_compute_norms_for_to_join_pool=columns_to_compute_norms_for_to_join_pool,
                                                                            include_stats_conditioned_on_gby=include_stats_conditioned_on_gby,
                                                                            condition_on_single_gby_columns=condition_on_single_gby_columns)

        method = "base"  # if jg.is_groupby else "berge" #TODO only use base for now
        _, cur_p_norms = run_solver(
            jg,
            statistics,
            domain_size_statistics,
            method=method,
            demo_mode=False,
            dump_lp_program_file=dump_lp_program_file,
            verbose=verbose,
            compute_p_norms=True,
            columns_to_compute_norms_for_to_join_pool=columns_to_compute_norms_for_to_join_pool
        )
        assert cur_p_norms
        converted_p_norms = convert_p_norms_to_main_query_names(cur_p_norms,
                                                                cur_mapping_columns_subquery_to_list_main_query)
        p_norms.update(converted_p_norms)
    return p_norms


def _rename_cte_to_stubs(query: str, schema_data=None):
    """"""
    ast = parse_one(query)
    if schema_data is not None:
        schema_data = schema_data["relations"]
    ast = qualify(ast, quote_identifiers=False, schema=schema_data)

    CTE_to_stub = {}
    cur_stub = 0
    cur_column_stub = 0
    CTE_alias_to_stub_column = {}
    table_to_its_aliases = {}

    # finding all CTE names and aliases and assigning them stub tables/columns. Conveniently for TPC all CTEs' attributes get aliases
    for CTE in ast.find_all(exp.CTE):
        table_name = CTE.alias
        table_identifier = exp.to_identifier(table_name)
        stub_table_name = "stub_table_" + str(cur_stub)
        stub_table_identifier = exp.to_identifier(stub_table_name)
        CTE_to_stub[table_name] = stub_table_name
        cur_stub += 1

        table_to_its_aliases[table_name] = []
        for table in ast.find_all(exp.Table):
            if table.this == table_identifier:
                table_to_its_aliases[table_name].append(table.alias)

        # renaming the CTE
        CTE.set("alias", stub_table_identifier)

        # renaming all usages of the CTE
        for table_occurrence in ast.find_all(exp.Table):
            if table_occurrence.this == table_identifier:
                table_occurrence.set("this", stub_table_identifier)

        CTE_alias_to_stub_column[table_name] = {}
        all_aliases = list(CTE.find(exp.Select).find_all(exp.Alias))

        for attr_alias in all_aliases:
            given_alias = attr_alias.alias
            alias_identifier = exp.to_identifier(given_alias)
            # TODO should make more clear what exactly is fetched by each call (.this/.alias/.this.this/etc.) in this function (all functions with sqlglot ast)

            assert cur_column_stub < 10
            stub_attribute_name = "stub_attribute_" + str(cur_column_stub)
            stub_identifier = exp.to_identifier(stub_attribute_name)

            CTE_alias_to_stub_column[table_name][given_alias] = stub_attribute_name
            cur_column_stub += 1

            # renaming the attribute alias
            attr_alias.set("alias", stub_identifier)

            # renaming all usages of the attribute in the other sub-/main-queries
            main_query_ast = ast
            with_keyword = "with"
            if "with_" in main_query_ast.args:
                with_keyword = "with_"
            subquery_ast = main_query_ast.args.pop(with_keyword, None)

            # renaming in main query
            for attribute_occurrence in main_query_ast.find_all(exp.Column):
                if attribute_occurrence.this == alias_identifier and attribute_occurrence.table in table_to_its_aliases[
                    table_name]:
                    attribute_occurrence.this.set("this", stub_identifier)

            # renaming in other subqueries
            for other_CTE in subquery_ast.find_all(exp.CTE):
                if other_CTE.alias != CTE.alias:
                    for attribute_occurrence in other_CTE.find_all(exp.Column):
                        if attribute_occurrence.this == alias_identifier and attribute_occurrence.table in \
                                table_to_its_aliases[table_name]:
                            attribute_occurrence.this.set("this", stub_identifier)
            with_keyword = "with"
            if "with_" in main_query_ast.args:
                with_keyword = "with_"
            main_query_ast.set(with_keyword, subquery_ast)
            ast = main_query_ast
    return ast.sql(), CTE_to_stub, CTE_alias_to_stub_column
