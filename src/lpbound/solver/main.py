from lpbound.acyclic.join_graph.join_graph import JoinGraph

from lpbound.solver.berge_lp_solver import run_berge_lp_solver
from lpbound.solver.basic_lp_solver import run_base_lp_solver
from lpbound.utils.types import DomainSizeStats, Stats, AliasColPair


def run_solver(
        join_graph: JoinGraph,
        statistics_dict: Stats,
        domain_size_statistics: DomainSizeStats,
        method: str = "berge",
        demo_mode: bool = False,
        dump_lp_program_file: str | None = None,
        verbose: bool = False,
        compute_p_norms: bool = False,
        compute_p_norms_fast: bool = False,
        timer=None,
        columns_to_compute_norms_for_to_join_pool: dict[AliasColPair, int] | None = None,
        statistics_conditioned_on_group_by_columns: Stats | None = None,

):
    join_pool_map = join_graph.join_pool_map
    join_pool_alias_map = join_graph.join_pool_alias_map
    aliases = list(join_graph.vertices.keys())

    if method == "berge":
        return run_berge_lp_solver(
            join_pool_map,
            join_pool_alias_map,
            aliases,
            statistics_dict,
            domain_size_statistics,
            demo_mode=demo_mode,
            dump_lp_program_file=dump_lp_program_file,
            verbose=verbose,
            # compute_p_norms=compute_p_norms, #TODO implement
        )
    elif method == "base":
        # makes measuring impact of warm start possible
        disable_warm_start = False
        if compute_p_norms and disable_warm_start:
            p_norms = {}
            for p in range(1, 12):
                solution, _ = run_base_lp_solver(
                    join_pool_map,
                    join_pool_alias_map,
                    aliases,
                    statistics_dict,
                    domain_size_statistics,
                    demo_mode=demo_mode,
                    dump_lp_program_file=dump_lp_program_file,
                    verbose=verbose,
                    compute_p_norms=compute_p_norms,
                    compute_p_norms_fast=compute_p_norms_fast,
                    timer=timer,
                    overwrite_p=p,
                    columns_to_compute_norms_for_to_join_pool=columns_to_compute_norms_for_to_join_pool,
                    statistics_conditioned_on_group_by_columns=statistics_conditioned_on_group_by_columns
                )
                p_norms[p] = solution
            return p_norms[1], p_norms
        else:
            return run_base_lp_solver(
                join_pool_map,
                join_pool_alias_map,
                aliases,
                statistics_dict,
                domain_size_statistics,
                demo_mode=demo_mode,
                dump_lp_program_file=dump_lp_program_file,
                verbose=verbose,
                compute_p_norms=compute_p_norms,
                compute_p_norms_fast=compute_p_norms_fast,
                timer=timer,
                columns_to_compute_norms_for_to_join_pool=columns_to_compute_norms_for_to_join_pool,
                statistics_conditioned_on_group_by_columns=statistics_conditioned_on_group_by_columns
            )
    else:
        raise ValueError(f"Method {method} not supported")
