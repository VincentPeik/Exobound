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
        var_to_compute_norms_for: AliasColPair | None = None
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
        # TODO enable/disable for basically disabling warm start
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
                    var_to_compute_norms_for=var_to_compute_norms_for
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
                        var_to_compute_norms_for=var_to_compute_norms_for
                    )
    else:
        raise ValueError(f"Method {method} not supported")
