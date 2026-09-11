# pyright: reportMissingTypeStubs=false, reportOperatorIssue=false
# pyright: reportUnknownVariableType=information, reportUnknownMemberType=information, reportUnknownArgumentType=information

from ortools.linear_solver import pywraplp
import numpy as np

from lpbound.solver.solver_utils import entropy
from lpbound.utils.types import DomainSizeStats, Stats, AliasColPair


def add_statistics_inequalities(
        solver: pywraplp.Solver,
        lp_variables: dict[str, pywraplp.Variable],
        statistics_dict: Stats,  # [(alias, join_column)] -> [lp_norm]
        join_pool_map: dict[AliasColPair, int],
        join_pool_alias_map: dict[str, list[int]],
        verbose: bool = False,
        use_conditioned_on_group_by_statistics: bool = False,
        columns_to_compute_norms_for_to_join_pool=None,
):
    counter = 1  # TODO fix the counter somehow or rename the statistics...

    for key, norms in statistics_dict.items():
        alias, join_column = key
        pool_id = join_pool_map[(alias, join_column)]
        alias_pool_ids = join_pool_alias_map[alias]

        # The entropy of the entire table, e.g. "T.*"
        alias_star_entropy = entropy([str(pool_id) for pool_id in alias_pool_ids] + [f"0{alias}"])
        conditioned_on_var_entropy = alias_star_entropy
        join_variable_entropy = str(pool_id)

        if use_conditioned_on_group_by_statistics and columns_to_compute_norms_for_to_join_pool:
            # TODO check that all group by vars are in there? # -> fixed(?): only generate statistics if there are actually group by variables

            group_by_columns = [col for (alias_key, col) in columns_to_compute_norms_for_to_join_pool.keys() if
                                alias_key == alias]
            if len(group_by_columns) == 0:
                # no group by columns on this table alias
                continue
            group_by_pool_ids = [columns_to_compute_norms_for_to_join_pool[(alias, gby_col)] for gby_col in
                                 group_by_columns]
            group_by_vars_entropy = entropy([str(pool_id) for pool_id in group_by_pool_ids])
            conditioned_on_var_entropy = group_by_vars_entropy

            if verbose:
                print("using statics of degree sequences conditioned on the group by columns")

        if verbose:
            print("")
            if use_conditioned_on_group_by_statistics:
                print(
                    "group_by_vars_entropy: {conditioned_on_var_entropy}, join_variable_entropy: {join_variable_entropy}")
            else:
                print(
                    f"alias_star_entropy: {conditioned_on_var_entropy}, join_variable_entropy: {join_variable_entropy}")

        statistics_ineq_type = "Statistics Ineq. cond. on gby" if use_conditioned_on_group_by_statistics else "Statistics Ineq."

        for p, norm in enumerate(norms):
            if p == 0:  # skip l0 norm
                continue

            if p == len(norms) - 1:  # linf norm
                constraint, contraint_id = (
                    lp_variables[conditioned_on_var_entropy] - lp_variables[join_variable_entropy] <= np.log2(
                        float(norm)),
                    f"{statistics_ineq_type} {counter}: h({conditioned_on_var_entropy}) - h({join_variable_entropy}) <= log2({norm}) | inf | {alias}.{join_column}",
                )
                if verbose:
                    print(
                        f"{statistics_ineq_type} {counter}: h({conditioned_on_var_entropy}) - h({join_variable_entropy}) <= log2({norm})"
                    )
                solver.Add(constraint, contraint_id)
            else:  # l1, l2, ...
                constraint, contraint_id = (
                    p * lp_variables[conditioned_on_var_entropy] - (p - 1) * lp_variables[join_variable_entropy]
                    <= p * np.log2(float(norm)),
                    f"{statistics_ineq_type} {counter}: {p} * h({conditioned_on_var_entropy}) - {p - 1} * h({join_variable_entropy}) <= {p} * log2({norm}) | {p} | {alias}.{join_column}",
                )
                if verbose:
                    print(
                        f"{statistics_ineq_type} {counter}: {p} * h({conditioned_on_var_entropy}) - {p - 1} * h({join_variable_entropy}) <= {p} * log2({norm})"
                    )
                solver.Add(constraint, contraint_id)

            counter += 1


def add_domain_size_inequalities(
        solver: pywraplp.Solver,
        lp_variables: dict[str, pywraplp.Variable],
        domain_size_statistics: DomainSizeStats,
        verbose: bool = False,
        columns_to_compute_norms_for_to_join_pool: dict[AliasColPair, int] | None = None,
):
    """
    Add domain size inequalities to the solver.
    h(groupby_vars) <= log2(domain_size)
    """
    counter = 1

    for alias, domain_size in domain_size_statistics.items():

        matching_gby_pools = []
        if columns_to_compute_norms_for_to_join_pool is not None:
            for col_alias, groupby_col in columns_to_compute_norms_for_to_join_pool.keys():
                if col_alias == alias:
                    # TODO currently assuming all groupby vars are getting passed and only 1 groupby var per table
                    pool_id = columns_to_compute_norms_for_to_join_pool[(col_alias, groupby_col)]
                    matching_gby_pools.append(str(pool_id))
        if matching_gby_pools:
            groupby_vars_entropy = entropy(
                [f"0{alias}"] + matching_gby_pools)  # TODO could be just the pool_ids or also f"0{alias}" + pool_ids
        else:
            groupby_vars_entropy = entropy([f"0{alias}"])

        constraint, contraint_id = (
            lp_variables[groupby_vars_entropy] <= np.log2(float(domain_size)),
            f"Domain Size Ineq. {counter}: h({groupby_vars_entropy}) <= log2({domain_size}) | inf | {alias}.*",
        )
        if verbose:
            print(f"Domain Size Ineq. {counter}: h({groupby_vars_entropy}) <= log2({domain_size})")

        solver.Add(constraint, contraint_id)
        counter += 1


def get_groupby_objective_entropy(
        domain_size_statistics: DomainSizeStats,
) -> str:
    """
    Get the groupby objective entropy.
    """
    groupby_vars = [f"0{alias}" for alias in domain_size_statistics.keys()]
    return entropy(groupby_vars)
