import os

import numpy as np
from ortools.linear_solver import pywraplp

from lpbound.solver.all_combination_lp_variables import create_and_get_lp_variables
from lpbound.solver.basic_shannon_inequalities import (
    add_basic_shannon_monotonicity_inequalities,
    add_basic_shannon_submodularity_inequalities,
)
from lpbound.solver.statistics_inequalities import (
    add_domain_size_inequalities,
    add_statistics_inequalities,
    get_groupby_objective_entropy,
)
from lpbound.utils.types import DomainSizeStats, Stats, AliasColPair
import time

def run_base_lp_solver(
        join_pool_map: dict[AliasColPair, int],
        join_pool_alias_map: dict[str, list[int]],
        aliases: list[str],
        statistics_dict: Stats,
        domain_size_statistics: DomainSizeStats,
        demo_mode: bool = False,
        dump_lp_program_file: str | None = None,
        verbose: bool = False,
        compute_p_norms: bool = False,
        compute_p_norms_fast: bool = False,
        timer=None,
        overwrite_p=None,
        var_to_compute_norms_for: AliasColPair | None = None
) -> tuple[float, dict[int, float]]:
    # initialize solver and create variables for the lp program
    solver = pywraplp.Solver.CreateSolver("GLOP")

    # add constraints
    lp_variables, objective_entropy, entropy_variables_combinations = create_and_get_lp_variables(
        solver,
        set(join_pool_map.values()),
        aliases,
        verbose=False
    )

    add_basic_shannon_monotonicity_inequalities(
        solver,
        lp_variables,
        entropy_variables_combinations,
        verbose=False,
    )
    add_basic_shannon_submodularity_inequalities(
        solver,
        lp_variables,
        entropy_variables_combinations,
        verbose=False,
    )
    if verbose:
        print(statistics_dict)
    # add statistics inequalities
    add_statistics_inequalities(
        solver,
        lp_variables,
        statistics_dict,
        join_pool_map,
        join_pool_alias_map,
        verbose=verbose, # TODO should be verbose=verbose in general; for debugging maybe verbose=True
    )

    if domain_size_statistics:
        add_domain_size_inequalities(
            solver,
            lp_variables,
            domain_size_statistics,
            verbose=verbose,
        )
        # update the objective entropy to be only the groupby variables
        objective_entropy = get_groupby_objective_entropy(domain_size_statistics)

    if verbose:
        print("----> objective entropy: ", objective_entropy)

    # TODO maybe also build some framework kind of thing for measuring the delay this causes.

    # TODO for later maybe: need one set of lp norms per join variable in the output. In general how do multiple join
    #  variables get handled in the LP? Currently getting one variable per relation? (I guess the join pools also add extra variables
    if compute_p_norms:
        if dump_lp_program_file:
            lp_norm_dump_folder = dump_lp_program_file.replace(".lp", "_norms")
            os.makedirs(lp_norm_dump_folder, exist_ok=True)

        join_pool_ids = set(join_pool_map.values())

        p_norms = {}  # TODO should be a dict[dict[int|str],float], i.e.: join_id -> p -> norm. currently just p -> norm
        for join_id in join_pool_ids:
            # TODO compute norms for another type of set instead of join_pool_ids, like either the group_by vars or the number of added pools or
            #  some set passed to the function (tbf the number of added join pools probably also needs to be passed to this function)

            if var_to_compute_norms_for:
                var_to_compute_norms_for = str(max(join_pool_ids))
            else:
                var_to_compute_norms_for = str(join_id)

            if overwrite_p:
                ps_to_compute = [overwrite_p]
            else:
                ps_to_compute = range(1, 11 + 1)

            for p in ps_to_compute:  # TODO also get this from the LPBound config or another function argument?
                if overwrite_p is not None:
                    p = overwrite_p
                if p == 11:  # l_inf norm
                    # max h(All_vars) - h(join_var)
                    solver.Maximize(lp_variables[objective_entropy] - lp_variables[var_to_compute_norms_for])
                else:
                    # max h(All_vars) - (p-1)/p h(join_var)
                    solver.Maximize(
                        lp_variables[objective_entropy] - (p - 1) / p * lp_variables[var_to_compute_norms_for])
                time_before = time.perf_counter()

                status = solver.Solve()

                if timer:
                    time_after = time.perf_counter()
                    timer.add_time(time_after - time_before)

                if status == pywraplp.Solver.OPTIMAL:
                    solution = float(solver.Objective().Value())
                    p_norms[p] = 2 ** solution

                if dump_lp_program_file:
                    # dump LP to into a separate folder, one file for each p
                    with open(lp_norm_dump_folder + "/l" + str(p) + "_norm.lp", "w") as f:
                        lp_object = solver.ExportModelAsLpFormat(False)
                        lp_string = str(lp_object)  # Convert SwigPyObject to string
                        f.write(lp_string)
            # TODO can add domain size statistics as well?

    solver.Maximize(lp_variables[objective_entropy])

    if dump_lp_program_file:
        with open(dump_lp_program_file, "w") as f:
            lp_object = solver.ExportModelAsLpFormat(False)
            lp_string = str(lp_object)  # Convert SwigPyObject to string
            with open(dump_lp_program_file, "w") as f:
                f.write(lp_string)

    time_before = time.perf_counter()
    status = solver.Solve()
    if timer:
        time_after = time.perf_counter()
        timer.add_time(time_after - time_before)

    if status == pywraplp.Solver.OPTIMAL:
        solution = solver.Objective().Value()
        if verbose:
            print("\nConstraints used in the optimal solution:")
            for constraint in solver.constraints():
                dual_value = constraint.dual_value()
                if dual_value > 0:
                    print(f"{constraint.name()}: dual value = {dual_value}")
            print(f"solution: {2 ** solution}")
    else:
        solution = np.inf

    if demo_mode:
        # return the active constraints
        active_constraints = []
        for constraint in solver.constraints():
            dual_value = constraint.dual_value()
            if dual_value > 0:
                active_constraints.append((constraint.name(), dual_value))
        return 2 ** solution, active_constraints

    if compute_p_norms_fast:
        # reusing the solutions from the main(base LpBound) LP for the cardinality (l1-norm)
        time_before = time.perf_counter()

        p_norms = {}
        join_pool_ids = set(join_pool_map.values())
        for join_id in join_pool_ids:
            if var_to_compute_norms_for:
                var_to_compute_norms_for = str(max(join_pool_ids))
            else:
                var_to_compute_norms_for = str(join_id)

            for p in list(range(1, 11 + 1)):
                if p == 11:  # l_inf norm
                    norm_estimate = lp_variables[objective_entropy].solution_value() - lp_variables[
                        var_to_compute_norms_for].solution_value()
                    p_norms[p] = 2 ** norm_estimate
                else:
                    norm_estimate = lp_variables[objective_entropy].solution_value() - (p - 1) / p * lp_variables[
                        var_to_compute_norms_for].solution_value()
                    p_norms[p] = 2 ** norm_estimate
        if timer:
            time_after = time.perf_counter()
            timer.add_time(time_after - time_before)

    if var_to_compute_norms_for and verbose:
        print(
            f"value of new pool({var_to_compute_norms_for}): {lp_variables[var_to_compute_norms_for].solution_value()}")

    if compute_p_norms or compute_p_norms_fast:
        return 2 ** solution, p_norms  # TODO check output type change. conflicting with demo_mode which outputs "active_constraints"
    else:
        return 2 ** solution, {}
