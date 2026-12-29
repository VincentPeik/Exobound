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
        columns_to_compute_norms_for_to_join_pool: dict[AliasColPair, int] | None = None,
        # TODO could leave out the to_join_pool part if we reuse the reg. join_pool_map? Some lower-vs upper case problems there. Otherwise, doable.
        join_pool_domain_size=None
) -> tuple[float, dict[AliasColPair, dict[int, float]]]:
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
        print("statistics_dict", statistics_dict)

    # add statistics inequalities
    add_statistics_inequalities(
        solver,
        lp_variables,
        statistics_dict,
        join_pool_map,
        join_pool_alias_map,
        verbose=verbose,
        columns_to_compute_norms_for_to_join_pool=columns_to_compute_norms_for_to_join_pool
    )

    if domain_size_statistics:
        add_domain_size_inequalities(
            solver,
            lp_variables,
            domain_size_statistics,
            verbose=verbose,
            columns_to_compute_norms_for_to_join_pool=columns_to_compute_norms_for_to_join_pool,
        )
        # update the objective entropy to be only the groupby variables
        objective_entropy = get_groupby_objective_entropy(domain_size_statistics)

    if verbose:
        print("----> objective entropy: ", objective_entropy)

    if not compute_p_norms:
        solver.Maximize(lp_variables[objective_entropy])

        if dump_lp_program_file:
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
            solution_cardinality = solver.Objective().Value()
            if verbose:
                print("\nConstraints used in the optimal solution:")
                for constraint in solver.constraints():
                    dual_value = constraint.dual_value()
                    if dual_value > 0:
                        print(f"{constraint.name()}: dual value = {dual_value}")
                print(f"solution: {2 ** solution_cardinality}")
        else:
            solution_cardinality = np.inf

        if demo_mode:
            # return the active constraints
            active_constraints = []
            for constraint in solver.constraints():
                dual_value = constraint.dual_value()
                if dual_value > 0:
                    active_constraints.append((constraint.name(), dual_value))
            return 2 ** solution_cardinality, active_constraints

    if compute_p_norms or compute_p_norms_fast:
        assert columns_to_compute_norms_for_to_join_pool, "Need to specify columns to compute the norms for"

        if domain_size_statistics:
            is_groupby = True
        else:
            is_groupby = False

        if compute_p_norms and dump_lp_program_file:
            lp_norm_dump_folder = dump_lp_program_file.replace(".lp", "_norms")
            os.makedirs(lp_norm_dump_folder, exist_ok=True)

        p_norms: dict[AliasColPair, dict[int, float]] = {}  # column -> p -> norm

        # TODO also get this from the LPBound config or another function argument?
        if overwrite_p:
            ps_to_compute = [overwrite_p]
        else:
            ps_to_compute = range(0, 11 + 1)

        if is_groupby:
            groupby_pools = columns_to_compute_norms_for_to_join_pool.values()  # TODO assumes all group_by vars get added to compute norms for
            sorted_groupby_pools = sorted(list(set(groupby_pools)))
            combined_gby_var = "_".join([str(pool) for pool in sorted_groupby_pools])  # e.g. 2_3_4

            # objective_entropy += "_" + combined_gby_var  # e.g. _0T_0MC_2_3_4

            # objective_entropy += "_" + target_var
            objective_entropy = combined_gby_var

            if verbose:
                print("updated objective entropy:", objective_entropy)

        for col_to_compute_for in columns_to_compute_norms_for_to_join_pool.keys():
            p_norms[col_to_compute_for] = {}

            target_var = str(columns_to_compute_norms_for_to_join_pool[col_to_compute_for])

            for p in ps_to_compute:
                if compute_p_norms:
                    if p == 0:
                        if join_pool_domain_size:
                            # TODO double check that join_pool_domain_size also gets computed for injected norms
                            table, column = col_to_compute_for
                            key = (table, column.upper())
                            cur_pool_id = join_pool_map[key]
                            min_l0 = join_pool_domain_size[cur_pool_id]  # TODO take min with l1 as well
                            p_norms[col_to_compute_for][
                                p] = min_l0  # TODO: double check if exponent-ing here would be needed
                            continue  # TODO check that it is fine that we are kind of skipping the regular solving and processing part
                        # TODO if it is the join column take the min of the 2 joining columns, otherwise just pass the l0
                        #  -> maybe can get the l0s from the join graph (also with the fake join pools for extra col_to_comp_norms)
                        else:
                            # max h(join_var)
                            solver.Maximize(lp_variables[target_var])
                    elif p == 11:  # l_inf norm
                        # max h(All_vars) - h(join_var)
                        solver.Maximize(lp_variables[objective_entropy] - lp_variables[target_var])
                    else:
                        # max h(All_vars) - (p-1)/p h(join_var)
                        solver.Maximize(lp_variables[objective_entropy] - (p - 1) / p * lp_variables[target_var])
                    time_before = time.perf_counter()

                    status = solver.Solve()

                    if timer:
                        time_after = time.perf_counter()
                        timer.add_time(time_after - time_before)

                    assert status == pywraplp.Solver.OPTIMAL

                    if status == pywraplp.Solver.OPTIMAL:
                        solution = float(solver.Objective().Value())
                        p_norms[col_to_compute_for][p] = 2 ** solution

                        if verbose:
                            print(f"\nConstraints used in the optimal solution for l{p}-norm:")
                            for constraint in solver.constraints():
                                dual_value = constraint.dual_value()
                                if dual_value > 0:
                                    print(f"{constraint.name()}: dual value = {dual_value}")
                            print(f"solution: {2 ** solution}")

                    if dump_lp_program_file:
                        # dump LP to into a separate folder, one file for each p
                        with open(lp_norm_dump_folder + "/l" + str(p) + "_norm.lp", "w") as f:
                            lp_object = solver.ExportModelAsLpFormat(False)
                            lp_string = str(lp_object)  # Convert SwigPyObject to string
                            f.write(lp_string)
                # TODO can add domain size statistics as well?
                elif compute_p_norms_fast:
                    # reusing the solutions from the main(base LpBound) LP for the cardinality (l1-norm)
                    time_before = time.perf_counter()

                    if p == 0:
                        if join_pool_domain_size:
                            table, column = col_to_compute_for
                            key = (table, column.upper())
                            cur_pool_id = join_pool_map[key]
                            min_l0 = join_pool_domain_size[cur_pool_id]
                            p_norms[col_to_compute_for][p] = min_l0
                            continue
                        else:
                            norm_estimate = lp_variables[target_var].solution_value()
                    elif p == 11:  # l_inf norm
                        norm_estimate = lp_variables[objective_entropy].solution_value() - lp_variables[
                            target_var].solution_value()
                    else:
                        norm_estimate = lp_variables[objective_entropy].solution_value() - (p - 1) / p * \
                                        lp_variables[target_var].solution_value()

                    p_norms[col_to_compute_for][p] = 2 ** norm_estimate

                    if timer:
                        time_after = time.perf_counter()
                        timer.add_time(time_after - time_before)

                if compute_p_norms and verbose:
                    print(
                    f"value of new pool({target_var}) for {str(col_to_compute_for)}: {lp_variables[target_var].solution_value()}")

    if compute_p_norms or compute_p_norms_fast:
        if verbose:
            print("resulting p-norms", p_norms)

        one_column = list(p_norms.keys())[0]
        if overwrite_p:
            return p_norms[one_column][overwrite_p], {}

        solution_cardinality = p_norms[one_column][1]
        return solution_cardinality, p_norms  # TODO check output type change. conflicting with demo_mode which outputs "active_constraints"
    else:
        return 2 ** solution_cardinality, {}
