# SPDX-FileCopyrightText: 2026 Carlos M. Fonseca <cmfonsec@dei.uc.pt>
#
# SPDX-License-Identifier: Apache-2.0

import random, time, operator

def random_construction(problem, solution=None, verbose=False):
    """
    Random construction based on move sampling or move enumeration.
    """
    if solution is None:
        solution = problem.empty_solution()
    if verbose:
        print(f"lb = {solution.lower_bound()}")
    constr_rule = problem.construction_neighbourhood()
    if 'random_move' in dir(constr_rule):
        move = constr_rule.random_move(solution)
        while move is not None:
            solution = move.apply_move(solution)
            if verbose:
                print(f"lb = {solution.lower_bound()}")
            move = constr_rule.random_move(solution)
    else:
        move_list = list(constr_rule.moves(solution))
        while len(move_list) != 0:
            move = random.choice(move_list)
            solution = move.apply_move(solution)
            if verbose:
                print(f"lb = {solution.lower_bound()}")
            move_list = list(constr_rule.moves(solution))
    return solution

def greedy_construction(problem, solution=None, verbose=False):
    """
    Greedy construction with random tie-breaking.
    """
    constr_rule = problem.construction_neighbourhood()
    if solution is None:
        solution = problem.empty_solution()
    if verbose:
        print(f"lb = {solution.lower_bound()}")
    move_iter = iter(constr_rule.moves(solution))
    move = next(move_iter, None)
    while move is not None:
        nbest = 1
        best_move = move
        best_incr = move.lower_bound_increment(solution)
        for move in move_iter:
            incr = move.lower_bound_increment(solution)
            if incr < best_incr:
                nbest = 1
                best_move = move
                best_incr = incr
            elif incr == best_incr: # Random tie-breaking
                nbest += 1
                if random.random() < 1/nbest:
                    best_move = move
        solution = best_move.apply_move(solution)
        if verbose:
            print(f"lb = {solution.lower_bound()}")
        move_iter = iter(constr_rule.moves(solution))
        move = next(move_iter, None)
    return solution

def random_destruction(problem, solution, steps=-1, verbose=False):
    """
    Random destruction.
    """
    nbhood = problem.destruction_neighbourhood()
    if verbose:
        print(f"lb = {solution.lower_bound()}")
    move = nbhood.random_move(solution)
    while move is not None and steps != 0:
        solution = move.apply_move(solution)
        if verbose:
            print(f"lb = {solution.lower_bound()}")
        steps -= 1
        move = nbhood.random_move(solution)
    return solution

def greedy_randomised_adaptive_construction(problem, solution=None, alpha=0):
    constr_rule = problem.construction_neighbourhood()
    if solution is None:
        solution = problem.empty_solution()
    candidate_list = [ (move.lower_bound_increment(solution), move)
                                        for move in constr_rule.moves(solution) ]
    while len(candidate_list) != 0:
        incr_min = min(incr for incr, move in candidate_list)
        incr_max = max(incr for incr, move in candidate_list)
        thresh = incr_min + alpha * (incr_max - incr_min)
        rcl = [move for incr, move in candidate_list if incr <= thresh]
        solution = random.choice(rcl).apply_move(solution)
        candidate_list = [ (move.lower_bound_increment(solution), move)
                                        for move in constr_rule.moves(solution) ]
    return solution

def grasp(problem, budget, alpha=0, verbose=False):
    """
    GRASP - Greedy randomised adpative searc procedure (without local search)
    """
    start = time.perf_counter()
    best_solution = greedy_randomised_adaptive_construction(problem, alpha=alpha)
    best_obj_value = best_solution.objective_value()
    while time.perf_counter() - start < budget:
        solution = greedy_randomised_adaptive_construction(problem, alpha=alpha)
        obj_value = solution.objective_value()
        if obj_value < best_obj_value:
            best_solution, best_obj_value = solution, obj_value
            if verbose:
                print(f"ov = {solution.objective_value()}")
    return best_solution

def beam_search(prob, bw=10, verbose=False):
    constr_rule = prob.construction_neighbourhood()
    solution = prob.empty_solution()
    obj = solution.objective_value()
    best, bestobj = (solution if obj is not None else None, obj)
    L0 = [(solution.lower_bound(), solution)]  # root node
    if verbose:
        print(f"lb = {solution.lower_bound()}")
    while True:
        L1 = []
        for lb, s in L0:                # breadth-first search
            for mv in constr_rule.moves(s):
                L1.append((lb + mv.lower_bound_increment(s), s, mv))
        if len(L1) == 0:
            if verbose:
                print(f"ov = {best.objective_value()}")
            return best
        L1.sort(key=operator.itemgetter(0))
        if verbose:
            print(f"lb = {L1[0][0]}")
        L0 = []
        for lb, s, mv in L1[:bw]:        # next level
            s = mv.apply_move(s.copy_solution())
            obj = s.objective_value()
            if  bestobj is None or obj is not None and obj < bestobj:
                best, bestobj = s, obj
            L0.append((lb, s))

def _greedy_rtb_steps(nbhood, solution, maxsteps=None):
    steps = 0
    move_iter = iter(nbhood.moves(solution))
    move = next(move_iter, None)
    while move is not None and (maxsteps is None or steps < maxsteps):
        n_best = 1
        best_move = move
        best_incr = move.lower_bound_increment(solution)
        for move in move_iter:
            incr = move.lower_bound_increment(solution)
            if incr < best_incr:
                n_best = 1
                best_move = move
                best_incr = incr
            elif incr == best_incr: # Random tie breaking
                n_best += 1
                if random.random() < 1/n_best:
                    best_move = move
        solution = best_move.apply_move(solution)
        steps += 1
        move_iter = iter(nbhood.moves(solution))
        move = next(move_iter, None)
    return solution, steps

def _random_steps(nbhood, solution, maxsteps=None):
    steps = 0
    move = nbhood.random_move(solution)
    while move is not None and (maxsteps is None or steps < maxsteps):
        solution = move.apply_move(solution)
        steps += 1
        move = nbhood.random_move(solution)
    return solution, steps

def iterated_greedy(problem, n, frac=.5, verbose=False):
    c_rule = problem.construction_neighbourhood()
    d_rule = problem.destruction_neighbourhood()
    # Initial solution
    solution = problem.empty_solution()
    solution, size = _greedy_rtb_steps(c_rule, solution)
    if verbose:
        print(f"ov = {solution.objective_value()}")
    best_objective = solution.objective_value()
    best_solution = solution.copy_solution()
    for i in range(n):
        # Destruction step
        solution, steps = _random_steps(d_rule, solution, frac * size)
        size -= steps
        # Construction step
        solution, steps = _greedy_rtb_steps(c_rule, solution)
        size += steps
        # Acceptance step
        objective_value = solution.objective_value()
        if objective_value < best_objective:
            if verbose:
                print(f"ov = {solution.objective_value()}")
            best_objective = solution.objective_value()
            best_solution = solution.copy_solution()
        elif objective_value > best_objective:
            solution = best_solution.copy_solution()
    return best_solution

def best_improvement(problem, solution=None, verbose=False):
    # If given a solution, modifies it in place and returns a reference to it
    # With random tie breaking
    local_nbhood = problem.local_neighbourhood()
    if solution is None:
        solution = problem.random_solution()
    if verbose:
        print(f"ov = {solution.objective_value()}")
    move_iter = iter(local_nbhood.moves(solution))
    move = next(move_iter, None)
    while move is not None:
        nbest = 1
        best_move = move
        best_incr = move.objective_value_increment(solution)
        for move in move_iter:
            incr = move.objective_value_increment(solution)
            if incr < best_incr:
                nbest = 1
                best_move = move
                best_incr = incr
            elif incr == best_incr: # Random tie-breaking
                nbest += 1
                if random.random() < 1/nbest:
                    best_move = move
        if best_incr < 0:
            solution = best_move.apply_move(solution)
            if verbose:
                print(f"ov = {solution.objective_value()}")
            move_iter = iter(local_nbhood.moves(solution))
        move = next(move_iter, None)
    return solution

def first_improvement(problem, solution=None, verbose=False):
    # If given a solution, modifies it in place and returns a reference to it
    local_nbhood = problem.local_neighbourhood()
    if solution is None:
        solution = problem.random_solution()
    if verbose:
        print(f"ov = {solution.objective_value()}")
    move_iter = iter(local_nbhood.random_moves_without_replacement(solution))
    move = next(move_iter, None)
    while move is not None:
        incr = move.objective_value_increment(solution)
        if incr < 0:
            solution = move.apply_move(solution)
            if verbose:
                print(f"ov = {solution.objective_value()}")
            move_iter = iter(local_nbhood.random_moves_without_replacement(solution))
        move = next(move_iter, None)
    return solution

def ils(problem, solution=None, n=1000, alpha=1.2, rule=5, verbose=False):
    p_rule = problem.local_neighbourhood() # Alternatively, perturbation_neighbourhood()
    if solution is None:
        solution = problem.random_solution()
    solution = first_improvement(problem, solution)
    best_obj = solution.objective_value()
    best_sol = solution.copy_solution()
    # Experimental
    beta = alpha ** (-1/(rule-1))
    kick = 0.5
    if verbose:
        print(f"{0:6} {1+kick: 8.3f} {best_obj:10}")
    for i in range(1, n):
        if verbose:
            print(f"{i:6} {1+kick: 8.3f}", end='\r')
        # Perturbation step
        for _ in range(int(1+kick)):
            solution = p_rule.random_move(solution).apply_move(solution)
        # Improvement step
        solution = first_improvement(problem, solution)
        # Acceptance step (simple)
        obj_value = solution.objective_value()
        if obj_value <= best_obj:
            if verbose and obj_value < best_obj:
                print(f"{i:6} {1+kick: 8.3f} {obj_value:10}")
            best_obj = obj_value
            best_sol = solution.copy_solution()
            kick *= alpha
        else:
            solution = best_sol.copy_solution()
            kick *= beta
    if verbose:
        print(f"{'':40}")
    return best_sol

