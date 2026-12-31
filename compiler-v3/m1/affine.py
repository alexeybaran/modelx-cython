"""Schedule and verify scalar monthly reads with constant signed offsets."""


def _graph(cells, outputs):
    names, outputs = list(cells), list(outputs)
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("invalid affine Cell name")
    index = {name: i for i, name in enumerate(names)}
    if any(not isinstance(name, str) or name not in index for name in outputs):
        raise ValueError("unknown affine output")
    edges = []
    for consumer, name in enumerate(names):
        for producer, offset in cells[name]:
            if not isinstance(producer, str) or producer not in index:
                raise ValueError(f"unknown producer {producer!r} for {name}")
            if type(offset) is not int:
                raise ValueError(f"noninteger offset for {name} reading {producer}")
            edges.append((index[producer], consumer, offset))
    return names, edges, outputs


def _set(isl, variables, constraints):
    condition = " : " + " and ".join(constraints) if constraints else ""
    return isl.Set.read_from_str(isl.DEFAULT_CONTEXT, f"{{ [{', '.join(variables)}]{condition} }}")


def _minimum(isl, region):
    point = region.lexmin().sample_point()
    if point.is_void():
        raise ValueError("impossible affine cycle")
    dim = isl.dim_type.set
    return [point.get_coordinate_val(dim, i).to_python() for i in range(region.dim(dim))]


def _delays_and_history(isl, size, edges):
    delays = [f"d{i}" for i in range(size)]
    history = [f"h{i}" for i in range(size)]
    variables = delays + history
    constraints = [f"{variable} >= 0" for variable in variables]
    for producer, consumer, offset in edges:
        gap = f"d{consumer} - d{producer} - ({offset})"
        constraints.extend((f"{gap} >= 0", f"h{producer} >= {gap}"))
    # Lexicographic minimization first fixes the least nonnegative delay
    # vector, then picks each producer's largest required tick gap.
    values = _minimum(isl, _set(isl, variables, constraints))
    return values[:size], values[size:]


def _order(isl, size, edges, delays):
    phases = [f"p{i}" for i in range(size)]
    constraints = [f"{phase} >= 0" for phase in phases]
    for producer, consumer, offset in edges:
        if delays[consumer] - delays[producer] == offset:
            constraints.append(f"p{consumer} > p{producer}")
    region = _set(isl, phases, constraints)
    pending, order = dict.fromkeys(range(size)), []
    for position in range(size):
        values = _minimum(isl, region)
        # Every pending phase at the current lower bound is a legal next Cell.
        # Keep source order among them, then advance the bound on the others.
        choice = next(i for i in pending if values[i] == position)
        order.append(choice)
        del pending[choice]
        bounds = [f"p{i} >= {position + 1}" for i in pending]
        if bounds:
            region = region.intersect(_set(isl, phases, bounds))
    return order


def solve(cells, outputs):
    """Prepare a JSON-compatible schedule for every supplied Cell.

    Read pairs are (producer, offset), with offset added to the consumer's
    logical month. A Cell at month t executes at tick t + delays[Cell].
    History depths count elapsed ticks, and zero means same-tick use only.
    The caller proves valid domains, guards and output lifetimes separately.
    """
    import islpy as isl

    names, edges, outputs = _graph(cells, outputs)
    delays, history = _delays_and_history(isl, len(names), edges)
    order = _order(isl, len(names), edges, delays)
    return dict(order=[names[i] for i in order], history=dict(zip(names, history)),
                outputs=outputs, delays=dict(zip(names, delays)), scheduler="isl")


def _vector(values, names, field):
    if (not isinstance(values, dict) or values.keys() != set(names)
            or any(type(value) is not int or value < 0 for value in values.values())):
        raise ValueError(f"invalid affine {field}")
    return [values[name] for name in names]


def verify(cells, outputs, plan):
    """Reject inconsistent or noncanonical layout metadata without ISL."""
    names, edges, outputs = _graph(cells, outputs)
    if (not isinstance(plan, dict) or plan.keys() != {"order", "history", "outputs", "delays", "scheduler"}
            or plan["scheduler"] != "isl" or plan["outputs"] != outputs):
        raise ValueError("invalid affine plan fields")
    order = plan["order"]
    if not isinstance(order, list) or len(order) != len(names):
        raise ValueError("invalid affine phase order")
    delays = _vector(plan["delays"], names, "delays")
    history = _vector(plan["history"], names, "history")
    required = [0] * len(names)
    pending = {i: set() for i in range(len(names))}
    for producer, consumer, offset in edges:
        gap = delays[consumer] - delays[producer] - offset
        if gap < 0:
            raise ValueError(f"early read of {names[producer]} by {names[consumer]}")
        if gap == 0:
            pending[consumer].add(producer)
        required[producer] = max(required[producer], gap)
    if required != history:
        raise ValueError("incorrect affine history depth")
    # In a strict order a tight predecessor chain must end. Every positive
    # delay needs such a chain to a zero delay to certify its minimum.
    if any(delays[i] and not parents for i, parents in pending.items()):
        raise ValueError("nonminimal affine delay")
    for name in order:
        choice = next((i for i, parents in pending.items() if parents.isdisjoint(pending)), None)
        if choice is None or name != names[choice]:
            raise ValueError("invalid affine phase order")
        del pending[choice]
