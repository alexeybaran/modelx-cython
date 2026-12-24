# SPDX-License-Identifier: LGPL-3.0-only
"""Prove and lower reads of an already observed policy-specific date."""
import ast

import islpy as isl

from .._formula_semantics import fresh_name
from .absint import month_map, sym
from .model import CONST, TIME, F, I


def _event(schedule, when, clock):
    """Recover a single parameter or difference. Reject slopes and intervals.

    The affine hull may remove guards, so prove the original guarded read
    relation separately. No speculation across an opening-month boundary.
    """
    if when is None or when.is_empty():
        return None
    if not month_map(when, clock).is_subset(isl.Map("{ [i] -> [t] : 0 <= i < t }")):
        return None
    hull = when.affine_hull()
    param, index = isl.dim_type.param, isl.dim_type.set
    constants = {sym(c.name).get_dim_name(param, 0): c.name
                 for c in schedule.insts.values() if c.kind == CONST and c.type == I}
    for eq in hull.get_constraints():
        scale = eq.get_coefficient_val(index, 0).to_python()
        if (not eq.is_equality() or abs(scale) != 1 or hull.dim(isl.dim_type.div)
                or not eq.get_constant_val().is_zero()):
            continue
        terms = [(constants.get(hull.get_dim_name(param, i)), -scale * v)
                 for i in range(hull.dim(param))
                 if (v := eq.get_coefficient_val(param, i).to_python())]
        if any(k is None for k, v in terms):
            continue
        if sorted(v for k, v in terms) not in ([1], [-1, 1]):
            continue
        return ' - '.join(k + '()' for k, v in sorted(terms, key=lambda pair: -pair[1]))


def capture(schedule, request):
    """Return new source for a *fresh* schedule, never patch a verified plan."""
    if request.get('start_cell'):
        return None
    clock = request['time_param']
    formulas = request['formulas'].copy()
    trees = {k: ast.parse(v) for k, v in formulas.items()}
    reserved = set(formulas) | set(request.get("refs", {}))
    for tree in trees.values():
        reserved.update(n.id for n in ast.walk(tree) if isinstance(n, ast.Name))
        reserved.update(n.arg for n in ast.walk(tree) if isinstance(n, ast.arg))
    states, records = {}, []
    for key, refs in schedule.refs.items():
        reader = schedule.insts[key]
        if reader.kind != TIME or reader.cell.params != [clock]:
            continue
        tree = trees[reader.cell.name]
        sites = {(n.lineno, n.col_offset, n.func.id): n for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        for ref in refs:
            source = schedule.insts[ref.callee]
            if (ref.mode != 'unschedulable' or ref.via is not None or source.kind != TIME
                    or source.cell.params != [clock] or source.type not in (I, F)):
                continue
            event = _event(schedule, ref.when, clock)
            node = sites.get((ref.node.lineno, ref.node.col_offset, source.cell.name))
            if event is None or node is None or node.keywords or len(node.args) != 1:
                continue
            name = source.cell.name
            if (name, event) not in states:
                held = fresh_name('_mx_capture_' + name, reserved)
                check = fresh_name('_mx_checked_' + name, reserved)
                actual = fresh_name('_mx_actual', reserved)
                value = fresh_name('_mx_value', reserved)
                month = fresh_name('_mx_read_month', reserved)
                states[name, event] = held, check
                # Preserve evaluation of the actual index and its arithmetic
                # errors at each original read, even for identical dates.
                formulas[check] = (
                    # Machine integers in a model guard can wrap. Check that
                    # this observation really exists on the executing path.
                    f'def {check}({actual}, {month}, {value}):\n'
                    f'    if {actual} < 0 or {actual} >= {month} or {actual} != {event}:\n'
                    '        raise ValueError("Inconsistent event date")\n'
                    f'    return {value}\n')
                formulas[held] = (
                    f'def {held}({clock}):\n'
                    f'    if {clock} == {event}:\n'
                    f'        return {name}({clock})\n'
                    f'    if {clock} > 0 and {clock} > {event}:\n'
                    f'        return {held}({clock} - 1)\n'
                    f'    return {"0.0" if source.type == F else "0"}\n')
            held, check = states[name, event]
            node.func.id = check
            node.args.append(ast.Name(id=clock, ctx=ast.Load()))
            node.args.append(ast.parse(f'{held}({clock} - 1)', mode='eval').body)
            records.append(dict(source=name, event=event, state=held, reader=reader.name,
                                line=node.lineno, column=node.col_offset))
            formulas[reader.cell.name] = ast.unparse(tree) + '\n'
    if records:
        return dict(request, formulas=formulas, capture_events=False), records
