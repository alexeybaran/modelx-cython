"""Validate executable calls once, before monthly specialization or scheduling."""

import ast

from copy import deepcopy
from sys import float_info

from .._formula_semantics import fresh_name, local_bindings, truth_contexts


MATH = frozenset(("erf", "exp", "log", "sqrt"))
MATH_CALLS = {"_mx_math_" + name: name for name in MATH}
_ARITY = {
    "int": (1, 1), "float": (1, 1), "bool": (1, 1), "abs": (1, 1),
    "min": (2, None), "max": (2, None), "round": (1, 2), "range": (1, 3),
    "expm1": (1, 1), "log1p": (1, 1),
}


class _Normalize(ast.NodeTransformer):
    def visit_FunctionDef(self, function):
        self.reserved = {n.id for n in ast.walk(function) if isinstance(n, ast.Name)}
        self.reserved.update(arg.arg for arg in function.args.args)
        return self.generic_visit(function)

    def visit_Raise(self, stmt):
        # Schedules report the failing Cell, rather than evaluating its message.
        return ast.copy_location(ast.Raise(ast.Call(ast.Name('ValueError', ast.Load()), [], []), None), stmt)

    def visit_AugAssign(self, stmt):
        if isinstance(stmt.target, ast.Name):
            value = ast.BinOp(ast.Name(stmt.target.id, ast.Load()), stmt.op, stmt.value)
            return ast.fix_missing_locations(ast.copy_location(ast.Assign([stmt.target], value), stmt))
        return stmt

    def visit_Try(self, stmt):
        # A single floating power of already evaluated operands can signal
        # overflow without swallowing other errors from the surrounding Cell.
        if len(stmt.handlers) != 1 or len(stmt.body) not in (1, 2) or stmt.finalbody or stmt.orelse:
            return stmt
        handler = stmt.handlers[0]
        assign = stmt.body[0]
        if (not isinstance(handler.type, ast.Name) or handler.type.id != 'OverflowError'
                or handler.name is not None
                or not isinstance(assign, ast.Assign) or len(assign.targets) != 1
                or not isinstance(assign.targets[0], ast.Name) or not isinstance(assign.value, ast.BinOp)
                or not isinstance(assign.value.op, ast.Pow)):
            return stmt
        power = assign.value
        for operand in (power.left, power.right):
            if not (isinstance(operand, (ast.Name, ast.Constant))
                    or isinstance(operand, ast.UnaryOp) and isinstance(operand.op, (ast.USub, ast.UAdd))
                    and isinstance(operand.operand, ast.Constant)):
                return stmt
        if len(stmt.body) == 2:
            # A postcondition can refuse even a successful power. Do not
            # treat another checked call or power as part of this operation.
            guard = stmt.body[1]
            if (not isinstance(guard, ast.If) or guard.orelse or len(guard.body) != 1
                    or not isinstance(guard.body[0], ast.Raise) or not guard.body[0].exc
                    or any(isinstance(n, (ast.Pow, ast.Call)) for n in ast.walk(guard.test))):
                return stmt
            exc = guard.body[0].exc
            raised = exc.func if isinstance(exc, ast.Call) else exc
            if isinstance(raised, ast.Name) and raised.id == handler.type.id:
                guard.body = deepcopy(handler.body)

        # Save the result in a fresh temporary. The handler must see the
        # previous target value when e.g. x = x ** n fails. Only an infinite
        # result from *finite* operands signals Python float overflow.
        temp = fresh_name('_mx_power', self.reserved)
        power._capture_overflow = True
        save = ast.Assign([ast.Name(temp, ast.Store())], power)
        assign.value = ast.Name(temp, ast.Load())
        limit = float_info.max
        tests = [ast.Compare(ast.Name(temp, ast.Load()), [ast.Eq()], [ast.Constant(v)])
                 for v in (float('inf'), -float('inf'))]
        finite = [ast.Compare(ast.Constant(-limit), [ast.LtE(), ast.LtE()],
                              [deepcopy(operand), ast.Constant(limit)])
                  for operand in (power.left, power.right)]
        check = ast.BoolOp(ast.And(), [ast.BoolOp(ast.Or(), tests), *finite])
        choose = ast.If(check, handler.body, stmt.body)
        return [self.visit(ast.fix_missing_locations(ast.copy_location(s, stmt))) for s in (save, choose)]


class _SourceCalls(ast.NodeVisitor):
    def __init__(self, model, cell):
        self.model = model
        self.cell = cell
        self.locals = local_bindings(cell.fdef)

    def visit_Name(self, node):
        # Resolve the item binding before folding and specialization. A
        # helper parameter or assignment can shadow it for the whole scope.
        if node.id == self.model.item_param and node.id not in self.locals:
            node._item_binding = True

    def visit_Raise(self, stmt):
        # Normalized raises carry an error ID only. The sentinel exception
        # constructor is never evaluated by either projection engine.
        pass

    def visit_Assign(self, stmt):
        if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
            raise ValueError(f"{self.cell.name}:{stmt.lineno}: unsupported assignment target")
        self.generic_visit(stmt)

    def visit_Call(self, call):
        f = call.func

        def reject(why):
            raise ValueError(f"{self.cell.name}:{call.lineno}: {ast.unparse(f)}: {why}")

        if any(isinstance(x, ast.Starred) for x in call.args) or any(k.arg is None for k in call.keywords):
            reject("argument unpacking is unsupported")
        if isinstance(f, ast.Name):
            name = f.id
            if name in self.locals:
                reject("calls through a local variable are unsupported")
            if name in self.model.cells:
                if name in _ARITY or name.startswith("_mx_math_"):
                    reject("Cell name conflicts with a monthly builtin")
                minimum = maximum = len(self.model.cells[name].params)
            elif name in _ARITY:
                minimum, maximum = _ARITY[name]
                if (name == "round" and len(call.args) == len(call.keywords) == 1
                        and call.keywords[0].arg == "ndigits"):
                    call.args.append(call.keywords.pop().value)
            else:
                reject("unsupported monthly function")
        elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
            base = f.value.id
            if base in self.locals:
                reject("calls through a local variable are unsupported")
            if base == "data" and f.attr in self.model.data:
                minimum = maximum = 0
            elif base in self.model.cfg.get("math_refs", ()) and f.attr in MATH:
                minimum = maximum = 1
                target = "_mx_math_" + f.attr
                if target in self.model.cells or target in self.locals:
                    reject("math operation conflicts with an existing name")
                call.func = ast.copy_location(ast.Name(target, ast.Load()), f)
            else:
                reject("unsupported Data or math call")
        else:
            reject("expected a Cell, Data, math or builtin call")
        if call.keywords:
            reject("unsupported keyword arguments")
        count = len(call.args)
        if count < minimum or (maximum is not None and count > maximum):
            expected = (f"at least {minimum}" if maximum is None else
                        str(minimum) if minimum == maximum else f"{minimum} to {maximum}")
            reject(f"expected {expected} positional arguments, got {count}")
        self.generic_visit(call)


def prepare_calls(model):
    """Check both declared roots and calls before argument lists can be folded."""
    for label in model.quantities:
        call = model.calls.get(label)
        if (not isinstance(call, (list, tuple)) or not call
                or not isinstance(call[0], str) or call[0] not in model.cells):
            raise ValueError(f"Unknown monthly report call for {label!r}")
        cell = model.cells[call[0]]
        if not cell.params or cell.params[0] != model.time_param or len(call) != len(cell.params):
            raise ValueError(f"Report column {label!r} requires a monthly Cell and all its keys")
        for key in call[1:]:
            if isinstance(key, str) and key not in model.refs:
                raise ValueError(f"Report column {label!r} uses unknown Reference {key!r}")
    for cell in model.cells.values():
        cell.fdef = _Normalize().visit(cell.fdef)
        _SourceCalls(model, cell).visit(cell.fdef)
        for test in truth_contexts(cell.fdef, discard_values=True):
            if isinstance(test, ast.BoolOp):
                test._truth_only = True
