# SPDX-License-Identifier: LGPL-3.0-only
"""Lexical bindings, evaluated call operands and flow shared by prepared reports."""

import ast
from dataclasses import dataclass
from textwrap import dedent

from ._numeric import reference_key


def constant_key(value):
    """A scalar identity for substitution, including the sign of float zero."""
    key = reference_key(value)
    if key is None or key[0] == "inttuple":
        raise ValueError(f"unsupported specialization constant {value!r}")
    return key


def inert_space_formula(source):
    """An ItemSpace constructor that neither changes references nor runs code."""
    if not source:
        return False
    try:
        statements = ast.parse(dedent(source)).body
    except SyntaxError:
        return False
    if len(statements) != 1:
        return False
    node = statements[0]
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Lambda):
        body = node.value.body
    elif isinstance(node, ast.FunctionDef) and not node.decorator_list:
        statements = node.body[1:] if ast.get_docstring(node) is not None else node.body
        if len(statements) != 1 or not isinstance(statements[0], ast.Return):
            return False
        body = statements[0].value
    else:
        return False
    return isinstance(body, ast.Constant) and body.value is None


def assigned_names(function):
    return {node.id for node in ast.walk(function)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}


def local_bindings(function):
    """Names bound in one supported scalar formula, independent of control flow."""
    return {arg.arg for arg in function.args.args} | assigned_names(function)


@dataclass(frozen=True)
class ResolvedCall:
    """Preserve evaluation separately from the eventual storage coordinates."""

    target: str
    receiver: tuple
    coordinates: tuple
    arguments: tuple
    field: object = None

    def receiver_prefix(self):
        # An absolute reference may reset the ItemSpace path. Only a prefix
        # can be discarded without interleaving evaluated and forwarded args.
        forwarded = tuple(arg for arg in self.coordinates if arg in self.receiver)
        prefix = len(self.receiver) - len(forwarded)
        if prefix < 0 or self.receiver[prefix:] != forwarded:
            raise ValueError("Cannot preserve the order of ItemSpace arguments")
        return self.receiver[:prefix]


def fresh_name(preferred, reserved):
    """Reserve a stable name without shadowing any source or generated name."""
    candidate, suffix = preferred, 0
    while candidate in reserved:
        suffix += 1
        candidate = f"{preferred}_{suffix}"
    reserved.add(candidate)
    return candidate


def truth_contexts(formula, *, discard_values=False):
    """Expressions consumed as truth, including selected operands and branches."""
    pending = []
    for node in ast.walk(formula):
        if isinstance(node, (ast.If, ast.IfExp, ast.While)):
            pending.append(node.test)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            pending.append(node.operand)
        elif discard_values and isinstance(node, ast.Expr):
            pending.append(node.value)
        elif (discard_values and isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id == "bool" and len(node.args) == 1):
            pending.append(node.args[0])
    while pending:
        test = pending.pop()
        yield test
        if isinstance(test, ast.BoolOp):
            pending.extend(test.values)
        elif isinstance(test, ast.IfExp):
            pending.extend((test.body, test.orelse))


def _nonempty_range(call):
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            and call.func.id == "range" and not call.keywords and 1 <= len(call.args) <= 3):
        return False
    try:
        args = [ast.literal_eval(arg) for arg in call.args]
        return all(type(arg) is int for arg in args) and bool(range(*args))
    except (TypeError, ValueError):
        return False


def analyze_flow(statements, incoming, evaluate, join, return_value, integer, *, loop_head=None,
                 observe=None):
    """Walk continuations in source order using a caller's scalar lattice.

    Return, break and continue end the current path. A loop analysis can
    supply symbolic head values and connect the actual back edges to them.
    Only names present on every continuing path survive a join.
    """
    observe = evaluate if observe is None else observe

    def merge(*paths):
        live = [path for path in paths if path is not None]
        if not live:
            return None
        return {key: join(*(path[key] for path in live))
                for key in live[0] if all(key in path for path in live[1:])}

    def block(body, entering, breaks=None, continues=None):
        local = entering.copy()
        for stmt in body:
            if isinstance(stmt, ast.Return):
                return_value(stmt, local)
                return None
            if isinstance(stmt, (ast.Raise, ast.Break, ast.Continue)):
                if not isinstance(stmt, ast.Raise):
                    exits = breaks if isinstance(stmt, ast.Break) else continues
                    if exits is None:
                        raise ValueError(f"line {stmt.lineno}: loop control outside a loop")
                    exits.append(local)
                return None
            if isinstance(stmt, ast.If):
                observe(stmt.test, local)
                local = merge(block(stmt.body, local, breaks, continues),
                              block(stmt.orelse, local, breaks, continues))
            elif isinstance(stmt, (ast.For, ast.While)):
                is_for = isinstance(stmt, ast.For)
                if is_for:
                    observe(stmt.iter, local)
                head, feedback = loop_head(stmt, local) if loop_head else (local.copy(), None)
                if is_for and isinstance(stmt.target, ast.Name):
                    head[stmt.target.id] = integer
                if not is_for:
                    observe(stmt.test, head)
                stop, again = [], []
                again.append(block(stmt.body, head, stop, again))
                if feedback is not None:
                    for path in again:
                        if path is not None:
                            feedback(path)
                normal = again if is_for else []
                if is_for and not _nonempty_range(stmt.iter):
                    normal.append(local)
                if not is_for and not (isinstance(stmt.test, ast.Constant) and stmt.test.value):
                    normal = [local, *again]
                done = merge(*normal)
                if done is not None and stmt.orelse:
                    done = block(stmt.orelse, done, breaks, continues)
                local = merge(done, *stop)
            elif isinstance(stmt, ast.Assign):
                value = evaluate(stmt.value, local)
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        local[target.id] = value
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                read = ast.copy_location(ast.Name(id=stmt.target.id, ctx=ast.Load()), stmt.target)
                local[read.id] = evaluate(ast.BinOp(left=read, op=stmt.op, right=stmt.value), local)
            elif isinstance(stmt, ast.Expr):
                observe(stmt.value, local)
            if local is None:
                break
        return local

    return block(statements, incoming)


def validate_flow(function, name=None, *, error=ValueError, check_return=True):
    """Reject reads of potentially uninitialized locals before native lowering."""
    label = name or function.name
    locals_ = assigned_names(function)

    def reject(node, what):
        raise error(f"{label}:{getattr(node, 'lineno', function.lineno)}: {what}")

    def read(expression, bound):
        for node in ast.walk(expression):
            if (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
                    and node.id in locals_ and node.id not in bound):
                reject(node, f"local {node.id!r} may be read before assignment")

    def returned(stmt, bound):
        if stmt.value is None:
            reject(stmt, "missing return value")
        read(stmt.value, bound)

    bound = {node.arg: None for node in ast.walk(function.args) if isinstance(node, ast.arg)}
    if analyze_flow(function.body, bound, read, lambda *paths: None, returned, None) is not None and check_return:
        reject(function, "formula may return without a numeric result")
