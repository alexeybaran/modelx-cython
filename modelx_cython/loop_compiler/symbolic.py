# SPDX-License-Identifier: LGPL-3.0-only
"""Integer expressions shared by domains, guards and Cell accesses."""

import ast

import islpy as isl


COMPARISONS = {
    ast.Eq: "eq_set", ast.NotEq: "ne_set", ast.Lt: "lt_set",
    ast.LtE: "le_set", ast.Gt: "gt_set", ast.GtE: "ge_set",
}


class IntegerAnalysis:
    def __init__(self, space, names, call=None):
        self.call = call
        self.local = isl.LocalSpace.from_space(space)
        self.names = names

    def constant(self, value):
        # Python parses the minimum signed integer as -(2**63). The positive
        # magnitude must reach ISL exactly before applying the unary minus.
        if not -(2**63) <= value < 2**63:
            value = isl.Val.read_from_str(self.local.get_ctx(), str(value))
        return isl.Aff.val_on_domain(self.local, value).to_pw_aff()

    def affine(self, node, locals_):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return self.constant(node.value)
        if isinstance(node, ast.Name):
            return locals_.get(node.id, self.names.get(node.id))
        if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                and node.value.id == "self"):
            return self.names.get("self." + node.attr)
        if isinstance(node, ast.UnaryOp):
            value = self.affine(node.operand, locals_)
            if value is not None:
                if isinstance(node.op, ast.UAdd):
                    return value
                if isinstance(node.op, ast.USub):
                    return -value
        if isinstance(node, ast.BinOp):
            left = self.affine(node.left, locals_)
            right = self.affine(node.right, locals_)
            if left is None or right is None:
                return None
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                if left.is_cst() or right.is_cst():
                    return left * right
            if isinstance(node.op, (ast.FloorDiv, ast.Mod)) and right.is_cst():
                # A piecewise constant may have different values on its pieces.
                divisor = right.min_val()
                if divisor.is_int() and divisor.is_pos() and divisor.eq(right.max_val()):
                    if isinstance(node.op, ast.Mod):
                        return left.mod_val(divisor)
                    return left.scale_down_val(divisor).floor()
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("min", "max") and len(node.args) == 2 and not node.keywords):
            left, right = (self.affine(arg, locals_) for arg in node.args)
            if left is not None and right is not None:
                return getattr(left, node.func.id)(right)
        if isinstance(node, ast.Call) and self.call is not None:
            return self.call(node, locals_)
        if isinstance(node, ast.IfExp):
            yes, no = self.split(node.test, isl.Set.universe(self.local.get_space()), locals_)
            left, right = (self.affine(arg, locals_) for arg in (node.body, node.orelse))
            if left is not None and right is not None and yes.is_disjoint(no):
                return left.intersect_domain(yes).union_add(right.intersect_domain(no))
        return None

    def split(self, node, domain, locals_):
        empty = isl.Set.empty(domain.get_space())
        if isinstance(node, ast.Constant):
            return (domain, empty) if node.value else (empty, domain)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            yes, no = self.split(node.operand, domain, locals_)
            return no, yes
        if isinstance(node, ast.BoolOp):
            continuing, finished = domain, empty
            is_and = isinstance(node.op, ast.And)
            for operand in node.values:
                yes, no = self.split(operand, continuing, locals_)
                continuing, stopped = (yes, no) if is_and else (no, yes)
                finished = finished.union(stopped)
            return (continuing, finished) if is_and else (finished, continuing)
        if isinstance(node, ast.Compare) and all(type(op) in COMPARISONS for op in node.ops):
            left = self.affine(node.left, locals_)
            yes, no = domain, empty
            for op, arg in zip(node.ops, node.comparators):
                right = self.affine(arg, locals_)
                if left is None or right is None:
                    no = no.union(yes)
                else:
                    guard = getattr(left, COMPARISONS[type(op)])(right)
                    no = no.union(yes.subtract(guard))
                    yes = yes.intersect(guard)
                left = right
            return yes, no
        value = self.affine(node, locals_)
        if value is not None:
            zero = value.eq_set(self.constant(0))
            return domain.subtract(zero), domain.intersect(zero)
        return domain, domain


def extent(value, parameters):
    """Parse a bounded extent and render it for both ISL and Python."""
    node = ast.parse(str(value), mode="eval").body

    def render(expr):
        if isinstance(expr, ast.Constant) and type(expr.value) is int and 0 <= expr.value <= 2**31 - 1:
            return str(expr.value)
        if isinstance(expr, ast.Name) and expr.id in parameters:
            return parameters[expr.id]
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
            sign = "-" if isinstance(expr.op, ast.USub) else "+"
            return f"({sign}{render(expr.operand)})"
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub)):
            token = "+" if isinstance(expr.op, ast.Add) else "-"
            return f"({render(expr.left)} {token} {render(expr.right)})"
        raise ValueError(f"Invalid extent {value!r}. Use integer constants and parameters with + or -")

    return render(node)
