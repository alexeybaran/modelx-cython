# SPDX-License-Identifier: MIT
# Adapted from lifelib 1298d14f, copyright (c) 2022 lifelib Developers. See LICENSE.txt.
"""Table axes and access modes of specialized Cell calls."""
import ast

from modelx_cython._isl import FiniteRelation
from .absint import month_map
from .model import TIME, KEYED, F


class Unsupported(ValueError):
    pass


class Inputs:
    """How each data.NAME() is read: scalar, per-policy array (indexed by the item parameter), or table."""

    def __init__(self, model, all_fdefs):
        self.m = model
        self.kind = {}
        self.ptables = set()
        meta = model.data
        by_item, other = set(), set()
        for fd in all_fdefs:
            for n in ast.walk(fd):
                if isinstance(n, ast.Subscript):
                    base = n.value.func if isinstance(n.value, ast.Call) else n.value
                    if not isinstance(base, ast.Attribute):
                        continue
                    nm = base.attr
                    if getattr(n.slice, "_item_binding", False):
                        by_item.add(nm)
                    else:
                        other.add(nm)
                        if (isinstance(n.slice, ast.Tuple) and n.slice.elts
                                and getattr(n.slice.elts[0], "_item_binding", False)):
                            self.ptables.add(nm)
                elif (isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                      and n.value.id == "data" and n.attr in model.data):
                    self.kind[n.attr] = None
        for nm in sorted(self.kind):
            mm = meta[nm]
            if mm["kind"] == "scalar":
                self.kind[nm] = "scalar"
            elif nm in by_item and nm not in other and len(mm["shape"]) == 1:
                self.kind[nm] = "policy"
            else:
                self.kind[nm] = "table"

    def fields(self):
        """Serialize the input layout and the assumptions to check at bind time."""
        fields = []
        for name, role in sorted(self.kind.items()):
            meta = self.m.data[name]
            field = dict(name=name, role=role, dtype="f64" if self.m.data_type(name) == F else "i64")
            if name in self.m.rounding_inputs:
                field["scalar_origin"] = "python"
            if name in self.m.boolean_inputs:
                field["boolean_origin"] = self.m.boolean_inputs[name]
            for flag in ("boolean", "label_lookup"):
                if meta.get(flag):
                    field[flag] = True
            if role == "scalar":
                field["value"] = meta["value"]
            else:
                field["shape"] = meta["shape"]
                if role == "table":
                    field["per_policy"] = name in self.ptables
            fields.append(field)
        return fields


class Accesses:
    """Resolve direct and shared keyed calls to their scheduled sources."""

    def __init__(self, S):
        self.S, self.m = S, S.model
        self._node_modes()
        self._month_needed()
        self.start_cell = self.m.cfg.get("start_cell")            # the month loop starts at this constant

    def _node_modes(self):
        """Mode of each call node inside each instance body: direct references keep their own mode; nodes inside
        a keyed Cell get one mode valid for every call site (history if all sites read it so, else function)."""
        S = self.S
        self.direct = {}
        self.origins = {}
        keyed_modes = {}
        for k, rs in S.refs.items():
            if S.insts[k].kind == KEYED:
                continue                      # a keyed Cell's own analysis: its call sites decide
            for r in rs:
                if r.mode in ("cur", "hist"):
                    # Keep the source call site's obligations on the lowered
                    # load as well as in the scheduler's per-reader relation.
                    r.months = str(month_map(r.when, self.m.time_param, self.m.horizon_cell))
                    self.origins.setdefault(id(r.node), set()).add((S.insts[k].name, *r.offset, r.months))
                if r.via is None:
                    self.direct[(k, id(r.node))] = r.mode
                else:
                    keyed_modes.setdefault(id(r.node), set()).add((r.mode, r.callee))
        self.keyed_node = {}
        for nid, ms in keyed_modes.items():
            modes = {m for m, _ in ms}
            callee = next(iter(ms))[1]
            if modes == {"hist"}: self.keyed_node[nid] = "hist"
            elif S.pure.get(callee): self.keyed_node[nid] = "func"
            elif modes == {"const"}: self.keyed_node[nid] = "const"
            else: raise Unsupported(f"reference inside a keyed Cell needs modes {modes}")

    def _month_needed(self):
        S = self.S
        edges = ((k, r.callee) for k, rs in S.refs.items() for r in rs if r.mode in ("cur", "hist"))
        need = FiniteRelation(S.insts, edges).reachable(S.roots.values())
        self.month_keys = [k for k in S.month_order if k in need]


    def shift(self, inst, node, ykey):
        """Months by which the latest computed month of Y is ahead of the reader's month: d(reader) - d(Y).
        A keyed function shares one body among its call sites: every site must have the same shift."""
        dl = self.S.delay
        if inst.kind == TIME:
            return dl.get(inst.key, 0) - dl.get(ykey, 0)
        sh = {dl.get(k, 0) - dl.get(ykey, 0) for k, rs in self.S.refs.items() for r in rs
              if r.node is node and self.S.insts[k].kind == TIME}
        if len(sh) > 1:
            raise Unsupported(f"keyed Cell {inst.name} is called from Cells of different delays")
        return sh.pop() if sh else 0

    def node_mode(self, inst, n, ctx):
        if ctx == "func":
            return "func"
        if inst.kind == KEYED:
            return self.keyed_node.get(id(n), "func")
        return self.direct.get((inst.key, id(n)))
