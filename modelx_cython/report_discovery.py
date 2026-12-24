"""Recognise direct monthly report columns on exported Cells, without evaluating them."""

import ast
from dataclasses import asdict, dataclass
import sys

from modelx_cython.consts import MX_SELF


def _member(node):
    """Name of a direct attribute of the exported space."""
    if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
            and node.value.id == MX_SELF):
        return node.attr


def _call(node, name, nargs):
    return (isinstance(node, ast.Call) and not node.keywords and len(node.args) in nargs
            and isinstance(node.func, ast.Name) and node.func.id == name)


def _args(node):
    if node is None:
        return None
    args = node.args
    if (node.decorator_list or args.posonlyargs or args.kwonlyargs or args.vararg
            or args.kwarg or not args.args or args.args[0].arg != MX_SELF):
        return None
    return [arg.arg for arg in args.args[1:]]


def _literal(node, value):
    return isinstance(node, ast.Constant) and type(node.value) is type(value) and node.value == value


def _body(node):
    first = node.body[0]
    return node.body[1:] if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                             and isinstance(first.value.value, str)) else node.body


@dataclass(frozen=True)
class Column:
    cell: str
    keys: tuple
    offset: int
    line: int


@dataclass(frozen=True)
class MonthlyReport:
    output: str
    axis: str
    horizon: str
    columns: dict
    index_label: str = ""

    def month_limit(self, options, nodes, space_spec):
        """Use a checked output capacity, never a sample or trace maximum."""
        if 'months' in options:
            return options['months'], 'planner.months'
        body = _body(nodes[self.horizon])
        if len(body) == 1 and isinstance(body[0], ast.Return):
            expr = body[0].value
            if isinstance(expr, ast.Constant) and type(expr.value) is int:
                return expr.value, self.horizon + '()'
        # The authored one-dimensional size is a usable capacity. Any policy
        # exceeding the output width must still be rejected by the kernel.
        sizes = space_spec.get('cells_param_size', {})
        if self.axis in sizes:
            return sizes[self.axis], 'cells_param_size.' + self.axis
        extent = sizes.get((self.axis,))
        if isinstance(extent, (list, tuple)) and len(extent) == 1:
            return extent[0], 'cells_param_size.' + self.axis
        raise ValueError(f'{self.output}: supply planner.months as a positive output capacity '
                         f'for {self.horizon}(). A sample maximum is insufficient')

    def quantities(self, nodes, reserved):
        """Add private roots to the planner only. The exported class is untouched."""
        shifted = {}
        calls = {}
        for label, col in self.columns.items():
            name = col.cell
            if col.offset:
                key = (name, col.offset)
                if key not in shifted:
                    args = _args(nodes[name])
                    wrapper = f'report_shift_{col.offset}_{name}'
                    while wrapper in nodes or wrapper in reserved:
                        wrapper += '_'
                    params = ', '.join([MX_SELF, *args])
                    values = ', '.join([f'{self.axis} + {col.offset}', *args[1:]])
                    code = f'def {wrapper}({params}):\n    return {MX_SELF}.{name}({values})\n'
                    nodes[wrapper] = ast.parse(code).body[0]
                    shifted[key] = wrapper
                name = shifted[key]
            calls[label] = [name, *col.keys]
        return calls

    def describe(self):
        return asdict(self)


def discover_report(output, nodes, space, refs, columns=None):
    """Parse an ordered, literal pandas DataFrame indexed by monthly time.

    Only selected columns are roots. No report function or pandas constructor
    runs during discovery. A selected conditional expression, dynamic key,
    ragged index or unrecognised time operation is a source-level error.
    """
    def reject(message, node=None):
        line = f' (line {node.lineno})' if node is not None else ''
        raise ValueError(f'{output}{line}: {message}')

    fn = nodes.get(output.split('.')[-1])
    if _args(fn) != []:
        reject('expected a parameterless exported report Cell', fn)
    body = _body(fn)
    if (len(body) != 2 or not isinstance(body[0], ast.Assign)
            or len(body[0].targets) != 1 or not isinstance(body[0].targets[0], ast.Name)
            or not isinstance(body[1], ast.Return)):
        reject('expected a monthly range assignment followed by a DataFrame return', fn)
    clock = body[0].targets[0].id
    bounds = body[0].value
    if (clock in (MX_SELF, 'list', 'range') or not _call(bounds, 'list', (1,))
            or not _call(bounds.args[0], 'range', (1, 2))):
        reject('expected list(range(self.horizon()))', bounds)
    limits = bounds.args[0].args
    stop = limits[-1]
    horizon = _member(stop.func) if isinstance(stop, ast.Call) else None
    if ((len(limits) == 2 and not _literal(limits[0], 0)) or not horizon
            or stop.args or stop.keywords or _args(nodes.get(horizon)) != []):
        reject('expected a zero-based range ending at a parameterless Cell', bounds)
    frame = body[1].value
    if (not isinstance(frame, ast.Call) or not isinstance(frame.func, ast.Attribute)
            or frame.func.attr != 'DataFrame' or len(frame.args) != 1
            or not isinstance(frame.args[0], ast.Dict) or len(frame.keywords) != 1
            or frame.keywords[0].arg != 'index'):
        reject('expected a DataFrame with a literal column mapping and an index', body[1])
    pandas_ref = _member(frame.func.value)
    if (pandas_ref not in refs or 'pandas' not in sys.modules
            or getattr(space, pandas_ref) is not sys.modules['pandas']):
        reject('DataFrame must use a pandas module Reference', frame)
    index = frame.keywords[0].value
    if (not isinstance(index, ast.Call) or not isinstance(index.func, ast.Attribute)
            or index.func.attr != 'Index' or _member(index.func.value) != pandas_ref
            or len(index.args) != 1 or not isinstance(index.args[0], ast.Name)
            or index.args[0].id != clock or len(index.keywords) != 1
            or index.keywords[0].arg != 'name' or not isinstance(index.keywords[0].value, ast.Constant)
            or not isinstance(index.keywords[0].value.value, str)):
        reject('expected a named pandas Index over the monthly range', index)
    index_label = index.keywords[0].value.value
    axis = None
    mapping = frame.args[0]
    labels = {}
    for key, expr in zip(mapping.keys, mapping.values):
        if (not isinstance(key, ast.Constant) or not isinstance(key.value, str)
                or not key.value or key.value in labels):
            reject('report labels must be unique nonempty literal strings', expr)
        labels[key.value] = expr
    if columns is not None:
        if (not isinstance(columns, (list, tuple)) or not columns
                or not all(isinstance(s, str) for s in columns) or len(set(columns)) != len(columns)):
            reject('columns must be a nonempty list of distinct labels')
        missing = set(columns) - labels.keys()
        if missing:
            reject(f'unknown columns {sorted(missing)!r}', frame)
    result = {}
    for label, expr in labels.items():
        if columns is not None and label not in columns:
            continue
        error = f'column {label!r} requires a direct monthly Cell call over {clock}'
        if not isinstance(expr, ast.ListComp) or len(expr.generators) != 1:
            reject(error, expr)
        gen = expr.generators[0]
        call = expr.elt
        if (gen.is_async or gen.ifs or not isinstance(gen.target, ast.Name)
                or gen.target.id == MX_SELF or not isinstance(gen.iter, ast.Name)
                or gen.iter.id != clock or not isinstance(call, ast.Call)
                or call.keywords or not call.args):
            reject(error, expr)
        cell = _member(call.func)
        args = _args(nodes.get(cell))
        if args and axis is None:
            axis = args[0]
        if not args or args[0] != axis or len(args) != len(call.args):
            reject(f'{error} with first parameter {axis!r} and all keys specified', expr)
        time = call.args[0]
        offset = 0
        if (isinstance(time, ast.BinOp) and isinstance(time.op, ast.Add)
                and _literal(time.right, 1)):
            time, offset = time.left, 1
        if not isinstance(time, ast.Name) or time.id != gen.target.id:
            reject(f'column {label!r} requires the current month or its closing value (+1)', call)
        keys = []
        for extra in call.args[1:]:
            ref = _member(extra)
            if ref in refs and type(getattr(space, ref)) in (int, bool):
                keys.append(ref)
            elif isinstance(extra, ast.Constant) and type(extra.value) in (int, bool) and extra.value >= 0:
                keys.append(extra.value)
            else:
                reject(f'column {label!r} requires fixed integer keys or integer References', extra)
        result[label] = Column(cell, tuple(keys), offset, call.lineno)
    if not result:
        reject('report must select at least one column', frame)
    return MonthlyReport(output, axis, horizon, result, index_label)
