"""Opt-in execution of ordered roots against an existing model host."""

from contextvars import ContextVar as _ContextVar
from keyword import iskeyword as _iskeyword
from typing import NamedTuple as _NamedTuple, Tuple as _Tuple

__all__ = ["prepare"]

_direct_enabled = _ContextVar("modelx_cython.loops.direct_enabled", default=True)


class _HostRoute:
    """Suspend Direct while the synchronous request is active."""

    __slots__ = ("active",)

    def __init__(self):
        self.active = True

    def __bool__(self):
        return not self.active


class _Request(_NamedTuple):
    targets: _Tuple[str, ...]
    mode: str
    route: str
    reason: str
    selected: int = 0

    def explain(self):
        return {
            "mode": self.mode,
            "targets": list(self.targets),
            "route": self.route,
            "reason": self.reason,
            "selected": self.selected,
            "total": len(self.targets),
        }


def _make_request(targets, mode):
    if not isinstance(mode, str) or mode not in ("off", "auto", "require"):
        raise ValueError("mode must be 'off', 'auto', or 'require'")
    if not isinstance(targets, list) or not targets:
        raise ValueError("targets must be a nonempty list")
    paths = tuple(targets)
    for path in paths:
        if not isinstance(path, str) or any(
            not part.isidentifier() or part.startswith("_") or _iskeyword(part)
            for part in path.split(".")
        ):
            raise ValueError(f"invalid target {path!r}, expected a public dotted name")
    if len(set(paths)) != len(paths):
        raise ValueError("targets must be unique")

    route = "reject" if mode == "require" else "host"
    reason = "disabled" if mode == "off" else "no_qualified_kernel"
    return _Request(paths, mode, route, reason)


def _request_from_spec(block):
    if not isinstance(block, dict) or block.keys() - {"targets", "mode"}:
        raise ValueError("the declaration must be a dict with targets and optional mode")
    return _make_request(block.get("targets"), block.get("mode", "auto"))


class _Query:
    __slots__ = ("_host", "_request", "_entry")

    def __init__(self, host, request):
        self._host = host
        self._request = request
        self._entry = None
        if request.mode == "require":
            from ._binding import find

            self._entry = find(host, request.targets)
            if self._entry is None:
                from ._table_binding import find_table

                self._entry = find_table(host, request.targets)
            if self._entry is not None:
                self._request = request._replace(
                    route="kernel", reason="native_kernel", selected=len(request.targets))

    def explain(self):
        """Return a fresh description of the route and selected root count."""
        return self._request.explain()

    def totals(self, count):
        """Sum a complete book in a prepared native table request."""
        operation = getattr(self._entry, "totals", None)
        if operation is None:
            raise RuntimeError("loops: totals requires a native report request")
        return {self._request.targets[0]: operation(self._host, count)}

    def run(self):
        """Call the roots in order and return their values by target name."""
        request = self._request
        if self._entry is not None:
            bound = self._entry.bind(self._host)
            return {request.targets[0]: self._entry.run(bound)}
        if request.route == "reject":
            raise RuntimeError(f"loops: {request.reason} for {request.targets[0]!r}")

        scope = _HostRoute()
        token = _direct_enabled.set(scope)
        try:
            values = {}
            for path in request.targets:
                root = self._host
                for name in path.split("."):
                    root = getattr(root, name)
                values[path] = root()
            return values
        finally:
            # Context copies may outlive this synchronous traversal.
            scope.active = False
            _direct_enabled.reset(token)


def prepare(host, *, targets, mode="auto"):
    """Prepare calls to public, argument-free roots relative to *host*.

    Pass a nonempty list of unique dotted names. The returned query describes
    its route with ``explain()`` and resolves the names only when ``run()``
    is called. ``off`` and an unqualified ``auto`` use ordinary host
    execution, including nested calls during the request. ``require`` binds
    the native root on ``run()`` and raises if the requested host, target or
    inputs cannot use it.
    """
    return _Query(host, _make_request(targets, mode))
