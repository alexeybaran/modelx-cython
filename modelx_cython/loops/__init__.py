"""Opt-in execution of ordered roots against an existing model host."""

from keyword import iskeyword as _iskeyword
from typing import NamedTuple as _NamedTuple, Tuple as _Tuple

__all__ = ["prepare"]


class _Request(_NamedTuple):
    targets: _Tuple[str, ...]
    mode: str
    route: str
    reason: str

    def explain(self):
        return {
            "mode": self.mode,
            "targets": list(self.targets),
            "route": self.route,
            "reason": self.reason,
            "selected": 0,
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
    __slots__ = ("_host", "_request")

    def __init__(self, host, request):
        self._host = host
        self._request = request

    def explain(self):
        """Return a fresh description of the route and selected root count."""
        return self._request.explain()

    def run(self):
        """Call the roots in order and return their values by target name."""
        request = self._request
        if request.route == "reject":
            raise RuntimeError(f"loops: {request.reason} for {request.targets[0]!r}")

        values = {}
        for path in request.targets:
            root = self._host
            for name in path.split("."):
                root = getattr(root, name)
            values[path] = root()
        return values


def prepare(host, *, targets, mode="auto"):
    """Prepare calls to public, argument-free roots relative to *host*.

    Pass a nonempty list of unique dotted names. The returned query describes
    its route with ``explain()`` and resolves the names only when ``run()``
    is called. ``off`` and ``auto`` use the host when no qualified kernel is
    available. ``require`` raises on ``run()`` if the request cannot use one.
    """
    return _Query(host, _make_request(targets, mode))
