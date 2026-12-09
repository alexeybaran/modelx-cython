"""One construction and one release of a top-level item.

A directly created item is ``C(base)`` with the base's References and itself as its only root, built
once per key. ``__delitem__`` releases the item it drops through one shared function. Releasing breaks the item's references to itself (``_space``,
``_mx_roots``) and its Cell objects, so it is freed by its reference count.

A Reference to the item's own base Space is the item in the item (``_mx_copy_refs``:
``self.X = self if base_.X._mx_is_in(base_root) else base_.X``, modelx's rebinding of a
Reference inside a dynamic Space): releasing sets each such Reference that holds the item to
None as well, else the item and everything it holds wait for the cyclic GC.
"""
import libcst as cst

from .consts import CY_MOD


def new_root(cls_name):
    return f'_mx_new_root_{cls_name}'


def release_root(cls_name):
    return f'_mx_release_root_{cls_name}'


def release_item(cls_name):
    return f'_mx_release_item_{cls_name}'


def self_references(module, cls_name):
    """The References that ``_mx_copy_refs`` of class ``cls_name`` may bind to the item itself
    (``self.X = self if ... else ...``), in order."""
    names = []
    for node in module.body:
        if not (isinstance(node, cst.ClassDef) and node.name.value == cls_name):
            continue
        for item in node.body.body:
            if not (isinstance(item, cst.FunctionDef) and item.name.value == '_mx_copy_refs'):
                continue
            for line in item.body.body:
                if not isinstance(line, cst.SimpleStatementLine):
                    continue
                for stmt in line.body:
                    if (isinstance(stmt, cst.Assign) and len(stmt.targets) == 1
                            and isinstance(stmt.targets[0].target, cst.Attribute)
                            and isinstance(stmt.targets[0].target.value, cst.Name)
                            and stmt.targets[0].target.value.value == 'self'
                            and isinstance(stmt.value, cst.IfExp)
                            and isinstance(stmt.value.body, cst.Name)
                            and stmt.value.body.value == 'self'):
                        names.append(stmt.targets[0].target.attr.value)
    return tuple(dict.fromkeys(names))


def functions(cls_name, self_refs=()):
    """Module-level C functions for one compiled ItemSpace class; ``self_refs``: the References
    that may hold the item itself (``self_references``)."""
    clear = ''.join(f"    if root.{name} is root:\n        root.{name} = None\n" for name in self_refs)
    return cst.parse_module(
        f"@{CY_MOD}.cfunc\n"
        f"def {new_root(cls_name)}(base: {cls_name}) -> {cls_name}:\n"
        f"    root: {cls_name} = {cls_name}(base)\n"
        f"    root._mx_copy_refs(base, base)\n"
        f"    root._mx_roots.append(root)\n"
        f"    return root\n"
        f"\n\n"
        f"@{CY_MOD}.cfunc\n"
        f"def {release_root(cls_name)}(root: {cls_name}) -> None:\n"
        f"    root._mx_cells.clear()\n"
        f"    root._mx_roots.clear()\n"
        f"    root._space = None\n"
        f"{clear}"
        f"\n\n"
        f"@{CY_MOD}.cfunc\n"
        f"def {release_item(cls_name)}(removed: object) -> None:\n"
        f"    # An item dropped from its ItemSpace (``del``, whole-model clear): released as above when it\n"
        f"    # is a compiled item without child Spaces or items of its own; anything else is left as is.\n"
        f"    item: {cls_name}\n"
        f"    if type(removed) is {cls_name}:\n"
        f"        item = {CY_MOD}.cast({cls_name}, removed)\n"
        f"        if not item._mx_spaces and not item._mx_itemspaces:\n"
        f"            {release_root(cls_name)}(item)\n").body
