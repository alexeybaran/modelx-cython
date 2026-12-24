"""Helpers for checking the generated formulas independently of cache dispatch."""

import ast


def formula_calls(source):
    for node in ast.parse(source).body:
        if not (isinstance(node, ast.FunctionDef)
                and node.name.startswith('_mx_cache_') and node.name.endswith('_call')):
            continue
        cell_name = node.body[-1].value.func.attr
        source = source.replace(f'{node.name}(_self, ', f'_self.{cell_name}(')
        source = source.replace(f'{node.name}(_self)', f'_self.{cell_name}()')
    return source
