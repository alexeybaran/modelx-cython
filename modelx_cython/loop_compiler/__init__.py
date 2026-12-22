# SPDX-License-Identifier: LGPL-3.0-only
"""Compile selected exported modelx Cells into an ISL prepared report."""


def stage_generic_report(model_path, units, options):
    from .compiler import stage_generic_report as stage

    return stage(model_path, units, options)


__all__ = ["stage_generic_report"]
