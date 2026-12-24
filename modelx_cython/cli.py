# Copyright (c) 2023-2025 Fumito Hamamura <fumito.ham@gmail.com>

# This library is free software: you can redistribute it and/or
# modify it under the terms of the GNU Lesser General Public
# License as published by the Free Software Foundation version 3.
#
# This library is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public
# License along with this library.  If not, see <http://www.gnu.org/licenses/>.

"""Command-line interface for mx2cy.

This module implements the ``mx2cy`` command, which translates an
exported modelx model (a pure-Python package created by modelx's
``Model.export``) into a Cython package and compiles it.

Unless ``--compile-only`` is given, :func:`main_handler` copies the
model directory to ``<name>_cy``, runs the user's sample script under
tracing to collect runtime type information, rewrites the model
modules with Cython pure-Python-mode annotations (every space module,
traced or not; ``_mx_model`` modules only when traced), generates
matching ``.pxd`` files, and writes a ``setup.py``.  Unless ``--translate-only`` is
given, it then runs ``setup.py build_ext --inplace`` to build the
extension modules in place.
"""

import sys
import os
import textwrap
import pathlib
import shutil
import runpy
import ast
import argparse
import dataclasses
import json
import logging
import subprocess
from contextlib import redirect_stdout
from tempfile import TemporaryDirectory
from typing import IO, TYPE_CHECKING, Sequence, Optional, Tuple

from modelx_cython.consts import MX_MODEL_MOD, MX_SPACE_MOD, MX_SYS_MOD
from modelx_cython.config import TransSpec
from modelx_cython.tracer import trace_calls, MxCallTraceLogger, MxCodeFilter
from modelx_cython.builder import ModuleInfo
from modelx_cython.parser import ModuleVisitor
from modelx_cython.transformer import ModuleTransformer, PXDGenerator
from modelx_cython.usage import (
    analyze_usage, apply_verdicts, build_resolver)
from modelx_cython.powers import build_kind_maps, demote_rebound_params
from modelx_cython.export_compat import protect_legacy_cache
from modelx_cython.prepared_loops import stage_prepared_loop

_logger = logging.getLogger(__name__)


def increment_backups(
        base_path: pathlib.Path,
        max_backups=1, nth=0):
    """Rotate backup copies of ``base_path``.

    If ``base_path`` exists, rename it to ``<base_path>_BAK1``, after
    first shifting any existing ``<base_path>_BAK<n>`` copy to
    ``_BAK<n+1>`` by calling itself recursively with ``nth + 1``.  The
    oldest copy, ``<base_path>_BAK<max_backups>``, is deleted
    (recursively if it is a directory) instead of being renamed
    further.
    """

    postfix = "_BAK" + str(nth) if nth else ""
    backup_path = pathlib.Path(str(base_path) + postfix)
    if backup_path.exists():
        if nth == max_backups:
            if backup_path.is_dir():
                shutil.rmtree(backup_path)
            elif backup_path.is_file():
                backup_path.unlink()
            else:
                raise ValueError("cannot remove '%s'" % str(backup_path))
        else:
            increment_backups(base_path, max_backups, nth + 1)
            next_backup = pathlib.Path(str(base_path) + "_BAK" + str(nth + 1))
            backup_path.rename(next_backup)


def run_sample(model_path: pathlib.Path, sample_path: str, new_model_name: str = None) -> MxCallTraceLogger:
    """Run the user's sample script while tracing calls into the model."""

    module: str = model_path.name
    try:
        module_path = str(model_path.parent)
        sys.path.insert(0, module_path)

        logger = MxCallTraceLogger(module=module, new_model_name=new_model_name)
        with trace_calls(
            module=module,
            logger=logger,
            max_typed_dict_size=0,
            code_filter= MxCodeFilter()):
            with protect_legacy_cache(model_path):
                runpy.run_path(sample_path, run_name="__main__")

    finally:
        assert sys.path.pop(0) == module_path

    return logger


@dataclasses.dataclass
class _TransUnit:
    """One module's parsed state between the build and transform phases."""
    fqname: str
    source: str
    visitor: ModuleVisitor
    module_info: ModuleInfo
    abs_src_path: pathlib.Path


def iter_module_files(model_path: pathlib.Path):
    """Yield (module fqname, path) for every model/space module under
    model_path. fqnames are rooted at model_path.name.
    """
    for name in (MX_MODEL_MOD, MX_SPACE_MOD):
        for path in sorted(model_path.rglob(name + ".py")):
            rel = path.relative_to(model_path.parent).with_suffix("")
            yield ".".join(rel.parts), path


def _translation_spec(args):
    if args.no_spec:
        data = {}
    else:
        try:
            data = ast.literal_eval(pathlib.Path(args.spec).read_text(encoding="utf-8"))
        except FileNotFoundError as e:
            raise FileNotFoundError(f"{e}. Add '--no-spec' to omit the spec file.") from e
    if args.native_arithmetic:
        data.update(infer_types=True, cpow=True)
    if args.report is not None or args.report_columns or args.report_engine or args.report_months is not None:
        report = dict(data.get("prepared_loop", {}))
        if args.report is not None:
            if report.get("output", args.report) != args.report:
                raise ValueError("--report conflicts with prepared_loop.output")
            report["output"] = args.report
        if args.report_columns:
            report["columns"] = args.report_columns
        if "output" not in report:
            raise ValueError("Report options require --report or prepared_loop.output")
        options = dict(report.get("planner", {}))
        if args.report_engine:
            options["engine"] = args.report_engine
        if args.report_months is not None:
            options["months"] = args.report_months
        report["planner"] = options
        data["prepared_loop"] = report
    spec = TransSpec(data)
    if args.explain_report and spec.prepared_loop is None:
        raise ValueError("--explain-report requires selected prepared report outputs")
    return spec


def main_handler(args: argparse.Namespace, stdout: IO[str], stderr: IO[str]) -> int:
    """Run the translate and compile pipeline for a parsed command line."""

    if args.explain_report:
        # The ordinary sample and planner run, but no existing binary or
        # setup file is replaced and no compiler process is launched.
        with TemporaryDirectory(prefix="mx2cy-explain-") as work:
            try:
                return _translate(args, stdout, pathlib.Path(work))
            except ValueError as error:
                print(json.dumps({"error": str(error)}), file=stderr)
                return 1
    return _translate(args, stdout)


def _translate(args, stdout, staging=None):
    orig_path = pathlib.Path(args.model_path).resolve()
    work_dir = orig_path.parent
    model_name = orig_path.name + "_cy"
    model_path = (staging or work_dir) / model_name
    setup_file = pathlib.Path(args.setup) if args.setup else work_dir / "setup.py"

    if not args.compile_only:
        spec = _translation_spec(args)
        increment_backups(model_path)
        shutil.copytree(orig_path, model_path)
        shutil.copy(pathlib.Path(__file__).parent / (MX_SYS_MOD + ".pxd"), model_path)

        if args.explain_report:
            # Keep stdout machine-readable even when the sample prints.
            with redirect_stdout(sys.stderr):
                logger = run_sample(orig_path, args.sample, new_model_name=model_name)
        else:
            logger = run_sample(orig_path, args.sample, new_model_name=model_name)
        rel_model_path = model_path.relative_to(model_path.parent)

        modules = [rel_model_path / (MX_SYS_MOD + ".py")]

        # Phase 1: parse all sources and build all module infos.
        # Every model/space module is translated, including those whose
        # cells the sample never exercised (e.g. enum-only spaces):
        # other modules may reference their classes in pxd declarations,
        # so their pxd files must exist.
        units = []
        for m, src_path in iter_module_files(model_path):
            if src_path.stem == MX_MODEL_MOD and m not in logger.modules:
                continue
            source = src_path.read_text(encoding="utf-8")
            visitor = ModuleVisitor(module=m, source=source)
            module_info = ModuleInfo(m, visitor, logger, spec)
            for cls in sorted(visitor.locked_classes):
                if cls in module_info.classes:
                    _logger.info(
                        f"{m}.{cls} is locked: its cells run their formulas "
                        "under the model lock")
            units.append(_TransUnit(m, source, visitor, module_info, src_path))

        # Phase 2: classify cross-module usage of array-returning cells
        # so that get_rettype_expr can fall back to object where needed.
        pairs = [(u.visitor, u.module_info) for u in units]
        apply_verdicts(pairs, analyze_usage(pairs))

        # Cells called with keyword arguments anywhere in the model must
        # keep plain Python public methods: Cython C-level calls are
        # positional-only.
        kwarg_names = set().union(
            *(u.visitor.kwarg_called_names for u in units))
        for u in units:
            for cls_info in u.module_info.classes.values():
                for cells in cls_info.cells.values():
                    if cells.name in kwarg_names:
                        cells.called_with_kwargs = True
                        _logger.info(
                            f"{cells.method_fqname} stays a Python method because "
                            "a call with keyword arguments matches its name")

        # Every cells return type is final by now, so the operands of a
        # '**' can be typed: see modelx_cython.powers.
        module_infos = {u.module_info.fqname: u.module_info for u in units}
        resolver = build_resolver(module_infos)
        cells_kinds, ref_kinds = build_kind_maps(module_infos)
        demote_rebound_params(module_infos, resolver, cells_kinds, ref_kinds)

        if _logger.isEnabledFor(logging.INFO):
            scalar_loops = sum(len(loops) for unit in units for loops in unit.module_info.loops.values())
            _logger.info("Scheduled %d scalar recurrence groups", scalar_loops)
        if spec.prepared_loop is not None:
            modules.append(stage_prepared_loop(model_path, units, spec.prepared_loop, logger.model))
            if args.explain_report:
                plan = json.loads((model_path / "_mx_prepared_plan.json").read_text(encoding="utf-8"))
                print(json.dumps(plan.get("report", plan), indent=2), file=stdout)
                return 0

        # Phase 3: transform and write out
        for u in units:
            trans = ModuleTransformer(
                u.source, u.module_info,
                resolver=resolver,
                cells_kinds=cells_kinds,
                ref_kinds=ref_kinds,
            )
            pxd = PXDGenerator(u.module_info)

            u.abs_src_path.write_text(trans.transformed.code, encoding="utf-8")
            u.abs_src_path.with_suffix(".pxd").write_text(pxd.code, encoding="utf-8")
            u.abs_src_path.with_name("__init__.pxd").write_text("from . cimport _mx_classes", encoding="utf-8")
            modules.append(u.abs_src_path.relative_to(model_path.parent))

        report = spec.prepared_loop or {}
        strict = bool(report)
        if report:
            from modelx_cython._native_binding import seal_report
            modules = seal_report(model_path, modules, units)
        create_setup(model_name, modules=modules, setup_file=setup_file,
                     strict_report_fp=strict, strict_model_fp=spec.cpow)

    if args.translate_only:
        return 0
    else:
        return compile_main(work_dir, setup_file)


# Mapping from string names to logging levels
LOG_LEVELS = {
    'notset': logging.NOTSET,
    'debug': logging.DEBUG,
    'info': logging.INFO,
    'warning': logging.WARNING,
    'error': logging.ERROR,
    'critical': logging.CRITICAL
}


# Custom type function for argparse
def parse_log_level(value):
    """Convert a command-line value to a :mod:`logging` level.

    Used as the argparse ``type`` for ``--log-level``.  Accepts either
    a standard numeric level (e.g. ``"10"``) or a case-insensitive
    level name (e.g. ``"debug"``).
    """
    try:
        # Try interpreting as an integer
        level = int(value)
        if level in LOG_LEVELS.values():
            return level
        raise ValueError
    except ValueError:
        # Try interpreting as a string key
        level_name = value.lower()
        if level_name in LOG_LEVELS:
            return LOG_LEVELS[level_name]
        raise argparse.ArgumentTypeError(f"Invalid log level: {value}")


def compile_main(work_dir: pathlib.Path, setup_file: pathlib.Path) -> int:
    """Compile the translated model with the generated ``setup.py``.

    Runs ``sys.executable <setup_file> build_ext --inplace`` in a
    subprocess with ``work_dir`` as the working directory and with
    ``work_dir`` prepended to the subprocess's ``PYTHONPATH``.
    """

    env = os.environ.copy()
    env["PYTHONPATH"] = str(work_dir) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = subprocess.run([sys.executable, str(setup_file), "build_ext", "--inplace"],
                         env=env, cwd=str(work_dir))
    return cmd.returncode


def main(argv: Sequence[str], stdout: IO[str], stderr: IO[str]) -> int:
    """Parse translation or build options and dispatch the requested stage."""
    parser = argparse.ArgumentParser(description="Translate an exported modelx model into Cython and compile it.")
    parser.add_argument("model_path", help="Path to the exported modelx model")
    parser.add_argument("--sample", default="sample.py", help="Runtime type sample (default: sample.py)")
    spec = parser.add_mutually_exclusive_group()
    spec.add_argument("--spec", default="spec.py", help="Translation settings (default: spec.py)")
    spec.add_argument("--no-spec", action="store_true", help="Skip the spec file")
    parser.add_argument("--setup", default="", help="Setuptools build file (default: setup.py)")
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--translate-only", action="store_true", help="Generate sources only")
    task.add_argument("--compile-only", action="store_true", help="Build existing sources")
    parser.add_argument("--log-level", default=logging.WARNING, type=parse_log_level,
                        help="Logging level name or number (default: WARNING)")
    parser.add_argument("--report", metavar="SPACE.CELL",
                        help="Infer a prepared monthly report from an exported DataFrame Cell")
    parser.add_argument("--report-column", dest="report_columns", action="append", metavar="LABEL",
                        help="Select a column, repeat for more. Outputs retain source order")
    parser.add_argument("--report-months", type=int, metavar="N",
                        help="Checked output capacity when the exported horizon is variable")
    parser.add_argument("--report-engine", choices=("isl", "demand"),
                        help="Request fixed ISL scheduling (default) or explicit runtime evaluation")
    parser.add_argument("--explain-report", action="store_true",
                        help="Run the sample and print the report plan without replacing or compiling the package")
    parser.add_argument("--native-arithmetic", action="store_true",
                        help="Enable Cython infer_types and cpow with strict floating-point build flags")
    args = parser.parse_args(argv)
    if args.compile_only and (args.explain_report or args.report or args.report_engine
                              or args.report_columns or args.report_months is not None or args.native_arithmetic):
        parser.error("Report and arithmetic options require translation")

    # Configure logging
    logging.basicConfig(level=args.log_level)

    return main_handler(args, stdout, stderr)


def create_setup(model_name: str, modules: Sequence[pathlib.PurePath], setup_file: pathlib.Path, *,
                 strict_report_fp=False, strict_model_fp=False):
    """Write a standalone setuptools build for the translated package.

    Module paths are relative to the build directory. A prepared report
    supplies its own Cython language and toolchain directives. Strict FP
    flags apply to the report or to all modules in the native power profile.
    Run any source and ABI checks before invoking Cython.
    """
    preflight = getattr(modules, "preflight", "")
    extensions = []
    for module in modules:
        name = ".".join(module.with_suffix("").parts)
        strict = strict_model_fp or ((strict_report_fp or preflight) and module.suffix == ".pyx")
        flags = ", extra_compile_args=strict_flags" if strict else ""
        source = json.dumps(module.as_posix())
        extensions.append(f"Extension({name!r}, [{source}]{flags})")

    setup_script = textwrap.dedent("""\
    import sys
    from setuptools import Extension, setup
    from Cython.Build import cythonize

    strict_flags = ["/fp:strict"] if sys.platform == "win32" else ["-fno-fast-math", "-ffp-contract=off"]
    setup(
        name={model_name!r},
        ext_modules=cythonize(
            [
    {modules}
            ],
            annotate=True,
            compiler_directives={{"freethreading_compatible": True}}
        )
    )
    """)
    setup_file.write_text(
        preflight + setup_script.format(
            model_name=model_name,
            modules=textwrap.indent(",\n".join(extensions), " " * 8)),
        encoding="utf-8")


def entry_point_main():
    """Wrapper for main() for setuptools console_script entry point."""
    # Since monkeytype needs to import the user's code (and possibly config
    # code), the user's code must be on the Python path. But when running the
    # CLI script, it won't be. So we add the current working directory to the
    # Python path ourselves.
    # sys.path.insert(0, os.getcwd())
    sys.exit(main(sys.argv[1:], sys.stdout, sys.stderr))
