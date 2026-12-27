"""Report import provenance in the fork-only baseline job."""
import sys
from pathlib import Path


def pytest_terminal_summary(terminalreporter):
    for name in ("modelx_cython", "modelx", "lifelib"):
        module = sys.modules.get(name)
        if module is not None:
            terminalreporter.write_line(f"BASELINE_IMPORT {name} {Path(module.__file__).resolve()}")
    terminalreporter.write_line(f"BASELINE_PYTHON {sys.version}")
