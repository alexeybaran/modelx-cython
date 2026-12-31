"""Build generated CPU evaluator libraries with the native host toolchain."""

import os
from pathlib import Path
import subprocess


WINDOWS = os.name == "nt"
DLL_SUFFIX = ".dll" if WINDOWS else ".so"
EXE_SUFFIX = ".exe" if WINDOWS else ""


def build_library(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if WINDOWS:
        command = ["cl.exe", "/nologo", "/std:c++17", "/EHsc", "/O2", "/fp:strict", "/MT",
                   "/W4", "/WX", "/LD", "/DMX_BUILD_DLL", source, f"/Fe:{output}",
                   "/link", f"/IMPLIB:{output.with_suffix('.lib').name}"]
    else:
        command = ["c++", "-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
                   "-fPIC", "-fvisibility=hidden", "-shared", source, "-o", output]
    subprocess.run(command, cwd=source.parent, check=True)
