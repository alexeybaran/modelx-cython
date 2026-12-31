"""Build the standalone CY runtime and optional CY-CPP binding."""

import argparse
import os
from pathlib import Path
from shutil import copyfile


def build(output, *, binding=True):
    """Build an importable ``m1_cython`` package under output and return its path."""
    from Cython.Build import cythonize
    from setuptools import Distribution, Extension

    source = Path(__file__).resolve().parent
    output = Path(output).resolve()
    work = output / "build"
    package = output / "m1_cython"
    work.mkdir(parents=True, exist_ok=True)
    package.mkdir(exist_ok=True)
    runtime = work / "_runtime.py"
    copyfile(source / "runtime.py", runtime)
    extensions = [Extension("m1_cython._runtime", [str(runtime)])]
    init = "from ._runtime import bind\n"
    if binding:
        native = work / "_cpp.pyx"
        copyfile(source / "cy_native.pyx", native)
        extensions.append(Extension("m1_cython._cpp", [str(native)]))
        copyfile(source / "cy_binding.py", package / "_binding.py")
        init += (
            "\n\ndef load_cpp(library, contract, *, evidence=None):\n"
            "    from ._cpp import load\n"
            "    return load(library, contract, evidence=evidence)\n"
        )
    distribution = Distribution({
        "name": "m1_cython",
        # Cython 3.3.2 infers range types using a macro absent from CPython 3.12.
        "ext_modules": cythonize(
            extensions, compiler_directives={"language_level": 3, "infer_types": False},
        ),
    })
    if os.name == "nt":
        from setuptools.command.build_ext import build_ext

        class WindowsBuildExt(build_ext):
            def build_extensions(self):
                object_filenames = self.compiler.object_filenames

                def flat_filenames(sources, strip_dir=False, output_dir=""):
                    return object_filenames(sources, strip_dir=True, output_dir=output_dir)

                # These two sources have distinct basenames. Mirroring their absolute
                # paths inside build_temp can exceed MSVC's object and import library limits.
                self.compiler.object_filenames = flat_filenames
                try:
                    super().build_extensions()
                finally:
                    self.compiler.object_filenames = object_filenames

        distribution.cmdclass["build_ext"] = WindowsBuildExt
    command = distribution.get_command_obj("build_ext")
    command.build_lib = str(output)
    command.build_temp = str(work / "objects")
    distribution.run_command("build_ext")
    (package / "__init__.py").write_text(init, encoding="utf-8")
    return package


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runtime-only", action="store_true")
    args = parser.parse_args()
    print(build(args.output, binding=not args.runtime_only))


if __name__ == "__main__":
    main()
