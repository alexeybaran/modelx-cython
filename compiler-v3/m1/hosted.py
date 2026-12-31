"""Package a single prepared contract with its selected Python runtime."""
import hashlib
from importlib.machinery import EXTENSION_SUFFIXES
import json
from pathlib import Path
import shutil
import tempfile

from .cpu_build import DLL_SUFFIX, build_library
from .cpp import emit
from .planner import export, verify


def package(plan, folder, route, *, extensions=None, evaluator=None):
    """Install into a fresh package. Optional extensions must match the host ABI."""
    verify(plan)
    if route not in ("PY", "CY", "PY-CPP", "CY-CPP"):
        raise ValueError(route)
    dest = Path(folder)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temporary:
        staged = Path(temporary) / "package"
        _install(plan, staged, route, extensions, evaluator)
        staged.rename(dest)


def _install(plan, dest, route, extensions, evaluator):
    export(plan, dest)
    module = dest / "forecast.py"
    if route == "PY":
        module.rename(dest / "__init__.py")
    else:
        module.unlink()
        imports = []
        if route.startswith("CY"):
            if extensions is None:
                raise ValueError("compiled runtime required")
            source = Path(extensions) / "m1_cython"
            target = dest / "m1_cython"
            target.mkdir()
            for name in ("_runtime", "_cpp") if route.endswith("-CPP") else ("_runtime",):
                image = next((source / (name + suffix) for suffix in EXTENSION_SUFFIXES
                              if (source / (name + suffix)).is_file()), None)
                if image is None:
                    raise FileNotFoundError(source / (name + EXTENSION_SUFFIXES[0]))
                shutil.copyfile(image, target / image.name)
            (target / "__init__.py").write_text("", encoding="utf8")
            imports.append("from .m1_cython._runtime import bind as _bind")
            if route.endswith("-CPP"):
                shutil.copyfile(source / "_binding.py", target / "_binding.py")
                imports.append("from .m1_cython._cpp import load as _load")
        else:
            for name in ("runtime", "cy_binding"):
                shutil.copyfile(Path(__file__).with_name(name + ".py"), dest / ("_" + name + ".py"))
            imports += ["from ._runtime import bind as _bind", "from ._cy_binding import load as _load"]
        backend = "None"
        if route.endswith("-CPP"):
            if evaluator is None:
                raise ValueError("compiled evaluator required")
            source = Path(evaluator)
            receipt = json.loads(source.with_suffix(".json").read_bytes())
            library = dest / ("evaluator" + DLL_SUFFIX)
            shutil.copyfile(source, library)
            digest = hashlib.sha256(library.read_bytes()).hexdigest()
            if receipt != {"identity": plan["identity"], "sha256": digest}:
                raise ValueError("evaluator does not match the prepared plan")
            imports[:0] = [
                "from hashlib import sha256 as _sha256",
                "from pathlib import Path as _Path",
                f"_library = _Path(__file__).with_name({library.name!r}).resolve(strict=True)",
                f"if _sha256(_library.read_bytes()).hexdigest() != {digest!r}:",
                "    raise ValueError('installed evaluator does not match the prepared plan')",
            ]
            imports.append(f"_backend = _load(_library, {plan['contract']!r})")
            backend = "_backend"
        imports.append("\ndef bind(rows, growth=0.0, callback=None):")
        imports.append(f"    return _bind({plan!r}, rows, growth, callback, {backend})")
        (dest / "__init__.py").write_text("\n".join(imports) + "\n", encoding="utf8")
    manifest = dest / "manifest.json"
    info = json.loads(manifest.read_bytes())
    info["route"] = route
    del info["module_sha256"]
    info["files"] = {file.relative_to(dest).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
                     for file in sorted(dest.rglob("*")) if file.is_file() and file != manifest}
    manifest.write_text(json.dumps(info, indent=2), encoding="utf8")


def evaluator(plan, output):
    """Build one private native evaluator for both Python binding experiments."""
    verify(plan)
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as build:
        source = emit(plan, Path(build), binding=True)
        build_library(source, output)
    receipt = {"identity": plan["identity"], "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
    output.with_suffix(".json").write_text(json.dumps(receipt), encoding="utf8")
    return output
