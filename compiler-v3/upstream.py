"""Run pinned upstream functional controls in dedicated, disposable environments."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

MX = "2ea9cd2195c400e054b494c9646c0265cf11e9a7"
CY = "14863cf22196860031d519ac4d012602bc645d3b"
LIFE = "21d25847c7dc19ee0c9eb4a2f787269a5a92bb8a"
NX = {"3.10": "2.7", "3.11": "2.8", "3.12": "3.2", "3.13": "3.4", "3.14": "3.5"}
INTEGRATION = {"ubuntu": ("3.10", "3.11", "3.13", "3.14"),
               "windows": ("3.11", "3.13", "3.14"), "macos": ("3.11", "3.14")}


def matrix(mac):
    for os_name, versions in INTEGRATION.items():
        if (os_name == "macos") != mac:
            continue
        for suite, selected in (("modelx", NX), ("unit", NX), ("integration", versions)):
            for version in selected:
                yield dict(os=os_name + "-latest", python=version, suite=suite)
    if not mac:
        for suite in ("modelx", "compiler"):
            yield dict(os="ubuntu-latest", python="3.14t", suite=suite)


def run(suite, version, root):
    import sysconfig
    free = version.endswith("t")
    assert free == bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    assert version.rstrip("t") == "%d.%d" % sys.version_info[:2]
    if free and suite == "modelx":
        os.environ["PYTHON_GIL"] = "0"
    else:
        os.environ.pop("PYTHON_GIL", None)

    def checkout(repo, sha):
        dest = root / repo.split("/")[-1]
        subprocess.run(["git", "init", "-q", str(dest)], check=True)
        subprocess.run(["git", "fetch", "--depth=1", "--no-tags",
                        "https://github.com/" + repo + ".git", sha], cwd=dest, check=True)
        subprocess.run(["git", "checkout", "-q", "--detach", sha], cwd=dest, check=True)
        return dest

    mx = checkout("fumitoh/modelx", MX)
    env = root / "env"
    subprocess.run([sys.executable, "-m", "venv", str(env)], check=True)
    tools = env / ("Scripts" if os.name == "nt" else "bin")
    os.environ["PATH"] = str(tools) + os.pathsep + os.environ["PATH"]
    os.environ["VIRTUAL_ENV"] = str(env)
    python = str(tools / ("python.exe" if os.name == "nt" else "python"))
    install = [python, "-m", "pip", "install"]
    subprocess.run(install + ["--upgrade", "pip"], check=True)
    if suite == "modelx":
        cwd = mx
        os.environ["NETWORKX_VERSION"] = NX[version.rstrip("t")]
        req = "requirements-freethreaded.txt" if free else "requirements-travis.txt"
        lines = (mx / req).read_text().splitlines()
        life = checkout("lifelib-dev/lifelib", LIFE)
        # Resolve the redirected editable dependency at a reviewed commit.
        assert sum("git+" in line and "lifelib" in line for line in lines) == 1
        frozen = root / "requirements.txt"
        frozen.write_text("\n".join(line for line in lines if "git+" not in line or "lifelib" not in line) + "\n")
        subprocess.run(install + ["-r", str(frozen), "-e", str(mx), "-e", str(life)],
                       cwd=mx, check=True)
        subprocess.run([python, "-I", "-c",
                        "from pathlib import Path; import modelx, lifelib, sys; "
                        "assert Path(modelx.__file__).resolve().is_relative_to(Path(sys.argv[1])); "
                        "assert Path(lifelib.__file__).resolve().is_relative_to(Path(sys.argv[2]))",
                        str(mx.resolve()), str(life.resolve())], cwd=root, check=True)
        tests = ["modelx/tests/"]
        if free:
            tests = ["modelx/tests/export", "--deselect", "modelx/tests/export/test_lifelib.py::test_assets"]
    else:
        cwd = checkout("fumitoh/modelx-cython", CY)
        subprocess.run(install + [str(mx)], check=True)
        if suite == "integration":
            subprocess.run(install + [str(checkout("lifelib-dev/lifelib", LIFE)),
                                      "pandas", "openpyxl", "psutil"], check=True)
            if os.name == "nt":
                os.environ["PYTEST_ADDOPTS"] = f'--basetemp="{(root / "t").as_posix()}"'
        subprocess.run(install + ["-e", ".", "pytest"], cwd=cwd, check=True)
        tests = ["modelx_cython/tests/"]
        for module in ("annuallife", "uslib", "samples"):
            path = "modelx_cython/tests/test_" + module + ".py"
            if suite == "unit":
                tests.append("--ignore=" + path)
            elif free:
                tests += ["--deselect", path + ("::test_mx2cy_with_lifelib" if module == "samples" else "")]
    subprocess.run([python, "-m", "pip", "check"], check=True)
    subprocess.run([python, "-m", "pip", "freeze"], check=True)
    subprocess.run(["pytest", *tests], cwd=cwd, check=True)


if __name__ == "__main__":
    if sys.argv[1] == "matrix":
        print(json.dumps({"include": list(matrix(sys.argv[2] == "macos"))}))
    else:
        suite, version = sys.argv[1:]
        if not any(r["suite"] == suite and r["python"] == version
                   for mac in (True, False) for r in matrix(mac)):
            raise SystemExit("Unknown upstream job")
        short = "C:/" if os.name == "nt" and os.getenv("GITHUB_ACTIONS") == "true" else None
        with tempfile.TemporaryDirectory(dir=short) as folder:
            run(suite, version, Path(folder))
