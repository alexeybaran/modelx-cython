"""Compile the stock scalar fixtures on Linux, then audit the native DeepRecursion result."""
import ast
import os
from pathlib import Path
import resource
import subprocess
import sys


def check(work):
    sample, = work.glob("temp[0-9]*/samples/deep_recursion")
    package = sample / "DeepRecursion_nomx_cy"
    tree = ast.parse((package / "_mx_classes.py").read_text())
    groups = []
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or not fn.name.startswith("_mx_loop_fill_"):
            continue
        assert any(isinstance(node, ast.For) for node in ast.walk(fn))
        stores = {n.value.attr[3:] for n in ast.walk(fn) if isinstance(n, ast.Subscript)
                  and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Attribute)
                  and n.value.attr.startswith("_v_")}
        groups.append(sorted(stores))
    # Unsupported out-of-domain look-ahead must keep the checked call path.
    assert sorted(groups) == [["capital", "reserve"], ["closing", "seed", "stock"], ["foo"]], groups
    print("DeepRecursion cache writes in generated loops", groups, flush=True)
    subprocess.run([sys.executable, "-c", """
from importlib.machinery import ExtensionFileLoader
from DeepRecursion_nomx_cy import _mx_classes, mx_model
assert isinstance(_mx_classes.__loader__, ExtensionFileLoader)
space = mx_model.Space1
for i in [0, 1, 3, 9999, 77777, 100000, 11]:
    assert space.reserve(i) == (100001-i)*(100004+i)//2
    assert space.capital(i) == i+2
    assert space.closing(i) == 2.5 + 1.5*i - (0.5 if i == 100000 else 0)
    assert space.stock(i) == 2 + 1.5*i
    assert space.foo(i) == i
print("Native scalar values passed for incremental fills, both directions and cache revisits")
"""], cwd=sample, check=True)


if __name__ == "__main__":
    compiler, work = (Path(x).resolve() for x in sys.argv[1:])
    work.mkdir(parents=True, exist_ok=False)
    resource.setrlimit(resource.RLIMIT_STACK, (8 * 1024**2, resource.getrlimit(resource.RLIMIT_STACK)[1]))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(compiler), os.getenv("PYTHONPATH", "")]),
               CFLAGS="-O0 -g0", CXXFLAGS="-O0 -g0", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                    str(compiler / "modelx_cython/tests/test_samples.py"),
                    "-k", "deep_recursion or locked_spaces", "--basetemp", str(work / "generated")],
                   cwd=work, env=env, check=True)
    check(work / "generated")
