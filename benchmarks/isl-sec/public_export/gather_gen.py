"""build.py imports the recursive gather API even when only building loops."""

SETUP = None


def generate(*args, **kwargs):
    raise RuntimeError("The two-loop comparison does not build the recursive gather module")
