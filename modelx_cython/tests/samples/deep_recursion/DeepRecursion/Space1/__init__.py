from modelx.serialize.jsonvalues import *

_formula = None

_bases = []

_allow_none = None

_spaces = []

# ---------------------------------------------------------------------------
# Cells

def foo(range):
    if 1 == 2:
        return foo(range)
    if range == 0:
        return 0
    else:
        return foo(range - 1) + 1


def stock(i):
    if i == 0:
        return 2.0
    return closing(i - 1) + 1.0


def closing(i):
    month = i + 1
    increment = seed(month) if month <= 100_000 else 0.0
    return stock(i) + increment


def seed(i):
    return 0.5 if i == 1 else seed(i - 1) if i > 1 else 0.0


def future(i):
    # Values above 10 have no upper boundary within the cache.
    # Keep the checked recursive path for supported queries.
    return 0 if i == 10 else future(i + 1) + 1


def derived(i):
    return future(i) + 1


def capital(i):
    if i == 0:
        return 2
    return capital(i - 1) + 1


def reserve(i):
    if i == 100_000:
        return capital(i)
    return capital(i) + reserve(i + 1)
