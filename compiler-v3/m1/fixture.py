"""Live inputs and explicit scheduling hints for the first transfer."""


def adjust(value, key):
    return value + 3 if key == 7 else value


def make(variant="F0"):
    import modelx as mx

    if variant not in ("F0", "F1", "F2"):
        raise ValueError(variant)
    model = mx.new_model()
    base = model.new_space("Base", formula="lambda key: None")
    base.opening, base.H, base.g = 100.0, 2, 0.0
    base.adjust = adjust
    source = "adjust(opening, key)" if variant == "F2" else "opening"
    audit = "adjust(opening + t, key)" if variant == "F1" else f"{source} + t"
    formulas = {
        "rate": "lambda: 0.01",
        "balance": "lambda t: opening if t == 0 else balance(t - 1) * (1 + g)",
        "fee": "lambda t: balance(t) * rate()",
        "pv": "lambda t: 0.0 if t == H else (fee(t + 1) + pv(t + 1)) / 1.002",
        "audit": "lambda t: opening + t",
    }
    for name, formula in formulas.items():
        base.new_cells(name, formula=formula)
    derived = model.new_space("Derived", bases=base, formula="lambda key: None")
    derived.rate.formula = "lambda: 0.02"
    if variant != "F0":
        derived.audit.formula = f"lambda t: {audit}"
    if variant == "F2":
        derived.balance.formula = formulas["balance"].replace("opening", source)
    model.spec = {
        "sample": ["Base", 0, "pv", 0],
        "domains": {"rate": None, "balance": 0, "fee": 1, "pv": 0, "audit": 0},
        "report": {"name": "fee_pv", "root": "pv", "at": 0,
                   "forward": ["balance", "fee"], "reverse": ["pv"]},
        "external": {"function": "adjust", "key": 7,
                     "target": {"F0": None, "F1": "audit", "F2": "opening"}[variant]},
    }
    return model
