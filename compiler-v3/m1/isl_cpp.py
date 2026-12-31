"""Lower a resolved ISL report and its demand plan to the native book ABI.

The planner owns the model, results and field types. A reader can supply
an additional integer row identifier. No file paths belong to the layout.
"""
import json
import math
import re


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def symbol(name):
    require(re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name), f"Invalid native symbol {name!r}")
    return name


def layout(request, fixed, demand, spec, identity):
    """Return a backend view and private integer extents without modifying either plan."""
    inputs = fixed["inputs"]
    columns = fixed["quantities"]
    names = [q["name"] for q in columns]
    result = request["results"]
    require(names and names == result["quantities"] and len(set(names)) == len(names)
            and [q["index"] for q in columns] == list(range(len(columns)))
            and inputs["T"] == result["T"] == demand["inputs"]["T"]
            and inputs["points"] == result["points"]
            and fixed["horizon"]["constant"] == demand["horizon"]["constant"] == request["horizon_cell"],
            "Planner changed the requested interface")
    require(fixed["structured_control"] and fixed["scheduler"] == request["engine"] == "isl"
            and not request["capture_events"] and not fixed["policy_bounds"]
            and not fixed["month"].get("start") and not fixed["month"]["max_delay"]
            and not any(q["delay"] for q in columns), "Unsupported schedule")
    # Both planner routes specialize the same calls, including constant keys.
    # Use their instance identities directly. Reconstructing names from labels
    # would lose the planner's alias and collision rules.
    require([{k: q[k] for k in ("name", "cell", "delay")} for q in columns]
            == demand["quantities"], "Report producers differ between plans")
    sources = {c["name"]: c["source"] for c in fixed["month"]["cells"]}
    require(all(sources.get(q["cell"]) == result["calls"][q["name"]][0] for q in columns),
            "Report producer differs from the requested Cell")
    fields = input_fields(request, fixed, demand, identity)
    view = dict(fixed, model=symbol(request["space"]), inputs=dict(inputs, fields=fields))
    return view, domains(request, demand, spec)


def domains(request, demand, spec):
    sizes = spec.get("spaces", {}).get(request["space"], {}).get("cells_param_size", {})
    if sizes:
        require(sizes.get(request["time_param"], 0) >= request["results"]["T"], "Report exceeds time domain")
    axes = {}
    for cell in demand["demand_cells"]:
        if cell["abi"] == ["i64"] and not cell["time"]:
            key, = cell["params"]
            size = sizes.get(key)
            require(type(size) is int and size > 0, f"Missing integer domain for {key}")
            axes[cell["name"]] = dict(argument=key, extent=size)
    return axes


def input_fields(request, fixed, demand, identity):
    inputs = fixed["inputs"]
    fields = {f["name"]: f for f in inputs["fields"]}
    require(len(fields) == len(inputs["fields"]), "Duplicate input field")
    for field in demand["inputs"]["fields"]:
        source = fields.get(field["name"], {})
        require(all(source.get(k) == v for k, v in field.items()), "Inconsistent demand field")
    points = inputs["points"]
    driver = dict(name=symbol(identity), role="policy", dtype="i64", shape=[points])
    require(fields.setdefault(identity, driver) == driver, "Invalid identity column")
    if identity in request["data"]:
        declared = request["data"][identity]
        require(declared["dtype"] == "int64" and declared["shape"] == [points],
                "Identity differs from the model")
    return [fields[key] for key in sorted(fields)]


def metadata(fields, points, months):
    rows, shapes = [], []
    for f in fields:
        name = symbol(f["name"])
        require(f["dtype"] in ("i64", "f64"), "Unsupported input type")
        rows.append(f'    {{"{name}", {int(f["dtype"] == "i64")}, 0, {int(f["role"] == "policy")}}},')
        shapes.append("{" + ", ".join(map(str, f.get("shape", []))) + "}")
    maximum = max(math.prod(f.get("shape", [])) for f in fields)
    return "\n".join([
        "#pragma once", "#include <vector>",
        "struct PilotField { const char* name; int is_int, is_single, per_policy; };",
        f"inline constexpr i64 META_P = {points}, META_T = {months};",
        "inline constexpr PilotField META_FIELDS[] = {", *rows, "};",
        f"inline constexpr int META_FIELDS_N = {len(fields)};",
        "static const std::vector<std::vector<i64>> CSV_SHAPES = {" + ", ".join(shapes) + "};",
        f"inline constexpr i64 CSV_MAX_ELEMENTS = {maximum};", "",
    ])


def book_binding(fields, demand_fields=None):
    members, bindings = [], []
    query = demand_fields is not None
    prefix = "v" if query else "f"
    for index, column in enumerate(fields):
        name = column["name"]
        if query and name not in demand_fields:
            continue
        kind = {"i64": "i64", "f64": "double"}[column["dtype"]]
        scalar = query and column["role"] == "scalar"
        members.append(f"    {kind if scalar else f'const {kind}*'} v_{name};")
        bindings.append(f"    book.{prefix}_{name} = {'*' if scalar else ''}input.template column<{kind}>({index});")
    declaration = ["struct Book {", "    i64 nrows;", *members, "};"] if query else []
    return "\n".join([*declaration,
        "template<class Prepared> static Book bind_book(const Prepared& input) {",
        "    Book book{};", "    book.nrows = input.rows();", *bindings, "    return book;", "}", ""])


def report_headers(schedule, generator):
    """Use the existing C++ generator directly on the scheduled operations."""
    inputs = schedule["inputs"]
    fields = inputs["fields"]
    columns = [q["name"] for q in schedule["quantities"]]
    meta = metadata(fields, inputs["points"], inputs["T"])
    model = generator(schedule, "f64").header()
    require("({" not in model, "Unsupported GNU expression")
    cells = {i: name for name, i in schedule["errors"]["cell_ids"].items()}
    names = [cells.get(i, "") for i in range(max(cells, default=0) + 1)]
    binding = "\n".join(["#pragma once",
        "inline constexpr const char* META_QUANTITIES[] = {" + ", ".join(map(json.dumps, columns)) + "};",
        "inline constexpr const char* META_FAULT_NAMES[] = {" + ", ".join(map(json.dumps, names)) + "};",
        book_binding(fields)])
    return {"model.h": model, "join_meta.h": binding, "meta.h": meta}
