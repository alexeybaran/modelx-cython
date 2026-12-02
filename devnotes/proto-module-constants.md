# Prototype: label families as modules of int constants ("Option A")

A round 5 prototype, on top of `r5/proto-module-enums`. It is not part of the layered series.

One stored module per label family holds plain ints:

```python
space.new_module("AvTiming", "AvTiming.py", path)    # BEF_WD = 0 / BEF_INV = 1 / EOM = 2
```

Formulas then spell `timing == AvTiming.BEF_WD`, `av_pp_at(t, AvTiming.BEF_INV)` and `Kind.LAPSE`.
The labels are ints in Python as well.

## Facts

**Live modelx** (f83a55a):
- One `ModuleData` IOSpec and one `.py` file per family. With 40 families, write takes 0.01 s, read
  0.02 s, and importing the export 0.017 s.
- A write, copy, read round trip gives equal values.
- A family constant works where an int constant does, including as a `match` value pattern.
- It cannot be a default argument value. `def f(t, timing=AvTiming.EOM)` raises `NameError` when the
  formula is defined; no Reference is in scope then.

**Export:** this needs the ModuleIO loader (`proto-export-moduleio.patch`) at export time only. The
loader is copied into the exported package, which then imports under any modelx.

**Compiler before this change** (59e8036 and the module-enum prototype):
- `Kind.LAPSE` stays a Python attribute lookup.
- An int argument's cache is sized by the traced values. A label the sample never passed raises
  `IndexError` (`av_pp_at(0, AvTiming.EOM)`).

## The change

- **Tracer:** a module held in the model (`<unnamed module>`) records its public int constants
  (`module_constants`). Importable modules (`np`, `http`) are left as they are.
- **Definitions:** such a module Reference is an enum definition keyed by its own name, exactly as an
  IntEnum class Reference is. It is fixed (read-only), and `self.Kind.LAPSE` gets a C constant in
  comparisons, member tuples, typed arguments, table key parts, member locals and sum bounds. All of
  this is the existing enum layer, unchanged.
- **Cache range:** a Cell parameter compared (`==`, `!=`, `in` a tuple) with one family's constants in
  its own formula takes that family's range. Its dense cache covers every label
  (builder `_widen_to_families`, the same widening an IntEnum argument gets).
- **Edit guard:** when the Reference is bound, the module's constants are compared with the build's.
  A module edited after the build raises `TypeError`.

**No cell-wrapping scaffold.** Values are ints in Python too. No `enum_member` is generated, and a Cell
holding a label returns the int, as live does.

## Guards and semantics

- **Module file edited after the build:** checked at binding; raises (tested).
- **Reference rebound on the compiled model:** read-only, raises `AttributeError` (tested).
- **Attribute reassigned at run time** (`Kind.LAPSE = 5`): not guarded. The compiled constant keeps
  the build value. This is the same as for enum classes.
- **Two families sharing a value:** ints compare equal across families (`AvTiming.BEF_INV == Kind.LAPSE`
  is true in live, the export and the compiled model alike). Nothing can tell them apart. An IntEnum
  member of one class also equals an int, but members of two classes are distinct objects with
  distinct `repr` and `.name`.
- **A parameter compared with constants of two families** is left with its traced range, not widened.
- **A parameter only passed on** (a table key, an argument to another Cell) and never compared is also
  not widened. Size it with `cells_param_size` as before.

## Labels read from a file

The Enum form writes `Sex[label]`. With plain modules, the natural spellings are
`getattr(Sex, label)` or a dict kept in the module (`BY_LABEL = {"M": M, "F": F}`, then
`Sex.BY_LABEL[label]`). Both compile and run as Python object operations. That is fine where they are
used: at load, on pandas frames in Data.
