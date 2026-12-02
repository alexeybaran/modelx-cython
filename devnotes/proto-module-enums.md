# Prototype: IntEnum classes held in a model module

Round 5 prototype for self-contained enums. It is not part of the layered series.

A model can carry its enum source in its own folder: `space.new_module("enums", "enums.py", src)`
(modelx ModuleIO), with formulas that spell `enums.Kind.DEATH` and `enums.Sex[name]`. Two things
stood in the way:

1. **modelx's export runtime could not load the module.** `_mx_sys.io_types` only knows `PandasIO`, so
   importing the export raised `KeyError: 'ModuleIO'`. The fix is in modelx: see
   `proto-export-moduleio.patch` in this folder, against alexeybaran/modelx f83a55a. The push to that
   repository was refused, so the patch is kept here. Apply it with `git am`.
2. **The compiler only knew IntEnum classes held directly by a Reference (`self.Kind.DEATH`).**
   With classes from a module (`__module__ == '<unnamed module>'`), it lowered no member to a C constant
   and crashed with `ModuleNotFoundError` when a Cell holding a member returned it to Python.

## The change

- **Recognising module classes.** A module Reference whose module defines enum-safe IntEnum classes is
  an enum definition, exactly as an IntEnum class Reference is. The tracer records the module's classes
  (`module_enums`), and the Reference becomes fixed (read-only) in the compiled model.
- **One helper for member reads.** `enums.definition_key` and `member_key` name the definition a member
  read uses: `self.Ref.M` gives `Ref`, and `self.Ref.Class.M` gives `Ref.Class`. The 9 matchers of
  `self.<Ref>.<member>` in enums, key_facts, frame_reads, reductions and table_cells now use them.
  Constants, comparisons, member tuples, typed arguments, table key parts, sum bounds and member
  locals therefore apply unchanged.
- **Finding the class at run time.** A module-held class cannot be imported by its module name. It is
  found by qualname within the compiled package (`runtime.table_cells.module_enum_member`). It is
  registered there when the generated `_mx_assign_refs` binds the module Reference.

The generated code for the module form mirrors the class-Reference form line for line. The generated
package of a class-Reference model is byte-identical to 59e8036.

## Where a module is less safe than a pickled class, and the guards

| Risk | Guard |
|---|---|
| The module file is edited after the build. Constants are baked in at build time, and the compiled package reads `enums.py` from its own folder when it is imported. | At binding, each class's members are compared with the build's. A difference raises `TypeError` and asks for a rebuild (tested). A pickled class has the same exposure when its source module is edited, and no check (unchanged). |
| The Reference is rebound on the compiled model. | Same as for a class Reference: the Reference is read-only (`AttributeError`, tested), and a subclass rebinding it raises in `_mx_check_enum_schema`. |
| Two model modules each define a class with the same name. Every module-held class has the module name `<unnamed module>`. | If two classes with the same qualname have different members, the build stops with an error naming the class. Classes with equal members are interchangeable for values, though the member objects are not identical. The runtime registry is keyed by compiled package, so two compiled models do not collide. |
| An attribute of the module is reassigned at run time (`enums.Kind = ...`). | Not guarded, the same as mutating a class held by a Reference. |
