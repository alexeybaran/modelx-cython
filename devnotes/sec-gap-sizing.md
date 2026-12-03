# Compiler gaps from the `_SEC` higher-level models: sizing

Round 5, on `r5/reads-no-recorder` (e23959e). These are sizing results only. Each gap was reproduced with a small
model on this tree. None of the possible rules below is built; the owner decides any performance work. Values
equal live in every reproduction.

## CI_UK (2.42x)

**`pivot_interp`'s `.loc[group]`.** The warning was a false report of the read audit, fixed in e23959e. The
prefix view is lowered, and so are the walk of `sub.index` and both `sub.loc[lo, column]` reads. A count of
`DataFrame.loc` calls in the compiled run gives 0.

**The pandas calls (382 per pass of 14 projections).** They come from the row-field reads `model_point()["x"]`.

- The sample traces a second instance of the model in which `joint_sex` and `joint_smoker` are blank, so those
  columns are float NaN there.
- `tracer.frame_schema` keeps only the columns every traced frame has with one kind, so it drops those two.
- A row read by field is compiled for the frame's full column list (signature kind -4). At run time, `_decide`
  finds that the real frame has more columns and gives every row-field read of the frame slot -1. Every read
  then runs on pandas. Values stay right.
- These reads are per policy, not per step.

Reproduced: 0 `Series.__getitem__` calls with one traced frame, 6 with the second instance.

The options:
- In the model text, read the label columns as text, or drop the second traced instance.
- In the compiler, the dropped mixed-kind item (kind `'obj'`): about 10–15 tracer lines.

**`pivot_interp` itself.**
- `sorted`/`max`/`min` over the `ages` list are loops on Python objects. Compiling them natively would take about
  40–70 lines.
- A text form that is native today: `i = min(max(int(sub.index.searchsorted(x, side="right")), 1), n - 1)`, with
  `lo, hi = int(sub.index[i - 1]), int(sub.index[i])`. This assumes the ages are sorted within each group, which a
  run-time check guards.
- A text `column` argument gives a dict cache; an int column gives the numeric cache under the same spec.

**Label accessors with a parameter (`sex(life)`).** A text field read by a name chosen at run time stays on
pandas. Compiler support would be about 25–35 lines. In the model text, one accessor per life is native today.

## WholeLife_US `claims(t, ALL)` (+161k instructions per projection)

The text is an `if`/`elif` statement with `return sum(claims(t, k) for k in (DEATH, LAPSE, MATURITY))`, and the
labels are plain int References.

**What the compiled code does.**
- The sum over the literal tuple is unrolled: an F64Sum with three `f64_add`. The cache is the dense C array
  `[t][kind]`.
- With plain int References, every evaluation compares `kind == self.X` on Python objects.
- An IntEnum makes those compares C constants and recovers about 25% of the gap (measured 1.91M → 1.44M).

**Why no rule makes it equal to the split.** The rest of the gap comes from the shape of one Cell keyed
`(t, kind)`: the dispatch, 2-D cache entries, the F64Sum and the generator's `try`. Plain adds cannot replace the
compensated `sum()` without changing values.

The recommendation is the released split form, or an IntEnum.

**A separate finding.** A reduction inside a conditional *expression* is hoisted into an `object` local, so its
float result is boxed on every evaluation. Typing that local from the formula's C return type would take about
12–20 lines. It is held for the owner; WholeLife does not use this form.

## DIA_US `guarantee_mths_pricing` (1.667x)

The power `v ** ((s - tk) / 12.0)` runs on objects on both paths. The power pass runs after the frame lowering and
cannot prove the kinds of `tk`, `s` or the exponent, for three reasons:

- the pandas fallback loop binds `tk`, and only a `range()` loop target has a kind;
- the classifier does not know the kinds of the table provider's reads (`label_ll`);
- the duplicated loop body gives every body local two assignments, which defeats single-assignment proofs. A
  local annotated `float` stays boxed for this reason.

The rule would come in two parts:
- (a) the provider read kinds: about 10–15 lines;
- (b) C locals of the typed copy of the loop only: about 40–70 lines.

Typing the fallback path itself would not be equivalent, because its labels can be floats or objects.

The model-text alternative is to move the power into a Cell with an int parameter, as `annuity_factor_at` does.

## IP_UK (tuples 7.69x, lists 2.33x)

**Tuple-valued cells.** The vector layer lowers lists only. Writing the cells with lists is native today. Tuple
support would be contained in vectors.py but sizeable: about 200–300 lines and about 200 test lines. Tuples are
hashable and compare equal only to tuples, so every value that falls back to Python would have to be a real tuple.

**With lists: `return [x] + [comprehension]`.** Concatenating two vector expressions is not lowered, assigned or
returned. It builds a Python list, concatenates it, and copies it with `vec_of`. `vec_of` on an F64Vec does not
copy.

Two text forms are native today:
- `out = [0.0] * n`, index writes in a `range` loop, then `return out` (recommended);
- `out = [x]` with `out.append(...)` in a loop.

The compiler rule would take about 80–140 lines.
