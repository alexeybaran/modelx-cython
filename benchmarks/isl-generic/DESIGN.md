# Generic prepared report design

## Calculation model

The compiler resolves qualified Cell identities from exported Space modules and their ItemSpace metadata. A statement represents a Cell plus its inherited and explicit integer arguments. The domain comes from the bound report axes and any Cell-specific extents. Explicit references describe the public boundary where model data is prepared and copied.

Integer analysis uses ISL piecewise affine expressions for indexes and guards. It supports signed arithmetic, constant multiplication, positive floor divisors, modulo, minimum and maximum, and conditional affine expressions. A supported read yields a relation from the consumer instance to the producer instance. The compiler reverses it for scheduling. Runtime branches stay in the Cell body. The dependency relation covers every possible read under such a branch.

The compiler supports nested ItemSpaces, direct child calls with positional arguments, parent-to-child initialization, and scalar selection from a fixed record. A selected record component retains dependencies on the entire record expression. The same statement code serves all policy, valuation-date and shock ordinals in its domain.

An explicit source accumulation over `range(count)` becomes a prefix recurrence with the original initial value and order. The initial forms cover addition, minimum, maximum and Boolean accumulation. Fixed and grouped coordinates use the same domain mechanism. Portfolio feedback is expressed through Cell dependencies across periods. ISL can move months outside policies when a monthly portfolio aggregate must precede the next period.

## Scheduling and storage

A versioned plan records statement identities, source reads, the parameter context, the exact producer closure of the requested outputs, the final schedule, and buffer capacities. The compiler delegates scheduling and control generation to `Program` and shares the existing renderer with the scalar, prefix and monthly frontends. It verifies all edges against the final order. The plan fails explicitly when ISL cannot schedule the supplied graph or compute an exact demand closure.

The compiler tests legal outer-axis variants of the ISL schedule. It compares verified storage layouts using constant sizes and a representative size for symbolic extents. The cost estimate is a selection heuristic. For a selected layout, the compiler uses the final schedule and producer/consumer maps to verify storage independently. Two instances may share a physical slot when the new write happens at or after the old value's final read. Generated statements evaluate the right-hand side before storing. Bounded rolling storage is considered before full extents. Requested output values are written directly to owned arrays.

This permits a policy-outer reserve with one horizon of cash flows and a rolling PV. A time-outer portfolio may require state for each policy between periods. A nested example can keep scalarized parent snapshots live while child shocks execute. When a report has trial inputs, the compiler propagates trial and callback dependence through the graph. The first run retains invariant values crossing into trial calculations and saves independent report outputs. Later trials use an ISL control tree restricted to trial-dependent statements. Rebinding discards this cache. Binding, workspace, cached outputs and returned outputs are measured separately.

## Correctness boundary

ISL proves precedence for the integer relations supplied to it. Formula discovery, bounds, runtime conditions, financial arithmetic, storage assignment and result validation belong to the compiler and its tests. A dependence cycle among same-instance calculations requires a separate financial solution method. The external solver chooses its own candidates and stopping criteria.

The initial source subset covers numeric scalar Cells over bounded integer domains, typed data, guarded execution, supported ordered reductions and explicit callable boundaries. It currently uses one static report schedule per specification. Scalar bounds and integer proof assumptions are checked at binding. Complex irregular indexes, general Python loops, arbitrary exceptions and automatic scheduling of multiple operations sharing mutable state require further analysis. The frontend rejects unsupported expressions with their exported Cell and line. It rejects runtime-conditional dependencies on calculations that it knows can fail, including declared callbacks and certain arithmetic. Supported arithmetic assumes results fit their declared numeric type. Integer overflow checks and conservative floating-point compiler flags are enabled for generated reports. Exact verification concerns the documented fixtures and reference evaluation order.

The existing SEC, scalar and monthly planner entry points retain their established lowering and compatibility contracts. Full DV01, Bermuda EBS, dynamic instrument universes, parallel execution and GPU execution are separate integrations.
