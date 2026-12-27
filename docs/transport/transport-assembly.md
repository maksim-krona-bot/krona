# Matrix and vector assembly

A transport operator adds its contribution to caller-owned storage. A solver chooses the
variable order, supplies the mesh-to-entry map, initializes the storage once and commits
the result after checking diagnostics. Link `krona::transport_assembly` for the headers.
KRONA matrix and vector implementations also require `krona::linalg`.

## Choosing a target

| Operator input | How to select it | Storage |
| --- | --- | --- |
| One scalar equation and its right-hand side | `make_system_view(A, b, plan, exec, row, column)` | `SystemView` with rank-one `values`, `rhs` and an entry map |
| One scalar derivative | `make_matrix_view(A, plan, exec, row, column)` | `MatrixView` with `values` and an entry map |
| A block of derivatives | `make_block_view(A, plan, exec)` | `BlockView` with rank-three `blocks(entry, equation, variable)` and an entry map |
| A rectangular region | `subblock<Rows, Columns>(block, row, column)` | Borrowed subset of every block |
| One coefficient in each block | `component(block, row, column)` | `MatrixView` sharing the map |
| Consecutive cell equations | `rhs_pack<Count>(values, width, first)` | Strided `fields::ComponentPack` |

Include `<krona/transport/assembly/adapter.hpp>` for the native adapters. The arguments
`row` and `column` default to zero. With one index, the adapter selects the diagonal pair.
CSR allows only the pair (0, 0). In BSR the RHS always follows the equation row. Add the
RHS contribution of a given term only once, even if it depends on multiple variables.

## Example with seven unknowns per cell

The first five components belong to a compressible operator. Two scalar equations occupy
rows 5 and 6. In this example, a source in those two equations depends on all five flow
variables. Each local derivative has two rows and five columns.

```cpp
#include <krona/transport/assembly/adapter.hpp>
#include <krona/transport/balance/source.hpp>

namespace ta = krona::transport::assembly;
namespace bal = krona::transport::balance;

const auto full = ta::make_block_view(matrix, plan, exec);
const auto flow = ta::subblock<5>(full, 0, 0);
const auto scalars = ta::subblock<2>(full, 5, 5);
const auto cross = ta::subblock<2, 5>(full, 5, 0);
const auto scalar_1 = ta::component(scalars, 0, 0);
const auto values = Kokkos::subview(rhs.edit(exec), Kokkos::ALL(), 0);
const auto sources = ta::rhs_pack<2>(values, 7, 5);

bal::SourceOperator<> source(mesh, exec);
bal::AssemblyStatus<> status(exec);
status.begin_async();
source.add_components_async(sources, status, rates);
source.add_jacobian_async(cross, status, d_rates_d_flow);
(void)status.check();
matrix.commit();
rhs.commit();
```

The example assumes a shared graph, a compatible RHS distribution and initialized storage.
`rates(cell)` returns two densities and `d_rates_d_flow(cell)` returns their derivatives
in the selected unknowns. The solver supplies the derivative, including any conversion
between primitive and conservative variables. See [balance operators](transport-balance.md)
for the residual convention.

`flow` can be passed to a five-equation Jacobian operator, and `scalar_1` to a scalar
Jacobian operator. Offsets in nested selections are relative to their parent. The slices
preserve strides and perform no coefficient copies. `rhs_pack` takes a rank-one view in
cell-major order and borrows its allocation. Keep the parent storage alive until completion.
Noncontiguous selections can use separate scalar components and `krona::fields::pack`.

## Custom storage

Include `<krona/transport/assembly/views.hpp>` for aggregate descriptors and
`<krona/transport/assembly/slices.hpp>` for selection helpers. Initialize `BlockView{blocks, entries}`
or `SystemView{values, rhs, entries}` directly when supplying native Kokkos storage.

| Map | Extent | Meaning |
| --- | --- | --- |
| `diagonal` | `n_own` | Local diagonal entry of each owned row |
| `owner_entries` | `n_inner_faces` | Owner row, neighbour column, including MPI faces |
| `neighbour_entries` | `n_internal_faces` | Neighbour row, owner column, for two owned cells |

The map uses local mesh numbering. Different owned rows must never share writable entries.
Repeated faces in the same row may refer to the same entry. A cell-local source Jacobian
needs only `diagonal`. The caller owns graph consistency, disjoint inputs and outputs, halo
exchange and ordering across execution instances. Failed submissions can leave earlier
contributions in storage. Reinitialize the target before retrying.
