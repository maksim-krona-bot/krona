#include <krona/transport/incompressible/boundary/convection_inflow.hpp>
#include <krona/transport/incompressible/boundary/momentum_boundary.hpp>
#include <krona/transport/incompressible/momentum_source.hpp>
#include <krona/transport/incompressible/pressure_source.hpp>
#include <krona/transport/incompressible/relaxation.hpp>
#include <krona/transport/incompressible/status.hpp>
#include <krona/transport/incompressible/transpose_viscous.hpp>

#include <harness/runner.hpp>
#include <harness/snapshot.hpp>
#include <krona/boundary/physical/manager.hpp>
#include <krona/fields/pack.hpp>
#include <krona/mesh/device/aux_storage.hpp>
#include <krona/mesh/device/mesh_storage.hpp>
#include <krona/mpi/collectives.hpp>
#include <krona/numerics/gradient/correction.hpp>
#include <krona/numerics/time/derivative.hpp>
#include <krona/transport/scalar/convection/operator.hpp>
#include <krona/transport/scalar/diffusion/operator.hpp>
#include <krona/transport/balance/source.hpp>
#include <krona/transport/scalar/status.hpp>
#include <krona/transport/transient/history.hpp>
#include <krona/transport/transient/mass.hpp>
#include <krona/transport/transient/operator.hpp>
#include <krona/transport/transient/status.hpp>

#include <Kokkos_NumericTraits.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace krona;
namespace inc = transport::incompressible;
namespace bp = boundary::physical;
namespace ts = transport::scalar;
namespace td = transport::scalar::diffusion;
namespace tc = transport::scalar::convection;
namespace tt = transport::transient;
namespace gr = numerics::gradient;
using Exec = execution::ExecutionSpace;
using Space = typename Exec::memory_space;
using Real = ComputeReal;
using Vec = math::Vector3<Real>;
using Model = bp::Incompressible<thermodynamics::ConstantDensity<Real>, false>;
using AllStatus = diagnostics::Status<Exec, ts::DiagnosticGroup, transport::balance::DiagnosticGroup, tt::DiagnosticGroup, inc::DiagnosticGroup>;
using test::check;
using test::host_snapshot;

/// @brief Computes an absolute tolerance keeping strict FP64 checks while scaling with FP32/MIXED precision.
template<class A = Real, class B = Real>
double scaled_tol(double fp64_tol, double scale = 1.0, double factor = 128.0) {
    const double eps = std::max({static_cast<double>(Kokkos::epsilon_v<A>),
                                 static_cast<double>(Kokkos::epsilon_v<B>),
                                 static_cast<double>(Kokkos::epsilon_v<GeometryReal>)});
    const double mag = std::max(1.0, std::abs(scale));
    return std::max(fp64_tol, factor * eps * mag);
}

/// @brief Minimal host mesh fixture holding primary arrays and auxiliary views.
struct Fixture {
    mesh::host::MeshPart host;
    mesh::host::MeshAuxConnectivity connectivity;
    mesh::host::MeshAuxGeometry geometry;
};

/// @brief Owns device mesh, auxiliary buffers, and optional boundary layout for a fixture.
struct Attached {
    mesh::device::MeshStorage<Exec> mesh;
    mesh::device::AuxConnectivityStorage<Exec> connectivity;
    mesh::device::AuxGeometryStorage<Exec> geometry;
    boundary::BoundaryLayout<Exec, Real> layout;

    Attached(const Fixture& f, const Exec& exec)
        : mesh(f.host, {}, exec),
          connectivity(f.connectivity, exec),
          geometry(f.geometry, exec),
          layout(f.host, mesh.view(), exec) {}
};

/// @brief Builds cell-to-face CSR lists covering all owned cells.
void build_cell_faces(Fixture& f) {
    auto& m = f.host;
    auto& c = f.connectivity;
    c.active_mask = mesh::AuxConnType::CellFaces;
    c.n_faces = m.n_faces;
    c.n_cells_own = m.n_own;
    c.cell_faces_offsets = {0};
    for (LocalIndex cell = 0; cell < m.n_own; ++cell) {
        for (LocalIndex face = 0; face < m.n_faces; ++face) {
            const auto k = static_cast<std::size_t>(face);
            if (m.face_owner[k] == cell || m.face_neigh[k] == cell) c.cell_faces.push_back(face);
        }
        c.cell_faces_offsets.push_back(c.cell_faces.size());
    }
}

/// @brief Appends a face and its exact diffusion metrics to `f`.
void add_mesh_face(Fixture& f, LocalIndex owner, LocalIndex neigh,
                   GeometryReal fx, GeometryReal fy, GeometryReal fz,
                   GeometryReal nx, GeometryReal ny, GeometryReal nz,
                   GeometryReal area, mesh::PatchId patch) {
    auto& m = f.host;
    m.face_owner.push_back(owner);
    m.face_neigh.push_back(neigh);
    m.face_patch.push_back(patch);
    m.face_centroid_x.push_back(fx);
    m.face_centroid_y.push_back(fy);
    m.face_centroid_z.push_back(fz);
    m.face_normal_x.push_back(nx);
    m.face_normal_y.push_back(ny);
    m.face_normal_z.push_back(nz);
    m.face_area.push_back(area);

    const auto o = static_cast<std::size_t>(owner);
    const math::Vector3<GeometryReal> co{m.cell_centroid_x[o], m.cell_centroid_y[o], m.cell_centroid_z[o]};
    const math::Vector3<GeometryReal> cf{fx, fy, fz};
    const math::Vector3<GeometryReal> n{nx, ny, nz};
    math::Vector3<GeometryReal> d = cf - co;
    if (neigh >= 0) {
        const auto ng = static_cast<std::size_t>(neigh);
        const math::Vector3<GeometryReal> cn{m.cell_centroid_x[ng], m.cell_centroid_y[ng], m.cell_centroid_z[ng]};
        d = cn - co;
    }
    const GeometryReal h = d.dot(n);
    const GeometryReal w = neigh < 0 ? GeometryReal{0} : td::geometric_owner_weight(cf - co, n, h);
    const auto t = td::nonorthogonal_area(d, n, area, h);
    f.geometry.face_normal_dist.push_back(h);
    f.geometry.face_area_over_normal_dist.push_back(area / h);
    f.geometry.face_interp_weight.push_back(w);
    f.geometry.face_non_ortho_x.push_back(t.x);
    f.geometry.face_non_ortho_y.push_back(t.y);
    f.geometry.face_non_ortho_z.push_back(t.z);
}

/// @brief Builds a single cell with six labelled boundary faces (one optionally tilted by 45 degrees).
Fixture unit_cell(bool tilt_px = false) {
    Fixture f;
    auto& m = f.host;
    m.rank = 0;
    m.nprocs = 1;
    m.n_own = 1;
    m.n_cells = 1;
    m.n_cells_g = 1;
    m.faces_grouped = true;
    m.cell_centroid_x = {GeometryReal{0.5}};
    m.cell_centroid_y = {GeometryReal{0.5}};
    m.cell_centroid_z = {GeometryReal{0.5}};
    m.cell_volume = {GeometryReal{1}};
    m.patches.resize(6);
    const char* names[6]{"xm", "xp", "ym", "yp", "zm", "zp"};
    for (std::size_t p = 0; p < 6; ++p) m.patches[p].name = names[p];

    const GeometryReal s = static_cast<GeometryReal>(1.0 / std::sqrt(2.0));
    add_mesh_face(f, 0, -1, 0, GeometryReal{0.5}, GeometryReal{0.5}, -1, 0, 0, 1, 0);
    if (tilt_px)
        add_mesh_face(f, 0, -1, GeometryReal{1.0}, GeometryReal{0.7}, GeometryReal{0.5}, s, s, 0, GeometryReal{1.4}, 1);
    else
        add_mesh_face(f, 0, -1, GeometryReal{1.0}, GeometryReal{0.5}, GeometryReal{0.5}, 1, 0, 0, 1, 1);
    add_mesh_face(f, 0, -1, GeometryReal{0.5}, 0, GeometryReal{0.5}, 0, -1, 0, 1, 2);
    add_mesh_face(f, 0, -1, GeometryReal{0.5}, 1, GeometryReal{0.5}, 0, 1, 0, 1, 3);
    add_mesh_face(f, 0, -1, GeometryReal{0.5}, GeometryReal{0.5}, 0, 0, 0, -1, 1, 4);
    add_mesh_face(f, 0, -1, GeometryReal{0.5}, GeometryReal{0.5}, 1, 0, 0, 1, 1, 5);

    m.n_internal_faces = 0;
    m.n_inner_faces = 0;
    m.n_faces = static_cast<LocalIndex>(m.face_owner.size());
    m.n_bfaces_g = static_cast<std::uint64_t>(m.n_faces);
    m.n_labeled_bfaces_g = m.n_bfaces_g;
    f.geometry.n_faces = m.n_faces;
    f.geometry.n_cells = m.n_cells;
    f.geometry.active_mask = mesh::AuxGeomType::FaceNormalDistance | mesh::AuxGeomType::FaceAreaOverNormalDistance |
                             mesh::AuxGeomType::FaceInterpolationWeights | mesh::AuxGeomType::FaceNonOrthogonalityVector;
    build_cell_faces(f);
    return f;
}

/// @brief Assigns `AdiabaticWall` to every patch and finalizes `mgr`.
void set_all_walls(bp::Manager<Model, Exec, Real>& mgr, std::size_t patch_count) {
    for (std::size_t p = 0; p < patch_count; ++p)
        mgr.set(static_cast<mesh::PatchId>(p), bp::AdiabaticWall<Real>{});
    mgr.finalize();
}

/// @brief Builds a closed 2-cell unit-box pair `[0,1]x[0,1]x[0,1]` and `[1,2]x[0,1]x[0,1]`.
Fixture two_cell_box(bool non_unit_volumes = false) {
    Fixture f;
    auto& m = f.host;
    m.rank = 0;
    m.nprocs = 1;
    m.n_own = 2;
    m.n_cells = 2;
    m.n_cells_g = 2;
    m.faces_grouped = true;
    m.patches.resize(6);
    const char* names[6]{"xm", "xp", "ym", "yp", "zm", "zp"};
    for (std::size_t p = 0; p < 6; ++p) m.patches[p].name = names[p];

    m.cell_centroid_x = {GeometryReal{0.5}, GeometryReal{1.5}};
    m.cell_centroid_y = {GeometryReal{0.5}, GeometryReal{0.5}};
    m.cell_centroid_z = {GeometryReal{0.5}, GeometryReal{0.5}};
    if (non_unit_volumes)
        m.cell_volume = {GeometryReal{1.5}, GeometryReal{2.5}};
    else
        m.cell_volume = {GeometryReal{1.0}, GeometryReal{1.0}};

    // Inner face at x = 1.
    add_mesh_face(f, 0, 1, 1, GeometryReal{0.5}, GeometryReal{0.5}, 1, 0, 0, 1, -1);
    m.n_internal_faces = 1;
    m.n_inner_faces = 1;

    // Outer faces grouped by contiguous patch ID.
    add_mesh_face(f, 0, -1, 0, GeometryReal{0.5}, GeometryReal{0.5}, -1, 0, 0, 1, 0);
    add_mesh_face(f, 1, -1, 2, GeometryReal{0.5}, GeometryReal{0.5}, 1, 0, 0, 1, 1);
    add_mesh_face(f, 0, -1, GeometryReal{0.5}, 0, GeometryReal{0.5}, 0, -1, 0, 1, 2);
    add_mesh_face(f, 1, -1, GeometryReal{1.5}, 0, GeometryReal{0.5}, 0, -1, 0, 1, 2);
    add_mesh_face(f, 0, -1, GeometryReal{0.5}, 1, GeometryReal{0.5}, 0, 1, 0, 1, 3);
    add_mesh_face(f, 1, -1, GeometryReal{1.5}, 1, GeometryReal{0.5}, 0, 1, 0, 1, 3);
    add_mesh_face(f, 0, -1, GeometryReal{0.5}, GeometryReal{0.5}, 0, 0, 0, -1, 1, 4);
    add_mesh_face(f, 1, -1, GeometryReal{1.5}, GeometryReal{0.5}, 0, 0, 0, -1, 1, 4);
    add_mesh_face(f, 0, -1, GeometryReal{0.5}, GeometryReal{0.5}, 1, 0, 0, 1, 1, 5);
    add_mesh_face(f, 1, -1, GeometryReal{1.5}, GeometryReal{0.5}, 1, 0, 0, 1, 1, 5);

    m.n_faces = static_cast<LocalIndex>(m.face_owner.size());
    m.n_bfaces_g = static_cast<std::uint64_t>(m.n_faces - m.n_inner_faces);
    m.n_labeled_bfaces_g = m.n_bfaces_g;
    f.geometry.n_faces = m.n_faces;
    f.geometry.n_cells = m.n_cells;
    f.geometry.active_mask = mesh::AuxGeomType::FaceNormalDistance | mesh::AuxGeomType::FaceAreaOverNormalDistance |
                             mesh::AuxGeomType::FaceInterpolationWeights | mesh::AuxGeomType::FaceNonOrthogonalityVector;
    build_cell_faces(f);
    return f;
}

/// @brief Builds a nonorthogonal 3-cell mesh with skewed internal faces and five distinct boundary patches.
Fixture nonortho_three_cell() {
    Fixture f;
    auto& m = f.host;
    m.rank = 0;
    m.nprocs = 1;
    m.n_own = 3;
    m.n_cells = 3;
    m.n_cells_g = 3;
    m.faces_grouped = true;
    m.patches.resize(5);
    const char* names[5]{"inlet", "wall", "slip", "sym", "outlet"};
    for (std::size_t p = 0; p < 5; ++p) m.patches[p].name = names[p];

    // Shift cell 1 upward so both internal faces have non-zero nonorthogonal area vectors.
    m.cell_centroid_x = {GeometryReal{0.5}, GeometryReal{1.5}, GeometryReal{2.6}};
    m.cell_centroid_y = {GeometryReal{0.4}, GeometryReal{0.85}, GeometryReal{0.35}};
    m.cell_centroid_z = {GeometryReal{0.5}, GeometryReal{0.6}, GeometryReal{0.45}};
    m.cell_volume = {GeometryReal{1.2}, GeometryReal{1.7}, GeometryReal{0.9}};

    // Two skewed internal faces.
    add_mesh_face(f, 0, 1, GeometryReal{1.0}, GeometryReal{0.6}, GeometryReal{0.5}, 1, 0, 0, GeometryReal{1.1}, -1);
    add_mesh_face(f, 1, 2, GeometryReal{2.0}, GeometryReal{0.55}, GeometryReal{0.5}, 1, 0, 0, GeometryReal{1.05}, -1);
    m.n_internal_faces = 2;
    m.n_inner_faces = 2;

    // Boundary faces covering VelocityInlet, AdiabaticWall, SlipWall, Symmetry, and PressureOutlet.
    add_mesh_face(f, 0, -1, 0, GeometryReal{0.4}, GeometryReal{0.5}, -1, 0, 0, GeometryReal{1.0}, 0);
    add_mesh_face(f, 0, -1, GeometryReal{0.5}, 0, GeometryReal{0.5}, 0, -1, 0, GeometryReal{0.9}, 1);
    add_mesh_face(f, 1, -1, GeometryReal{1.5}, GeometryReal{1.35}, GeometryReal{0.6}, 0, 1, 0, GeometryReal{1.3}, 2);
    add_mesh_face(f, 1, -1, GeometryReal{1.5}, GeometryReal{0.85}, 0, 0, 0, -1, GeometryReal{0.8}, 3);
    add_mesh_face(f, 2, -1, GeometryReal{3.1}, GeometryReal{0.35}, GeometryReal{0.45}, 1, 0, 0, GeometryReal{1.2}, 4);

    m.n_faces = static_cast<LocalIndex>(m.face_owner.size());
    m.n_bfaces_g = static_cast<std::uint64_t>(m.n_faces - m.n_inner_faces);
    m.n_labeled_bfaces_g = m.n_bfaces_g;
    f.geometry.n_faces = m.n_faces;
    f.geometry.n_cells = m.n_cells;
    f.geometry.active_mask = mesh::AuxGeomType::FaceNormalDistance | mesh::AuxGeomType::FaceAreaOverNormalDistance |
                             mesh::AuxGeomType::FaceInterpolationWeights | mesh::AuxGeomType::FaceNonOrthogonalityVector;
    build_cell_faces(f);
    return f;
}

/// @brief Builds a distributed 1D line mesh with 3 cells per rank.
Fixture distributed_line(mpi::CommView comm) {
    Fixture f;
    auto& m = f.host;
    constexpr int local_count = 3;
    const int first = comm.rank() * local_count;
    const int total = comm.size() * local_count;
    m.rank = comm.rank();
    m.nprocs = comm.size();
    m.n_own = local_count;
    m.n_cells_g = static_cast<std::uint64_t>(total);
    m.faces_grouped = true;
    m.patches.resize(2);
    m.patches[0].name = "inlet";
    m.patches[1].name = "outlet";
    m.n_bfaces_g = 2;
    m.n_labeled_bfaces_g = 2;

    for (int i = 0; i < local_count; ++i)
        m.cell_centroid_x.push_back(static_cast<GeometryReal>(first + i) + GeometryReal{0.5});

    for (int peer : {comm.rank() - 1, comm.rank() + 1}) {
        if (peer < 0 || peer >= comm.size()) continue;
        m.nb_ranks.push_back(peer);
        m.send_owned_local.push_back(peer < comm.rank() ? 0 : local_count - 1);
        m.recv_ghost_local.push_back(static_cast<LocalIndex>(m.cell_centroid_x.size()));
        m.cell_centroid_x.push_back(
            static_cast<GeometryReal>(peer < comm.rank() ? first - 1 : first + local_count) + GeometryReal{0.5});
        m.send_offsets.push_back(m.send_owned_local.size());
        m.recv_offsets.push_back(m.recv_ghost_local.size());
    }
    m.n_cells = static_cast<LocalIndex>(m.cell_centroid_x.size());
    m.cell_centroid_y.assign(m.cell_centroid_x.size(), GeometryReal{0.5});
    m.cell_centroid_z.assign(m.cell_centroid_x.size(), GeometryReal{0.5});
    m.cell_volume.assign(m.cell_centroid_x.size(), GeometryReal{1});

    for (LocalIndex c = 0; c + 1 < local_count; ++c)
        add_mesh_face(f, c, c + 1, static_cast<GeometryReal>(first + c + 1),
                      GeometryReal{0.5}, GeometryReal{0.5}, 1, 0, 0, 1, -1);
    m.n_internal_faces = static_cast<LocalIndex>(m.face_owner.size());
    for (std::size_t p = 0; p < m.nb_ranks.size(); ++p) {
        const bool left = m.nb_ranks[p] < comm.rank();
        add_mesh_face(f, left ? 0 : local_count - 1, m.recv_ghost_local[p],
                      static_cast<GeometryReal>(left ? first : first + local_count),
                      GeometryReal{0.5}, GeometryReal{0.5}, left ? -1 : 1, 0, 0, 1, -1);
    }
    m.n_inner_faces = static_cast<LocalIndex>(m.face_owner.size());
    if (comm.rank() == 0)
        add_mesh_face(f, 0, -1, 0, GeometryReal{0.5}, GeometryReal{0.5}, -1, 0, 0, 1, 0);
    if (comm.rank() == comm.size() - 1)
        add_mesh_face(f, local_count - 1, -1, static_cast<GeometryReal>(total),
                      GeometryReal{0.5}, GeometryReal{0.5}, 1, 0, 0, 1, 1);

    m.n_faces = static_cast<LocalIndex>(m.face_owner.size());
    f.geometry.n_faces = m.n_faces;
    f.geometry.n_cells = m.n_cells;
    f.geometry.active_mask = mesh::AuxGeomType::FaceNormalDistance | mesh::AuxGeomType::FaceAreaOverNormalDistance |
                             mesh::AuxGeomType::FaceInterpolationWeights | mesh::AuxGeomType::FaceNonOrthogonalityVector;
    build_cell_faces(f);
    return f;
}

/// @brief Uploads a host array to a rank-1 Kokkos view.
template<class T = Real>
Kokkos::View<T*, Space> upload(const std::vector<T>& values, const Exec& exec, const char* label = "test/view") {
    Kokkos::View<T*, Space> view(label, values.size());
    auto host = Kokkos::create_mirror_view(view);
    for (std::size_t i = 0; i < values.size(); ++i) host(i) = values[i];
    Kokkos::deep_copy(exec, view, host);
    return view;
}

/// @brief Duck-typed dense entry map storing row-major `row * n_own + col` indices for small test systems.
struct DenseEntryMap {
    using memory_space = Space;
    Kokkos::View<std::size_t*, Space> owner_entries;
    Kokkos::View<std::size_t*, Space> neighbour_entries;
    Kokkos::View<std::size_t*, Space> diagonal;
};

DenseEntryMap make_dense_entry_map(const mesh::host::MeshPart& m, const Exec& exec) {
    const auto n = static_cast<std::size_t>(m.n_own);
    std::vector<std::size_t> diag(n), own(static_cast<std::size_t>(m.n_inner_faces)),
        neigh(static_cast<std::size_t>(m.n_internal_faces));
    for (std::size_t i = 0; i < n; ++i) diag[i] = i * n + i;
    for (std::size_t f = 0; f < own.size(); ++f)
        own[f] = static_cast<std::size_t>(m.face_owner[f]) * n + static_cast<std::size_t>(m.face_neigh[f]);
    for (std::size_t f = 0; f < neigh.size(); ++f)
        neigh[f] = static_cast<std::size_t>(m.face_neigh[f]) * n + static_cast<std::size_t>(m.face_owner[f]);
    return {upload(own, exec, "test/owner"), upload(neigh, exec, "test/neigh"), upload(diag, exec, "test/diag")};
}

/// @brief Minimal matrix wrapper exposing `values` and `entries.diagonal`.
template<class T>
struct SimpleMatrix {
    Kokkos::View<T*, Space> values;
    struct { Kokkos::View<std::size_t*, Space> diagonal; } entries;
};

/// @brief Solves a small dense linear system A * x = b via Gaussian elimination with partial pivoting.
std::vector<double> solve_dense(std::size_t n, std::vector<double> a, std::vector<double> b) {
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t pivot = k;
        double best = std::abs(a[k * n + k]);
        for (std::size_t r = k + 1; r < n; ++r) {
            if (std::abs(a[r * n + k]) > best) {
                best = std::abs(a[r * n + k]);
                pivot = r;
            }
        }
        check(best > 0.0, "singular test matrix");
        if (pivot != k) {
            for (std::size_t c = k; c < n; ++c) std::swap(a[k * n + c], a[pivot * n + c]);
            std::swap(b[k], b[pivot]);
        }
        const double diag = a[k * n + k];
        for (std::size_t r = k + 1; r < n; ++r) {
            const double factor = a[r * n + k] / diag;
            for (std::size_t c = k; c < n; ++c) a[r * n + c] -= factor * a[k * n + c];
            b[r] -= factor * b[k];
        }
    }
    std::vector<double> x(n, 0.0);
    for (std::size_t ii = n; ii-- > 0;) {
        double rhs = b[ii];
        for (std::size_t c = ii + 1; c < n; ++c) rhs -= a[ii * n + c] * x[c];
        x[ii] = rhs / a[ii * n + ii];
    }
    return x;
}

/// @brief Device provider returning a fixed linear increment for convection reconstruction tests.
template<class Scalar>
struct FixedReconstruction {
    Scalar owner_inc = 0;
    Scalar neigh_inc = 0;

    template<class Context>
    KOKKOS_INLINE_FUNCTION Scalar interior(const Context& c, bool from_owner) const {
        const Scalar sign = static_cast<Scalar>(c.face % 2 == 0 ? 1 : -1);
        return sign * (from_owner ? owner_inc : neigh_inc);
    }

    template<class Context>
    KOKKOS_INLINE_FUNCTION Scalar boundary(const Context& c) const {
        return static_cast<Scalar>(0.05) * static_cast<Scalar>(c.owner + 1) * owner_inc;
    }
};

/// @brief Device provider returning a Vector3 gradient for custom reader testing.
struct VectorGradProvider {
    Kokkos::View<Vec*, Space> values;

    KOKKOS_INLINE_FUNCTION Vec operator()(std::size_t cell) const { return values(cell); }
};

/// @brief Device provider returning the face mass flow rate stored at `c.face`.
struct FaceMassFlux {
    Kokkos::View<Real*, Space> mdot;

    template<class Context>
    KOKKOS_INLINE_FUNCTION Real operator()(const Context& c) const {
        return mdot(static_cast<std::size_t>(c.face));
    }
};

/// @brief Device provider returning the previous-iteration cell velocity vector.
struct PrevVelocityReader {
    Kokkos::View<Real*, Space> u_x, u_y, u_z;

    KOKKOS_INLINE_FUNCTION Vec operator()(std::size_t cell) const {
        return Vec{u_x(cell), u_y(cell), u_z(cell)};
    }
};

/// @brief Records the number of source evaluations and returns two coupled rates.
struct PairSource {
    Kokkos::View<LocalIndex*, Space> calls; ///< Per-cell counter written only by the owning thread.

    /// @brief Samples both equations from a single cell.
    /// @param i Owned cell index.
    /// @return Two source densities in the order of the destination pack.
    KOKKOS_INLINE_FUNCTION Kokkos::Array<Real, 2> operator()(std::size_t i) const {
        ++calls(i);
        return {Real{2}, Real{-4}};
    }
};

/// @brief Checks independent output strides, storage precision, sample counts and untouched tails.
/// @param exec Execution instance shared by both batches.
void test_component_sources(const Exec& exec) {
    const auto fix = two_cell_box(true);
    Attached a(fix, exec);
    transport::balance::SourceOperator<Exec, Real> sources(a.mesh.view(), exec);
    Kokkos::View<float**, Kokkos::LayoutRight, Space> rows("test/source_rows", 3, 3);
    Kokkos::deep_copy(exec, rows, 5.0f);
    auto x = Kokkos::subview(rows, Kokkos::ALL(), 1);
    auto y = upload<double>({7, 7, 7}, exec, "test/y");
    auto z = upload<double>({8, 8, 8}, exec, "test/z");
    auto calls = upload<LocalIndex>({0, 0, 0}, exec, "test/calls");

    ts::AssemblyStatus<Exec> scalar_status(exec);
    scalar_status.begin_async();
    sources.add_components_async(fields::pack(x, y), scalar_status, PairSource{calls});
    (void)scalar_status.check();

    // The momentum adapter must also work with only the incompressible diagnostic group.
    inc::AssemblyStatus<Exec> momentum_status(exec);
    const auto forces = upload<Vec>({Vec{1, 2, 3}, Vec{1, 2, 3}}, exec, "test/forces");
    momentum_status.begin_async();
    inc::add_momentum_body_force_async<Real>(a.mesh.view(), x, y, z, VectorGradProvider{forces}, momentum_status);
    (void)momentum_status.check();

    const auto count = host_snapshot(exec, calls);
    const auto h = host_snapshot(exec, rows);
    const auto hy = host_snapshot(exec, y);
    const auto hz = host_snapshot(exec, z);
    for (std::size_t i = 0; i < 3; ++i) {
        const double volume = i == 2 ? 0.0 : static_cast<double>(fix.host.cell_volume[i]);
        check(count(i) == (i == 2 ? 0 : 1), "source must be evaluated once per owned cell");
        check(h(i, 0) == 5.0f && h(i, 2) == 5.0f, "unselected component changed");
        test::near(static_cast<double>(h(i, 1)), 5.0 + 3.0 * volume, 0.0, "wrong strided source");
        test::near(hy(i), 7.0 - 2.0 * volume, 0.0, "wrong second source");
        test::near(hz(i), 8.0 + 3.0 * volume, 0.0, "wrong body force");
    }
}

/// @brief Verifies `PressureGradientSource` and `add_pressure_source_async` against `-V_P * grad(p)_P`.
void test_pressure_source(const Exec& exec) {
    auto fix = two_cell_box(true);
    Attached a(fix, exec);
    transport::balance::SourceOperator<Exec, Real> source_op(a.mesh.view(), exec);

    auto gx = upload<Real>({Real{2.5}, Real{-1.25}}, exec, "test/gpx");
    auto gy = upload<Real>({Real{-0.5}, Real{3.0}}, exec, "test/gpy");
    auto gz = upload<Real>({Real{1.2}, Real{0.8}}, exec, "test/gpz");
    auto grad_p = gr::cell_gradients(gx, gy, gz);

    auto rx = upload<Real>({Real{10.0}, Real{-4.0}}, exec, "test/rx");
    auto ry = upload<Real>({Real{2.0}, Real{5.0}}, exec, "test/ry");
    auto rz = upload<Real>({Real{-1.0}, Real{3.0}}, exec, "test/rz");

    ts::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    inc::add_pressure_source_async(source_op, rx, ry, rz, grad_p, status);
    status.check();

    const auto hx = host_snapshot(exec, rx);
    const auto hy = host_snapshot(exec, ry);
    const auto hz = host_snapshot(exec, rz);
    const std::array<double, 2> vols{1.5, 2.5};
    const std::array<double, 2> x0{10.0, -4.0}, y0{2.0, 5.0}, z0{-1.0, 3.0};
    const std::array<double, 2> dpx{2.5, -1.25}, dpy{-0.5, 3.0}, dpz{1.2, 0.8};
    for (std::size_t i = 0; i < 2; ++i) {
        check(std::abs(hx(i) - (x0[i] - vols[i] * dpx[i])) <= scaled_tol(1e-13, x0[i] - vols[i] * dpx[i]), "pressure source x");
        check(std::abs(hy(i) - (y0[i] - vols[i] * dpy[i])) <= scaled_tol(1e-13, y0[i] - vols[i] * dpy[i]), "pressure source y");
        check(std::abs(hz(i) - (z0[i] - vols[i] * dpz[i])) <= scaled_tol(1e-13, z0[i] - vols[i] * dpz[i]), "pressure source z");
    }

    // Also test direct use of pressure_gradient_source() with SourceOperator and a Vector3 provider.
    auto gv = upload<Vec>({Vec{Real{0.3}, Real{-0.4}, Real{0.7}}, Vec{Real{-1.1}, Real{0.2}, Real{0.5}}}, exec, "test/gpv");
    auto direct = upload<Real>({Real{0}, Real{0}}, exec, "test/direct");
    status.begin_async();
    source_op.add_async(direct, status, inc::pressure_gradient_source<Real>(1, VectorGradProvider{gv}));
    status.check();
    const auto hd = host_snapshot(exec, direct);
    check(std::abs(hd(0) - (-1.5 * (-0.4))) <= scaled_tol(1e-13, 1.0), "direct source cell 0");
    check(std::abs(hd(1) - (-2.5 * 0.2)) <= scaled_tol(1e-13, 1.0), "direct source cell 1");
}

/// @brief Verifies uniform-mu cancellation, variable-mu shear, dilatation + bulk viscosity, and policy skip.
void test_transpose_viscous(const Exec& exec) {
    auto fix = two_cell_box(false);
    Attached a(fix, exec);
    bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{Real{1}}});
    set_all_walls(mgr, fix.host.patches.size());
    const auto mesh = a.mesh.view();
    const auto aux_geom = a.geometry.view();

    // 1. Uniform mu and constant solenoidal gradient: u = (y, x, 0) => div(tau_rem) = 0 on every cell.
    auto gu_x = upload<Real>({Real{0}, Real{0}}, exec), gu_y = upload<Real>({Real{1}, Real{1}}, exec),
         gu_z = upload<Real>({Real{0}, Real{0}}, exec);
    auto gv_x = upload<Real>({Real{1}, Real{1}}, exec), gv_y = upload<Real>({Real{0}, Real{0}}, exec),
         gv_z = upload<Real>({Real{0}, Real{0}}, exec);
    auto gw_x = upload<Real>({Real{0}, Real{0}}, exec), gw_y = upload<Real>({Real{0}, Real{0}}, exec),
         gw_z = upload<Real>({Real{0}, Real{0}}, exec);
    auto gu = gr::cell_gradients(gu_x, gu_y, gu_z);
    auto gv = gr::cell_gradients(gv_x, gv_y, gv_z);
    auto gw = gr::cell_gradients(gw_x, gw_y, gw_z);

    auto rx = upload<Real>({Real{0}, Real{0}}, exec), ry = upload<Real>({Real{0}, Real{0}}, exec),
         rz = upload<Real>({Real{0}, Real{0}}, exec);
    inc::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    inc::add_transpose_viscous_async(mesh, a.connectivity.view(), aux_geom, mgr, rx, ry, rz, gu, gv, gw,
                                     transport::UniformCoefficient<Real>{Real{2.5}}, status);
    status.check();
    {
        const auto hx = host_snapshot(exec, rx);
        const auto hy = host_snapshot(exec, ry);
        const auto hz = host_snapshot(exec, rz);
        for (std::size_t i = 0; i < 2; ++i) {
            check(std::abs(hx(i)) <= scaled_tol(1e-13, 2.5), "uniform mu x cancels");
            check(std::abs(hy(i)) <= scaled_tol(1e-13, 2.5), "uniform mu y cancels");
            check(std::abs(hz(i)) <= scaled_tol(1e-13, 2.5), "uniform mu z cancels");
        }
    }

    // 2. Variable mu(x) = {1, 3} with u = (y, x, 0) => net force = (0, +1, 0) on both cells.
    auto mu_cells = upload<Real>({Real{1}, Real{3}}, exec, "test/mu_cells");
    transport::InterpolatedCellCoefficient<decltype(mu_cells), transport::ArithmeticCoefficient> mu_var{mu_cells, {}};
    rx = upload<Real>({Real{0}, Real{0}}, exec);
    ry = upload<Real>({Real{0}, Real{0}}, exec);
    rz = upload<Real>({Real{0}, Real{0}}, exec);
    status.begin_async();
    inc::add_transpose_viscous_async(mesh, a.connectivity.view(), {}, mgr, rx, ry, rz, gu, gv, gw, mu_var, status);
    status.check();
    {
        const auto hx = host_snapshot(exec, rx);
        const auto hy = host_snapshot(exec, ry);
        const auto hz = host_snapshot(exec, rz);
        for (std::size_t i = 0; i < 2; ++i) {
            check(std::abs(hx(i)) <= scaled_tol(1e-13, 3.0), "variable mu x zero");
            check(std::abs(hy(i) - 1.0) <= scaled_tol(1e-13, 3.0), "variable mu y exact");
            check(std::abs(hz(i)) <= scaled_tol(1e-13, 3.0), "variable mu z zero");
        }
    }

    // 3. Nonzero dilatation + variable bulk viscosity zeta = {0.5, 2.5}, mu = {1.5, 1.5}.
    gu_x = upload<Real>({Real{2}, Real{2}}, exec); gu_y = upload<Real>({Real{0}, Real{0}}, exec); gu_z = upload<Real>({Real{0}, Real{0}}, exec);
    gv_x = upload<Real>({Real{0}, Real{0}}, exec); gv_y = upload<Real>({Real{-1}, Real{-1}}, exec); gv_z = upload<Real>({Real{0}, Real{0}}, exec);
    gw_x = upload<Real>({Real{0}, Real{0}}, exec); gw_y = upload<Real>({Real{0}, Real{0}}, exec); gw_z = upload<Real>({Real{0.5}, Real{0.5}}, exec);
    gu = gr::cell_gradients(gu_x, gu_y, gu_z);
    gv = gr::cell_gradients(gv_x, gv_y, gv_z);
    gw = gr::cell_gradients(gw_x, gw_y, gw_z);
    auto zeta_cells = upload<Real>({Real{0.5}, Real{2.5}}, exec, "test/zeta_cells");
    transport::InterpolatedCellCoefficient<decltype(zeta_cells), transport::ArithmeticCoefficient> zeta_var{zeta_cells, {}};
    rx = upload<Real>({Real{0}, Real{0}}, exec);
    ry = upload<Real>({Real{0}, Real{0}}, exec);
    rz = upload<Real>({Real{0}, Real{0}}, exec);
    status.begin_async();
    inc::add_transpose_viscous_async(mesh, a.connectivity.view(), aux_geom, mgr, rx, ry, rz, gu, gv, gw,
                                     transport::UniformCoefficient<Real>{Real{1.5}}, status, zeta_var);
    status.check();
    {
        const auto hx = host_snapshot(exec, rx);
        const auto hy = host_snapshot(exec, ry);
        const auto hz = host_snapshot(exec, rz);
        check(std::abs(hx(0) - 1.5) <= scaled_tol(1e-13, 5.25), "dilatation x cell 0");
        check(std::abs(hx(1) - 1.5) <= scaled_tol(1e-13, 5.25), "dilatation x cell 1");
        check(std::abs(hy(0)) <= scaled_tol(1e-13, 5.25), "dilatation y cell 0");
        check(std::abs(hy(1)) <= scaled_tol(1e-13, 5.25), "dilatation y cell 1");
        check(std::abs(hz(0)) <= scaled_tol(1e-13, 5.25), "dilatation z cell 0");
        check(std::abs(hz(1)) <= scaled_tol(1e-13, 5.25), "dilatation z cell 1");
    }

    // 4. Zero-overhead policy skip: NaN gradients and negative mu are never touched under NoTransposeViscous.
    auto bad_grad = upload<Real>({Kokkos::quiet_NaN_v<Real>, Kokkos::quiet_NaN_v<Real>}, exec);
    auto gu_bad = gr::cell_gradients(bad_grad, bad_grad, bad_grad);
    rx = upload<Real>({Real{7}, Real{8}}, exec);
    ry = upload<Real>({Real{9}, Real{10}}, exec);
    rz = upload<Real>({Real{11}, Real{12}}, exec);
    status.begin_async();
    inc::add_transpose_viscous_async(mesh, a.connectivity.view(), aux_geom, mgr, rx, ry, rz, gu_bad, gu_bad, gu_bad,
                                     transport::UniformCoefficient<Real>{Real{-1}}, status,
                                     transport::UniformCoefficient<Real>{Real{-2}}, Real{0},
                                     inc::NoTransposeViscous{});
    inc::add_transpose_viscous_async<Real, inc::NoTransposeViscous>(
        mesh, {}, aux_geom, mgr, rx, ry, rz, gu_bad, gu_bad, gu_bad,
        transport::UniformCoefficient<Real>{Real{-1}}, status);
    status.check();
    check(host_snapshot(exec, rx)(0) == Real{7} &&
              host_snapshot(exec, ry)(1) == Real{10} &&
              host_snapshot(exec, rz)(1) == Real{12},
          "NoTransposeViscous skips completely");
}

struct ScratchEntries { inc::IdentityDiagonal<Space> diagonal; };

/// @brief Verifies zero tangential viscous force on axis-aligned and tilted slip/symmetry walls.
void test_transpose_viscous_slip_symmetry(const Exec& exec) {
    inc::AssemblyStatus<Exec> status(exec);

    // 1. Axis-aligned SlipWall at yp (face 3, n=(0,1,0), area=1, mu=1) with dv/dx = -0.5.
    //    Unprojected tau_rem * n would add (-0.5, 0, 0) to the tangential x-momentum RHS.
    {
        auto fix = unit_cell(false);
        Attached a(fix, exec);
        bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{Real{1}}});
        for (mesh::PatchId p = 0; p < 6; ++p) mgr.set(p, bp::AdiabaticWall<Real>{});
        mgr.set(3, bp::SlipWall<Real>{});
        mgr.finalize();

        auto mu_vals = upload<Real>({Real{0}, Real{0}, Real{0}, Real{1}, Real{0}, Real{0}}, exec);
        transport::FaceCoefficient<decltype(mu_vals)> mu_face{mu_vals};
        auto z = upload<Real>({Real{0}}, exec);
        auto dvdx = upload<Real>({Real{-0.5}}, exec);
        auto gu = gr::cell_gradients(z, z, z);
        auto gv = gr::cell_gradients(dvdx, z, z);
        auto gw = gr::cell_gradients(z, z, z);

        auto ux = upload<Real>({Real{1.2}}, exec), uy = upload<Real>({Real{0.3}}, exec), uz = upload<Real>({Real{-0.4}}, exec);
        auto rx = upload<Real>({Real{0}}, exec), ry = upload<Real>({Real{0}}, exec), rz = upload<Real>({Real{0}}, exec);
        auto bc_diag = upload<Real>({Real{0}}, exec);
        const inc::MomentumSystemView<decltype(bc_diag), decltype(rx), decltype(ry), decltype(rz), ScratchEntries>
            bc_scratch{bc_diag, rx, ry, rz, {inc::IdentityDiagonal<Space>{1}}};
        const PrevVelocityReader prev_u{ux, uy, uz};
        const FaceMassFlux zero_flux{upload<Real>(std::vector<Real>(6, Real{0}), exec)};
        const transport::UniformCoefficient<Real> one_rho{Real{1}};

        status.begin_async();
        inc::add_transpose_viscous_async(a.mesh.view(), {}, a.geometry.view(), mgr, rx, ry, rz, gu, gv, gw, mu_face, status);
        status.check();
        check(std::abs(host_snapshot(exec, rx)(0)) <= scaled_tol(1e-13, 1.0), "axis-aligned slip explicit fx == 0");
        check(std::abs(host_snapshot(exec, ry)(0)) <= scaled_tol(1e-13, 1.0), "axis-aligned slip explicit fy == 0");
        check(std::abs(host_snapshot(exec, rz)(0)) <= scaled_tol(1e-13, 1.0), "axis-aligned slip explicit fz == 0");

        // Add implicit slip boundary contribution: total tangential x/z force must remain zero.
        status.begin_async();
        inc::add_momentum_boundary_async(bc_scratch, mgr, status, mu_face, prev_u,
                                         inc::flux_normal_speed(zero_flux, one_rho), bp::ZeroVelocityIncrement{}, Real{0});
        status.check();
        const double total_fx = static_cast<double>(host_snapshot(exec, rx)(0)) -
                                static_cast<double>(host_snapshot(exec, bc_diag)(0)) * static_cast<double>(host_snapshot(exec, ux)(0));
        const double total_fz = static_cast<double>(host_snapshot(exec, rz)(0)) -
                                static_cast<double>(host_snapshot(exec, bc_diag)(0)) * static_cast<double>(host_snapshot(exec, uz)(0));
        check(std::abs(total_fx) <= scaled_tol(1e-13, 2.0), "axis-aligned slip total tangential fx == 0");
        check(std::abs(total_fz) <= scaled_tol(1e-13, 2.0), "axis-aligned slip total tangential fz == 0");
    }

    // 2. Symmetry plane at yp (face 3, n=(0,1,0)): tangential components zeroed while normal remainder preserved.
    {
        auto fix = unit_cell(false);
        Attached a(fix, exec);
        bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{Real{1}}});
        for (mesh::PatchId p = 0; p < 6; ++p) mgr.set(p, bp::AdiabaticWall<Real>{});
        mgr.set(3, bp::Symmetry{});
        mgr.finalize();

        auto mu_vals = upload<Real>({Real{0}, Real{0}, Real{0}, Real{1}, Real{0}, Real{0}}, exec);
        transport::FaceCoefficient<decltype(mu_vals)> mu_face{mu_vals};
        auto z = upload<Real>({Real{0}}, exec);
        auto gux = upload<Real>({Real{-0.2}}, exec), guy = upload<Real>({Real{0.4}}, exec);
        auto gvx = upload<Real>({Real{-0.5}}, exec), gvy = upload<Real>({Real{0.8}}, exec);
        auto gwz = upload<Real>({Real{-0.6}}, exec);
        auto gu = gr::cell_gradients(gux, guy, z);
        auto gv = gr::cell_gradients(gvx, gvy, z);
        auto gw = gr::cell_gradients(z, z, gwz);
        auto rx = upload<Real>({Real{0}}, exec), ry = upload<Real>({Real{0}}, exec), rz = upload<Real>({Real{0}}, exec);

        status.begin_async();
        inc::add_transpose_viscous_async(a.mesh.view(), {}, a.geometry.view(), mgr, rx, ry, rz, gu, gv, gw, mu_face, status);
        status.check();
        check(std::abs(host_snapshot(exec, rx)(0)) <= scaled_tol(1e-13, 2.0), "symmetry explicit fx == 0");
        check(std::abs(host_snapshot(exec, ry)(0) - 0.8) <= scaled_tol(1e-13, 2.0), "symmetry normal remainder preserved");
        check(std::abs(host_snapshot(exec, rz)(0)) <= scaled_tol(1e-13, 2.0), "symmetry explicit fz == 0");
    }

    // 3. 45-degree tilted SlipWall at xp (face 1, n=(s,s,0), area=1.4, mu=1.3): total tangential force == 0.
    {
        auto fix = unit_cell(true);
        Attached a(fix, exec);
        bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{Real{1}}});
        for (mesh::PatchId p = 0; p < 6; ++p) mgr.set(p, bp::AdiabaticWall<Real>{});
        mgr.set(1, bp::SlipWall<Real>{});
        mgr.finalize();

        auto mu_vals = upload<Real>({Real{0}, Real{1.3}, Real{0}, Real{0}, Real{0}, Real{0}}, exec);
        transport::FaceCoefficient<decltype(mu_vals)> mu_face{mu_vals};
        auto gux = upload<Real>({Real{0.5}}, exec), guy = upload<Real>({Real{-0.3}}, exec), guz = upload<Real>({Real{0.2}}, exec);
        auto gvx = upload<Real>({Real{-0.5}}, exec), gvy = upload<Real>({Real{0.2}}, exec), gvz = upload<Real>({Real{-0.4}}, exec);
        auto gwx = upload<Real>({Real{0.1}}, exec), gwy = upload<Real>({Real{-0.25}}, exec), gwz = upload<Real>({Real{-0.7}}, exec);
        auto gu = gr::cell_gradients(gux, guy, guz);
        auto gv = gr::cell_gradients(gvx, gvy, gvz);
        auto gw = gr::cell_gradients(gwx, gwy, gwz);

        auto ux = upload<Real>({Real{0.7}}, exec), uy = upload<Real>({Real{-0.4}}, exec), uz = upload<Real>({Real{0.3}}, exec);
        auto rx_e = upload<Real>({Real{0}}, exec), ry_e = upload<Real>({Real{0}}, exec), rz_e = upload<Real>({Real{0}}, exec);
        auto rx_i = upload<Real>({Real{0}}, exec), ry_i = upload<Real>({Real{0}}, exec), rz_i = upload<Real>({Real{0}}, exec);
        auto bc_diag = upload<Real>({Real{0}}, exec);
        const inc::MomentumSystemView<decltype(bc_diag), decltype(rx_i), decltype(ry_i), decltype(rz_i), ScratchEntries>
            bc_scratch{bc_diag, rx_i, ry_i, rz_i, {inc::IdentityDiagonal<Space>{1}}};
        const PrevVelocityReader prev_u{ux, uy, uz};
        const FaceMassFlux zero_flux{upload<Real>(std::vector<Real>(6, Real{0}), exec)};
        const transport::UniformCoefficient<Real> one_rho{Real{1}};

        status.begin_async();
        inc::add_transpose_viscous_async(a.mesh.view(), {}, a.geometry.view(), mgr, rx_e, ry_e, rz_e, gu, gv, gw, mu_face, status);
        inc::add_momentum_boundary_async(bc_scratch, mgr, status, mu_face, prev_u,
                                         inc::flux_normal_speed(zero_flux, one_rho), bp::ZeroVelocityIncrement{}, Real{0});
        status.check();

        const double s = 1.0 / std::sqrt(2.0);
        const math::Vector3<double> n{s, s, 0.0};
        const math::Vector3<double> t{-s, s, 0.0};
        const math::Vector3<double> f_exp{
            static_cast<double>(host_snapshot(exec, rx_e)(0)),
            static_cast<double>(host_snapshot(exec, ry_e)(0)),
            static_cast<double>(host_snapshot(exec, rz_e)(0))};
        const double d_bc = static_cast<double>(host_snapshot(exec, bc_diag)(0));
        const math::Vector3<double> f_imp{
            static_cast<double>(host_snapshot(exec, rx_i)(0)) - d_bc * 0.7,
            static_cast<double>(host_snapshot(exec, ry_i)(0)) - d_bc * (-0.4),
            static_cast<double>(host_snapshot(exec, rz_i)(0)) - d_bc * 0.3};
        const auto f_tot = f_exp + f_imp;

        // Expected normal remainder: area * n . (mu * grad(u)^T - 2/3 * mu * div(u) * I) * n.
        const double div_u = 0.5 + 0.2 - 0.7;
        const double expected_n = 1.4 * 1.3 * (0.5 * s * s + (-0.3 - 0.5) * s * s + 0.2 * s * s - (2.0 / 3.0) * div_u);
        check(std::abs(f_exp.dot(t)) <= scaled_tol(1e-13, 3.0), "tilted slip explicit tangential xy == 0");
        check(std::abs(f_exp.z) <= scaled_tol(1e-13, 3.0), "tilted slip explicit tangential z == 0");
        check(std::abs(f_exp.dot(n) - expected_n) <= scaled_tol(1e-13, 3.0), "tilted slip normal remainder matches");
        check(std::abs(f_tot.dot(t)) <= scaled_tol(1e-13, 5.0), "tilted slip total tangential xy == 0");
        check(std::abs(f_tot.z) <= scaled_tol(1e-13, 5.0), "tilted slip total tangential z == 0");
    }
}

/// @brief Verifies `IdentityDiagonal`, `merge_momentum_boundary_diagonal_async`, and `apply_momentum_relaxation_async`.
void test_relaxation(const Exec& exec) {
    auto values = upload<Real>({Real{4.0}, Real{-1.0}, Real{-0.5}, Real{5.0}}, exec, "test/mat");
    auto diag = upload<std::size_t>({std::size_t{0}, std::size_t{3}}, exec, "test/diag");
    SimpleMatrix<Real> mat{values, {diag}};

    auto bc_diag = upload<Real>({Real{2.0}, Real{0.0}}, exec, "test/bc_diag");
    // Extended u_k with poison ghost slot at index 2 (must not be read).
    auto ux = upload<Real>({Real{3.0}, Real{-2.0}, Kokkos::quiet_NaN_v<Real>}, exec);
    auto uy = upload<Real>({Real{-1.0}, Real{4.0}, Kokkos::quiet_NaN_v<Real>}, exec);
    auto uz = upload<Real>({Real{0.5}, Real{1.5}, Kokkos::quiet_NaN_v<Real>}, exec);
    auto rx = upload<Real>({Real{10.0}, Real{2.0}}, exec);
    auto ry = upload<Real>({Real{3.0}, Real{-4.0}}, exec);
    auto rz = upload<Real>({Real{-2.0}, Real{1.0}}, exec);

    inc::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    inc::merge_momentum_boundary_diagonal_async(mat, bc_diag, ux, uy, uz, rx, ry, rz, status);
    status.check();

    auto hv = host_snapshot(exec, values);
    check(std::abs(hv(0) - 6.0) <= scaled_tol(1e-13, 6.0), "merged diag 0");
    check(std::abs(hv(3) - 5.0) <= scaled_tol(1e-13, 5.0), "merged diag 1 unchanged");
    check(std::abs(host_snapshot(exec, rx)(0) - 4.0) <= scaled_tol(1e-13, 10.0), "merged rx 0");
    check(std::abs(host_snapshot(exec, ry)(0) - 5.0) <= scaled_tol(1e-13, 5.0), "merged ry 0");
    check(std::abs(host_snapshot(exec, rz)(0) - (-3.0)) <= scaled_tol(1e-13, 3.0), "merged rz 0");
    check(std::abs(host_snapshot(exec, rx)(1) - 2.0) <= scaled_tol(1e-13, 2.0), "merged rx 1 unchanged");

    // Extended volumes and d_out with sentinel ghost slot.
    auto volumes = upload<Real>({Real{1.2}, Real{2.5}, Real{99.0}}, exec);
    auto d_out = upload<Real>({Real{0}, Real{0}, Real{-77.0}}, exec);
    status.begin_async();
    inc::apply_momentum_relaxation_async(mat, volumes, d_out, Real{1.0}, status);
    status.check();
    check(std::abs(host_snapshot(exec, values)(0) - 6.0) <= scaled_tol(1e-13, 6.0), "alpha=1 leaves diag 0");
    check(std::abs(host_snapshot(exec, d_out)(0) - 1.2 / 6.0) <= scaled_tol(1e-13, 1.0), "alpha=1 d_0");
    check(std::abs(host_snapshot(exec, d_out)(1) - 2.5 / 5.0) <= scaled_tol(1e-13, 1.0), "alpha=1 d_1");
    check(host_snapshot(exec, d_out)(2) == Real{-77.0}, "alpha=1 preserves ghost sentinel");

    const Real alpha = Real{0.65};
    status.begin_async();
    inc::apply_momentum_relaxation_async(mat, volumes, d_out, alpha, status);
    status.check();
    const double eff0 = 6.0 / static_cast<double>(alpha);
    const double eff1 = 5.0 / static_cast<double>(alpha);
    check(std::abs(host_snapshot(exec, values)(0) - eff0) <= scaled_tol(1e-13, eff0), "alpha=0.65 eff diag 0");
    check(std::abs(host_snapshot(exec, values)(3) - eff1) <= scaled_tol(1e-13, eff1), "alpha=0.65 eff diag 1");
    check(std::abs(host_snapshot(exec, d_out)(0) - 1.2 / eff0) <= scaled_tol(1e-13, 1.0), "alpha=0.65 d_0");
    check(std::abs(host_snapshot(exec, d_out)(1) - 2.5 / eff1) <= scaled_tol(1e-13, 1.0), "alpha=0.65 d_1");
    check(host_snapshot(exec, d_out)(2) == Real{-77.0}, "alpha=0.65 preserves ghost sentinel");
}

/// @brief Shared-matrix delta-form equivalence test against three independent absolute-form solves.
void test_shared_matrix_equivalence(const Exec& exec) {
    const auto comm = mpi::CommView::world();
    auto fix = nonortho_three_cell();
    Attached a(fix, exec);
    const auto mesh = a.mesh.view();
    const auto aux_geom = a.geometry.view();
    const auto n = static_cast<std::size_t>(fix.host.n_own);

    bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{Real{1.2}}});
    mgr.set(0, bp::VelocityInlet<Real>{Vec{Real{1.4}, Real{-0.3}, Real{0.2}}, Real{300}});
    mgr.set(1, bp::AdiabaticWall<Real>{Vec{Real{0.1}, Real{0.2}, Real{-0.1}}});
    mgr.set(2, bp::SlipWall<Real>{Vec{Real{0.0}, Real{-0.5}, Real{0.3}}});
    mgr.set(3, bp::Symmetry{});
    mgr.set(4, bp::PressureOutlet<Real>{Real{100}, bp::Backflow<Real>{bp::BackflowMode::Reject, {}, {}, {}}});
    mgr.finalize();

    // Shared frozen state and coefficients.
    auto u_kx = upload<Real>({Real{0.8}, Real{1.1}, Real{0.6}}, exec);
    auto u_ky = upload<Real>({Real{-0.4}, Real{0.3}, Real{-0.2}}, exec);
    auto u_kz = upload<Real>({Real{0.25}, Real{-0.15}, Real{0.4}}, exec);
    auto u_nx = upload<Real>({Real{0.5}, Real{0.7}, Real{0.9}}, exec);
    auto u_ny = upload<Real>({Real{-0.1}, Real{0.2}, Real{-0.3}}, exec);
    auto u_nz = upload<Real>({Real{0.1}, Real{-0.2}, Real{0.05}}, exec);
    auto rho_cells = upload<Real>({Real{1.1}, Real{1.25}, Real{1.15}}, exec);
    auto mu_cells = upload<Real>({Real{0.3}, Real{0.55}, Real{0.4}}, exec);
    auto mdot = upload<Real>({
        Real{0.9}, Real{0.7},
        Real{-0.8}, Real{0.0}, Real{0.0}, Real{0.0}, Real{0.75}
    }, exec);
    auto gp_x = upload<Real>({Real{1.2}, Real{-0.7}, Real{0.4}}, exec);
    auto gp_y = upload<Real>({Real{-0.5}, Real{0.9}, Real{-0.3}}, exec);
    auto gp_z = upload<Real>({Real{0.2}, Real{0.1}, Real{-0.6}}, exec);
    auto grad_p = gr::cell_gradients(gp_x, gp_y, gp_z);

    auto gux = upload<Real>({Real{0.2}, Real{-0.1}, Real{0.3}}, exec);
    auto guy = upload<Real>({Real{0.4}, Real{0.25}, Real{-0.2}}, exec);
    auto guz = upload<Real>({Real{-0.1}, Real{0.3}, Real{0.15}}, exec);
    auto gvx = upload<Real>({Real{-0.3}, Real{0.2}, Real{0.1}}, exec);
    auto gvy = upload<Real>({Real{0.15}, Real{-0.25}, Real{0.35}}, exec);
    auto gvz = upload<Real>({Real{0.2}, Real{-0.1}, Real{0.05}}, exec);
    auto gwx = upload<Real>({Real{0.1}, Real{0.05}, Real{-0.2}}, exec);
    auto gwy = upload<Real>({Real{-0.15}, Real{0.3}, Real{0.2}}, exec);
    auto gwz = upload<Real>({Real{-0.35}, Real{0.1}, Real{-0.15}}, exec);
    auto gu = gr::cell_gradients(gux, guy, guz);
    auto gv = gr::cell_gradients(gvx, gvy, gvz);
    auto gw = gr::cell_gradients(gwx, gwy, gwz);

    const auto derivative = numerics::time::BackwardEuler{}.coefficients(Real{0.25});
    const tt::DensityVolumeMass<decltype(mesh.geometry.cell_volume), decltype(rho_cells)> mass_new{
        mesh.geometry.cell_volume, rho_cells};
    const auto hist_comp = std::array{
        tt::time_history(tt::TimeLevel{mass_new, u_nx}),
        tt::time_history(tt::TimeLevel{mass_new, u_ny}),
        tt::time_history(tt::TimeLevel{mass_new, u_nz})};
    const auto hist3 = tt::time_history(tt::TimeLevel{mass_new, fields::pack(u_nx, u_ny, u_nz)});

    const FaceMassFlux flux{mdot};
    const transport::InterpolatedCellCoefficient<decltype(rho_cells), transport::ArithmeticCoefficient> rho_face{
        rho_cells, {}};
    const transport::InterpolatedCellCoefficient<decltype(mu_cells), transport::ArithmeticCoefficient> mu_cell{
        mu_cells, {}};
    const auto mu_face = mu_cell;
    const auto diff_law = transport::IsotropicDiffusion{mu_cell};
    const PrevVelocityReader prev_u{u_kx, u_ky, u_kz};
    const auto zero_corr = bp::ZeroVelocityIncrement{};
    const FixedReconstruction<Real> recon{Real{0.12}, Real{-0.08}};
    const auto entries = make_dense_entry_map(fix.host, exec);

    const tt::TransientOperator<Exec, Real, 1> trans1(n, exec);
    const tt::TransientOperator<Exec, Real, 3> trans3(n, exec);
    const td::DiffusionOperator<Exec, Real> diff_op(
        td::DiffusionPlan<Exec, Real>(mesh, a.connectivity.view(), aux_geom, comm, exec, td::DiffusionOptions{false}));
    const tc::ConvectionOperator<Exec, Real> conv_op(
        tc::ConvectionPlan<Exec, Real>(mesh, a.connectivity.view(), comm, exec));
    const transport::balance::SourceOperator<Exec, Real> src_op(mesh, exec);
    const Real alpha_u = Real{0.7};

    // ---- Path A: single shared momentum matrix + 3 residuals in delta form ----
    auto A_shared = upload<Real>(std::vector<Real>(n * n, 0), exec, "test/A_shared");
    auto bc_diag = upload<Real>(std::vector<Real>(n, 0), exec, "test/bc_diag");
    auto r_x = upload<Real>(std::vector<Real>(n, 0), exec, "test/rx");
    auto r_y = upload<Real>(std::vector<Real>(n, 0), exec, "test/ry");
    auto r_z = upload<Real>(std::vector<Real>(n, 0), exec, "test/rz");
    auto d_out = upload<Real>(std::vector<Real>(n, 0), exec, "test/d_out");

    const transport::assembly::MatrixView<decltype(A_shared), DenseEntryMap> shared_mat{A_shared, entries};
    const inc::MomentumSystemView<decltype(bc_diag), decltype(r_x), decltype(r_y), decltype(r_z), ScratchEntries>
        bc_scratch{bc_diag, r_x, r_y, r_z, {inc::IdentityDiagonal<Space>{n}}};

    AllStatus status(exec);
    status.begin_async();
    trans1.add_jacobian_async(shared_mat, status, derivative, mass_new);
    conv_op.add_jacobian_async(shared_mat, mgr, status, flux);
    diff_op.add_inner_jacobian_async(shared_mat, status, {}, diff_law);
    inc::add_momentum_boundary_async(bc_scratch, mgr, status, mu_face, prev_u,
                                     inc::flux_normal_speed(flux, rho_face), zero_corr, Real{0});

    trans3.add_residual_async(fields::pack(u_kx, u_ky, u_kz), fields::pack(r_x, r_y, r_z),
                              status, derivative, mass_new, hist3);
    conv_op.add_residual_async(u_kx, r_x, mgr, status, flux, recon, inc::velocity_inflow(0, rho_face));
    conv_op.add_residual_async(u_ky, r_y, mgr, status, flux, recon, inc::velocity_inflow(1, rho_face));
    conv_op.add_residual_async(u_kz, r_z, mgr, status, flux, recon, inc::velocity_inflow(2, rho_face));
    diff_op.add_inner_residual_async(u_kx, r_x, status, {}, diff_law, gr::GradientCorrection{gu});
    diff_op.add_inner_residual_async(u_ky, r_y, status, {}, diff_law, gr::GradientCorrection{gv});
    diff_op.add_inner_residual_async(u_kz, r_z, status, {}, diff_law, gr::GradientCorrection{gw});
    inc::add_pressure_source_async(src_op, r_x, r_y, r_z, grad_p, status);
    inc::add_transpose_viscous_async(mesh, a.connectivity.view(), aux_geom, mgr, r_x, r_y, r_z, gu, gv, gw, mu_face, status);
    inc::merge_momentum_boundary_diagonal_async(shared_mat, bc_diag, u_kx, u_ky, u_kz, r_x, r_y, r_z, status);
    status.check();

    const auto hA_unrelaxed = host_snapshot(exec, A_shared);
    std::vector<double> unrelaxed_diag(n);
    for (std::size_t i = 0; i < n; ++i) unrelaxed_diag[i] = static_cast<double>(hA_unrelaxed(i * n + i));

    status.begin_async();
    inc::apply_momentum_relaxation_async(shared_mat, mesh.geometry.cell_volume, d_out, alpha_u, status);
    status.check();

    const auto hA_shared = host_snapshot(exec, A_shared);
    const auto hd_out = host_snapshot(exec, d_out);
    const auto hrx = host_snapshot(exec, r_x);
    const auto hry = host_snapshot(exec, r_y);
    const auto hrz = host_snapshot(exec, r_z);
    const auto hukx = host_snapshot(exec, u_kx);
    const auto huky = host_snapshot(exec, u_ky);
    const auto hukz = host_snapshot(exec, u_kz);
    std::vector<double> A_delta(n * n);
    std::vector<double> r_vec[3];
    for (int c = 0; c < 3; ++c) r_vec[c].resize(n);
    for (std::size_t k = 0; k < n * n; ++k) A_delta[k] = static_cast<double>(hA_shared(k));
    for (std::size_t i = 0; i < n; ++i) {
        r_vec[0][i] = static_cast<double>(hrx(i));
        r_vec[1][i] = static_cast<double>(hry(i));
        r_vec[2][i] = static_cast<double>(hrz(i));
    }
    const std::vector<double> uk_vec[3]{
        {hukx(0), hukx(1), hukx(2)},
        {huky(0), huky(1), huky(2)},
        {hukz(0), hukz(1), hukz(2)}};
    std::vector<double> u_star_delta[3];
    for (int c = 0; c < 3; ++c) {
        const auto du = solve_dense(n, A_delta, r_vec[c]);
        u_star_delta[c].resize(n);
        for (std::size_t i = 0; i < n; ++i) u_star_delta[c][i] = uk_vec[c][i] + du[i];
    }

    // ---- Path B: three independent absolute-form solves (A + D) * u* = b + D * u_k ----
    const auto grads = std::array{gu, gv, gw};
    for (std::size_t c = 0; c < 3; ++c) {
        auto A_c = upload<Real>(std::vector<Real>(n * n, 0), exec, "test/A_c");
        auto b_c = upload<Real>(std::vector<Real>(n, 0), exec, "test/b_c");
        auto bx = upload<Real>(std::vector<Real>(n, 0), exec);
        auto by = upload<Real>(std::vector<Real>(n, 0), exec);
        auto bz = upload<Real>(std::vector<Real>(n, 0), exec);

        const transport::assembly::SystemView<decltype(A_c), decltype(b_c), DenseEntryMap> sys{A_c, b_c, entries};
        const inc::MomentumSystemView<decltype(A_c), decltype(bx), decltype(by), decltype(bz), DenseEntryMap>
            b_target{A_c, bx, by, bz, entries};

        status.begin_async();
        trans1.add_system_async(sys, status, derivative, mass_new, hist_comp[c]);
        conv_op.add_system_async(sys, mgr, status, flux, recon, inc::velocity_inflow(c, rho_face));
        diff_op.add_inner_system_async(sys, status, {}, diff_law, gr::GradientCorrection{grads[c]});
        inc::add_momentum_boundary_async(b_target, mgr, status, mu_face, prev_u,
                                         inc::flux_normal_speed(flux, rho_face), zero_corr, Real{0});
        src_op.add_async(b_c, status, inc::pressure_gradient_source<Real>(c, grad_p));
        inc::add_transpose_viscous_async(mesh, a.connectivity.view(), aux_geom, mgr, bx, by, bz, gu, gv, gw, mu_face, status);
        status.check();

        const auto hA_c = host_snapshot(exec, A_c);
        const auto hb_c = host_snapshot(exec, b_c);
        const auto hcomp = host_snapshot(exec, c == 0 ? bx : (c == 1 ? by : bz));
        std::vector<double> A_abs(n * n), b_abs(n);
        for (std::size_t k = 0; k < n * n; ++k) A_abs[k] = static_cast<double>(hA_c(k));
        for (std::size_t i = 0; i < n; ++i) {
            b_abs[i] = static_cast<double>(hb_c(i)) + static_cast<double>(hcomp(i));
            const double d_pat = ((1.0 - static_cast<double>(alpha_u)) / static_cast<double>(alpha_u)) * A_abs[i * n + i];
            A_abs[i * n + i] += d_pat;
            b_abs[i] += d_pat * uk_vec[c][i];
        }
        // Check diagonal is never tripled and equals the shared matrix entry-for-entry.
        for (std::size_t k = 0; k < n * n; ++k)
            check(std::abs(A_delta[k] - A_abs[k]) <= scaled_tol(1e-12, A_abs[k]), "shared matrix matches component matrix");
        const auto u_star_abs = solve_dense(n, A_abs, b_abs);
        for (std::size_t i = 0; i < n; ++i) {
            const double scale = std::max(1.0, std::abs(u_star_abs[i]));
            check(std::abs(u_star_delta[c][i] - u_star_abs[i]) <= scaled_tol(1e-12, scale, 512.0),
                  "delta-form solution matches absolute solve");
        }
    }

    // Check d_P matches alpha_u * V_P / a_P_unrelaxed == V_P / a_P_eff.
    for (std::size_t i = 0; i < n; ++i) {
        const double vol = static_cast<double>(fix.host.cell_volume[i]);
        const double expected_d = static_cast<double>(alpha_u) * vol / unrelaxed_diag[i];
        check(std::abs(static_cast<double>(hd_out(i)) - expected_d) <= scaled_tol(1e-13, expected_d),
              "d_P matches alpha_u * V_P / a_P");
    }
}

/// @brief Exercises explicit mixed-precision conversions with float storage and double compute arithmetic.
void test_mixed_conversions(const Exec& exec) {
    auto fix = two_cell_box(true);
    Attached a(fix, exec);
    bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{Real{1}}});
    set_all_walls(mgr, fix.host.patches.size());
    const auto mesh = a.mesh.view();
    const auto aux_geom = a.geometry.view();
    transport::balance::SourceOperator<Exec, double> source_op(mesh, exec);

    auto rx = upload<float>({0.0f, 0.0f}, exec);
    auto ry = upload<float>({0.0f, 0.0f}, exec);
    auto rz = upload<float>({0.0f, 0.0f}, exec);
    auto gpx = upload<double>({1.5, -0.5}, exec);
    auto gpy = upload<double>({2.0, 1.0}, exec);
    auto gpz = upload<double>({-1.0, 0.25}, exec);
    auto zd = upload<double>({0.0, 0.0}, exec);
    auto od = upload<double>({1.0, 1.0}, exec);
    auto grad_p = gr::cell_gradients(gpx, gpy, gpz);
    auto gu = gr::cell_gradients(zd, od, zd);
    auto gv = gr::cell_gradients(od, zd, zd);
    auto gw = gr::cell_gradients(zd, zd, zd);
    auto mu_cells = upload<double>({1.0, 3.0}, exec);
    auto mu = transport::InterpolatedCellCoefficient<decltype(mu_cells), transport::ArithmeticCoefficient>{
        mu_cells, {}};

    auto mat_vals = upload<float>({4.0f, 5.0f}, exec);
    SimpleMatrix<float> mat{mat_vals, {upload<std::size_t>({std::size_t{0}, std::size_t{1}}, exec)}};
    auto bc_diag = upload<double>({1.5, 2.5}, exec);
    auto ux = upload<float>({1.0f, -2.0f}, exec);
    auto uy = upload<float>({0.5f, 1.5f}, exec);
    auto uz = upload<float>({-0.5f, 0.25f}, exec);
    auto d_out = upload<float>({0.0f, 0.0f}, exec);

    AllStatus status(exec);
    status.begin_async();
    inc::add_pressure_source_async(source_op, rx, ry, rz, grad_p, status);
    inc::add_transpose_viscous_async<double>(mesh, a.connectivity.view(), aux_geom, mgr, rx, ry, rz, gu, gv, gw, mu, status);
    inc::merge_momentum_boundary_diagonal_async<double>(mat, bc_diag, ux, uy, uz, rx, ry, rz, status);
    inc::apply_momentum_relaxation_async<double>(mat, mesh.geometry.cell_volume, d_out, 0.5, status);
    status.check();

    const double tol = scaled_tol<float, double>(1e-5, 15.0);
    // Cell 0: p_source = (-2.25, -3.0, +1.5), transpose = (0, +1.0, 0), -bc*u = (-1.5, -0.75, +0.75).
    check(std::abs(host_snapshot(exec, rx)(0) - (-3.75)) <= tol, "mixed rx 0");
    check(std::abs(host_snapshot(exec, ry)(0) - (-2.75)) <= tol, "mixed ry 0");
    check(std::abs(host_snapshot(exec, rz)(0) - 2.25) <= tol, "mixed rz 0");
    check(std::abs(host_snapshot(exec, mat_vals)(0) - 11.0) <= tol, "mixed eff diag 0");
    check(std::abs(host_snapshot(exec, mat_vals)(1) - 15.0) <= tol, "mixed eff diag 1");
    check(std::abs(host_snapshot(exec, d_out)(0) - 1.5 / 11.0) <= tol, "mixed d_0");
    check(std::abs(host_snapshot(exec, d_out)(1) - 2.5 / 15.0) <= tol, "mixed d_1");

    // 45-degree tilted boundary face and tilted interior face evaluated in double against GeometryReal normals
    // (in FP32 builds, GeometryReal is float, exercising NewtonianStress::traction()'s stored-normal tolerance).
    {
        auto tilted = unit_cell(true);
        Attached ta(tilted, exec);
        bp::Manager<Model, Exec, Real> tmgr(ta.layout, Model{{Real{1}}});
        for (mesh::PatchId p = 0; p < 6; ++p) tmgr.set(p, bp::AdiabaticWall<Real>{});
        tmgr.set(1, bp::SlipWall<Real>{});
        tmgr.finalize();
        auto mu_t = upload<double>({0.0, 1.3, 0.0, 0.0, 0.0, 0.0}, exec);
        transport::FaceCoefficient<decltype(mu_t)> mu_face{mu_t};
        auto gux = upload<double>({0.5}, exec), guy = upload<double>({-0.3}, exec), guz = upload<double>({0.2}, exec);
        auto gvx = upload<double>({-0.5}, exec), gvy = upload<double>({0.2}, exec), gvz = upload<double>({-0.4}, exec);
        auto gwx = upload<double>({0.1}, exec), gwy = upload<double>({-0.25}, exec), gwz = upload<double>({-0.7}, exec);
        auto tgu = gr::cell_gradients(gux, guy, guz);
        auto tgv = gr::cell_gradients(gvx, gvy, gvz);
        auto tgw = gr::cell_gradients(gwx, gwy, gwz);
        auto trx = upload<double>({0.0}, exec), try_ = upload<double>({0.0}, exec), trz = upload<double>({0.0}, exec);
        status.begin_async();
        inc::add_transpose_viscous_async<double>(ta.mesh.view(), {}, ta.geometry.view(), tmgr, trx, try_, trz,
                                                 tgu, tgv, tgw, mu_face, status);
        status.check();

        const double s = 1.0 / std::sqrt(2.0);
        const math::Vector3<double> n{s, s, 0.0}, t{-s, s, 0.0};
        const math::Vector3<double> f_exp{host_snapshot(exec, trx)(0), host_snapshot(exec, try_)(0), host_snapshot(exec, trz)(0)};
        const double div_u = 0.5 + 0.2 - 0.7;
        const double expected_n = 1.4 * 1.3 * (0.5 * s * s + (-0.3 - 0.5) * s * s + 0.2 * s * s - (2.0 / 3.0) * div_u);
        const double ttol = scaled_tol<GeometryReal, double>(1e-12, 3.0);
        check(std::abs(f_exp.dot(t)) <= ttol, "mixed tilted slip tangential xy == 0");
        check(std::abs(f_exp.z) <= ttol, "mixed tilted slip tangential z == 0");
        check(std::abs(f_exp.dot(n) - expected_n) <= ttol, "mixed tilted slip normal matches");
    }
    {
        // Also cover the inner-face path with a 45-degree tilted normal stored in GeometryReal.
        auto tilted_pair = two_cell_box(false);
        const GeometryReal s = static_cast<GeometryReal>(1.0 / std::sqrt(2.0));
        // Rotate cell centroids and inner face normal by 45 degrees about z.
        tilted_pair.host.cell_centroid_x = {0, s};
        tilted_pair.host.cell_centroid_y = {0, s};
        tilted_pair.host.face_centroid_x[0] = GeometryReal{0.5} * s;
        tilted_pair.host.face_centroid_y[0] = GeometryReal{0.5} * s;
        tilted_pair.host.face_normal_x[0] = s;
        tilted_pair.host.face_normal_y[0] = s;
        tilted_pair.host.face_normal_z[0] = 0;
        tilted_pair.geometry.face_normal_dist[0] = GeometryReal{1};
        tilted_pair.geometry.face_area_over_normal_dist[0] = GeometryReal{1};
        tilted_pair.geometry.face_interp_weight[0] = GeometryReal{0.5};
        tilted_pair.geometry.face_non_ortho_x[0] = 0;
        tilted_pair.geometry.face_non_ortho_y[0] = 0;
        tilted_pair.geometry.face_non_ortho_z[0] = 0;
        // Keep outer face centroids at distance +0.5 along each outward normal from their owner centroid.
        for (std::size_t f = static_cast<std::size_t>(tilted_pair.host.n_inner_faces);
             f < static_cast<std::size_t>(tilted_pair.host.n_faces); ++f) {
            const auto o = static_cast<std::size_t>(tilted_pair.host.face_owner[f]);
            tilted_pair.host.face_centroid_x[f] = tilted_pair.host.cell_centroid_x[o] + GeometryReal{0.5} * tilted_pair.host.face_normal_x[f];
            tilted_pair.host.face_centroid_y[f] = tilted_pair.host.cell_centroid_y[o] + GeometryReal{0.5} * tilted_pair.host.face_normal_y[f];
            tilted_pair.host.face_centroid_z[f] = tilted_pair.host.cell_centroid_z[o] + GeometryReal{0.5} * tilted_pair.host.face_normal_z[f];
        }
        // Disable unrelated outer faces via FaceCoefficient = 0 so only inner face 0 contributes.
        Attached pa(tilted_pair, exec);
        bp::Manager<Model, Exec, Real> pmgr(pa.layout, Model{{Real{1}}});
        set_all_walls(pmgr, tilted_pair.host.patches.size());
        std::vector<double> mu_vec(static_cast<std::size_t>(tilted_pair.host.n_faces), 0.0);
        mu_vec[0] = 1.0;
        auto mu_t = upload<double>(mu_vec, exec);
        transport::FaceCoefficient<decltype(mu_t)> mu_face{mu_t};
        auto z2 = upload<double>({0.0, 0.0}, exec), o2 = upload<double>({1.0, 1.0}, exec);
        auto pgu = gr::cell_gradients(z2, o2, z2);
        auto pgv = gr::cell_gradients(o2, z2, z2);
        auto pgw = gr::cell_gradients(z2, z2, z2);
        auto prx = upload<double>({0.0, 0.0}, exec), pry = upload<double>({0.0, 0.0}, exec), prz = upload<double>({0.0, 0.0}, exec);
        status.begin_async();
        inc::add_transpose_viscous_async<double>(pa.mesh.view(), pa.connectivity.view(), pa.geometry.view(), pmgr, prx, pry, prz,
                                                 pgu, pgv, pgw, mu_face, status);
        status.check();
        const double sd = 1.0 / std::sqrt(2.0);
        const double ttol = scaled_tol<GeometryReal, double>(1e-12, 2.0);
        check(std::abs(host_snapshot(exec, prx)(0) - sd) <= ttol, "mixed tilted inner owner x");
        check(std::abs(host_snapshot(exec, pry)(0) - sd) <= ttol, "mixed tilted inner owner y");
        check(std::abs(host_snapshot(exec, prx)(1) + sd) <= ttol, "mixed tilted inner neigh x");
        check(std::abs(host_snapshot(exec, pry)(1) + sd) <= ttol, "mixed tilted inner neigh y");
    }
}

/// @brief MPI test checking interface-face conservation and owned-only updates across 2-4 ranks.
void test_distributed(const Exec& exec) {
    const auto comm = mpi::CommView::world();
    auto fix = distributed_line(comm);
    Attached a(fix, exec);
    bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{Real{1}}});
    set_all_walls(mgr, fix.host.patches.size());
    const auto mesh = a.mesh.view();
    const auto aux_geom = a.geometry.view();
    const auto n_own = static_cast<std::size_t>(fix.host.n_own);
    const auto n_cells = static_cast<std::size_t>(fix.host.n_cells);

    // Variable mu(x) = 1 + x_centroid across all local owned and ghost cells; u = (y, x, 0).
    std::vector<Real> mu_host(n_cells), zero_cells(n_cells, Real{0}), one_cells(n_cells, Real{1});
    std::vector<Real> gpx_host(n_cells);
    for (std::size_t i = 0; i < n_cells; ++i) {
        mu_host[i] = Real{1} + static_cast<Real>(fix.host.cell_centroid_x[i]);
        gpx_host[i] = static_cast<Real>(fix.host.cell_centroid_x[i]) * Real{2};
    }
    auto mu_cells = upload<Real>(mu_host, exec, "test/mpi_mu");
    transport::InterpolatedCellCoefficient<decltype(mu_cells), transport::ArithmeticCoefficient> mu_var{mu_cells, {}};
    auto zero_v = upload<Real>(zero_cells, exec);
    auto one_v = upload<Real>(one_cells, exec);
    auto gpx_v = upload<Real>(gpx_host, exec);
    auto gu = gr::cell_gradients(zero_v, one_v, zero_v);
    auto gv = gr::cell_gradients(one_v, zero_v, zero_v);
    auto gw = gr::cell_gradients(zero_v, zero_v, zero_v);
    auto grad_p = gr::cell_gradients(gpx_v, zero_v, zero_v);

    auto rx = upload<Real>(std::vector<Real>(n_own, 0), exec);
    auto ry = upload<Real>(std::vector<Real>(n_own, 0), exec);
    auto rz = upload<Real>(std::vector<Real>(n_own, 0), exec);
    transport::balance::SourceOperator<Exec, Real> source_op(mesh, exec);
    AllStatus status(exec);
    status.begin_async();
    inc::add_transpose_viscous_async(mesh, a.connectivity.view(), aux_geom, mgr, rx, ry, rz, gu, gv, gw, mu_var, status);
    inc::add_pressure_source_async(source_op, rx, ry, rz, grad_p, status);
    status.check();

    const auto hx = host_snapshot(exec, rx);
    const auto hy = host_snapshot(exec, ry);
    const auto hz = host_snapshot(exec, rz);
    const double total_x = static_cast<double>(fix.host.n_cells_g);
    double local_y_sum = 0.0;
    for (std::size_t i = 0; i < n_own; ++i) {
        const double xc = static_cast<double>(fix.host.cell_centroid_x[i]);
        // InterpolatedCellCoefficient uses owner mu on exterior boundary faces (half-step jump = 0.5).
        const bool is_global_end =
            (comm.rank() == 0 && i == 0) ||
            (comm.rank() == comm.size() - 1 && i + 1 == n_own);
        const double expected_y = is_global_end ? 0.5 : 1.0;
        check(std::abs(hx(i) - (-2.0 * xc)) <= scaled_tol(1e-12, 2.0 * total_x), "mpi pressure source x");
        check(std::abs(hy(i) - expected_y) <= scaled_tol(1e-12, total_x + 2.0), "mpi transpose viscous y");
        check(std::abs(hz(i)) <= scaled_tol(1e-12, 1.0), "mpi z zero");
        local_y_sum += static_cast<double>(hy(i));
    }
    const double global_y_sum = mpi::allreduce<mpi::Reduction::sum>(comm, local_y_sum);
    check(std::abs(global_y_sum - (total_x - 1.0)) <= scaled_tol(1e-12, total_x * (total_x + 2.0)),
          "mpi global transpose viscous conservation");

    // Verify relaxation preserves ghost sentinels on distributed extended d_out.
    auto mat_vals = upload<Real>(std::vector<Real>(n_own, Real{4}), exec);
    std::vector<std::size_t> diag_h(n_own);
    for (std::size_t i = 0; i < n_own; ++i) diag_h[i] = i;
    SimpleMatrix<Real> mat{mat_vals, {upload(diag_h, exec)}};
    auto d_ext = upload<Real>(std::vector<Real>(n_cells, Real{-123}), exec);
    status.begin_async();
    inc::apply_momentum_relaxation_async(mat, mesh.geometry.cell_volume, d_ext, Real{0.5}, status);
    status.check();
    const auto hd = host_snapshot(exec, d_ext);
    for (std::size_t i = 0; i < n_own; ++i)
        check(std::abs(hd(i) - 0.125) <= scaled_tol(1e-13, 1.0), "mpi relaxation d_P");
    for (std::size_t i = n_own; i < n_cells; ++i)
        check(hd(i) == Real{-123}, "mpi relaxation preserves ghost sentinel");
}

// ---- Expect-failure contract tests ----

void reject_pressure_source_bad_component(const Exec& exec) {
    auto gx = upload<Real>({Real{1}}, exec);
    auto g = gr::cell_gradients(gx, gx, gx);
    (void)inc::pressure_gradient_source<Real>(3, g);
}

void reject_pressure_source_nan_gradient(const Exec& exec) {
    auto fix = two_cell_box();
    Attached a(fix, exec);
    transport::balance::SourceOperator<Exec, Real> source_op(a.mesh.view(), exec);
    auto bad = upload<Real>({Kokkos::quiet_NaN_v<Real>, Real{0}}, exec);
    auto ok = upload<Real>({Real{0}, Real{0}}, exec);
    auto rx = upload<Real>({Real{0}, Real{0}}, exec);
    auto ry = upload<Real>({Real{0}, Real{0}}, exec);
    auto rz = upload<Real>({Real{0}, Real{0}}, exec);
    ts::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    inc::add_pressure_source_async(source_op, rx, ry, rz, gr::cell_gradients(bad, ok, ok), status);
    status.check();
}

void reject_pressure_source_short_gradient(const Exec& exec) {
    auto fix = two_cell_box();
    Attached a(fix, exec);
    transport::balance::SourceOperator<Exec, Real> source_op(a.mesh.view(), exec);
    auto short_g = upload<Real>({Real{1}}, exec);
    auto rx = upload<Real>({Real{0}, Real{0}}, exec);
    auto ry = upload<Real>({Real{0}, Real{0}}, exec);
    auto rz = upload<Real>({Real{0}, Real{0}}, exec);
    ts::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    inc::add_pressure_source_async(source_op, rx, ry, rz, gr::cell_gradients(short_g, short_g, short_g), status);
    status.check();
}

void reject_pressure_source_mismatched_rhs(const Exec& exec) {
    auto fix = two_cell_box();
    Attached a(fix, exec);
    transport::balance::SourceOperator<Exec, Real> source_op(a.mesh.view(), exec);
    auto g = upload<Real>({Real{0}, Real{0}}, exec);
    auto rx = upload<Real>({Real{0}, Real{0}}, exec);
    auto ry = upload<Real>({Real{0}}, exec);
    auto rz = upload<Real>({Real{0}, Real{0}}, exec);
    ts::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    inc::add_pressure_source_async(source_op, rx, ry, rz, gr::cell_gradients(g, g, g), status);
    status.check();
}

void reject_transpose_bad_viscosity(const Exec& exec) {
    auto fix = two_cell_box();
    Attached a(fix, exec);
    bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{Real{1}}});
    set_all_walls(mgr, fix.host.patches.size());
    auto z = upload<Real>({Real{0}, Real{0}}, exec);
    auto g = gr::cell_gradients(z, z, z);
    auto rx = upload<Real>({Real{0}, Real{0}}, exec);
    auto ry = upload<Real>({Real{0}, Real{0}}, exec);
    auto rz = upload<Real>({Real{0}, Real{0}}, exec);
    inc::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    inc::add_transpose_viscous_async(a.mesh.view(), a.connectivity.view(), {}, mgr, rx, ry, rz, g, g, g,
                                     transport::UniformCoefficient<Real>{Real{-0.1}}, status);
    status.check();
}

void reject_transpose_bad_bulk_viscosity(const Exec& exec) {
    auto fix = two_cell_box();
    Attached a(fix, exec);
    bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{Real{1}}});
    set_all_walls(mgr, fix.host.patches.size());
    auto z = upload<Real>({Real{0}, Real{0}}, exec);
    auto g = gr::cell_gradients(z, z, z);
    auto rx = upload<Real>({Real{0}, Real{0}}, exec);
    auto ry = upload<Real>({Real{0}, Real{0}}, exec);
    auto rz = upload<Real>({Real{0}, Real{0}}, exec);
    inc::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    inc::add_transpose_viscous_async(a.mesh.view(), a.connectivity.view(), {}, mgr, rx, ry, rz, g, g, g,
                                     transport::UniformCoefficient<Real>{Real{1.0}}, status,
                                     transport::UniformCoefficient<Real>{Real{-0.2}});
    status.check();
}

void reject_transpose_nan_gradient(const Exec& exec) {
    auto fix = two_cell_box();
    Attached a(fix, exec);
    bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{Real{1}}});
    set_all_walls(mgr, fix.host.patches.size());
    auto bad = upload<Real>({Kokkos::quiet_NaN_v<Real>, Real{0}}, exec);
    auto z = upload<Real>({Real{0}, Real{0}}, exec);
    auto rx = upload<Real>({Real{0}, Real{0}}, exec);
    auto ry = upload<Real>({Real{0}, Real{0}}, exec);
    auto rz = upload<Real>({Real{0}, Real{0}}, exec);
    inc::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    inc::add_transpose_viscous_async(a.mesh.view(), a.connectivity.view(), {}, mgr, rx, ry, rz,
                                     gr::cell_gradients(bad, z, z), gr::cell_gradients(z, z, z), gr::cell_gradients(z, z, z),
                                     transport::UniformCoefficient<Real>{Real{1.0}}, status);
    status.check();
}

void reject_transpose_bad_normal(const Exec& exec) {
    auto fix = two_cell_box();
    fix.host.face_normal_x[0] = GeometryReal{2.0};
    Attached a(fix, exec);
    bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{Real{1}}});
    set_all_walls(mgr, fix.host.patches.size());
    auto z = upload<Real>({Real{0}, Real{0}}, exec);
    auto g = gr::cell_gradients(z, z, z);
    auto rx = upload<Real>({Real{0}, Real{0}}, exec);
    auto ry = upload<Real>({Real{0}, Real{0}}, exec);
    auto rz = upload<Real>({Real{0}, Real{0}}, exec);
    inc::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    inc::add_transpose_viscous_async(a.mesh.view(), a.connectivity.view(), {}, mgr, rx, ry, rz, g, g, g,
                                     transport::UniformCoefficient<Real>{Real{1.0}}, status);
    status.check();
}

void reject_transpose_ungrouped_faces(const Exec& exec) {
    auto fix = two_cell_box();
    Attached a(fix, exec);
    bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{Real{1}}});
    set_all_walls(mgr, fix.host.patches.size());
    auto ungrouped = a.mesh.view();
    ungrouped.sizes.faces_grouped = false;
    auto z = upload<Real>({Real{0}, Real{0}}, exec);
    auto g = gr::cell_gradients(z, z, z);
    auto rx = upload<Real>({Real{0}, Real{0}}, exec);
    auto ry = upload<Real>({Real{0}, Real{0}}, exec);
    auto rz = upload<Real>({Real{0}, Real{0}}, exec);
    inc::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    inc::add_transpose_viscous_async(ungrouped, a.connectivity.view(), {}, mgr, rx, ry, rz, g, g, g,
                                     transport::UniformCoefficient<Real>{Real{1.0}}, status);
    status.check();
}

/// @brief Verifies that inner-face assembly requires cell-to-face rows.
void reject_transpose_missing_cell_faces(const Exec& exec) {
    const auto fix = two_cell_box();
    Attached a(fix, exec);
    bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{Real{1}}});
    set_all_walls(mgr, fix.host.patches.size());
    auto z = upload<Real>({Real{0}, Real{0}}, exec);
    auto g = gr::cell_gradients(z, z, z);
    auto rx = upload<Real>({Real{0}, Real{0}}, exec);
    auto ry = upload<Real>({Real{0}, Real{0}}, exec);
    auto rz = upload<Real>({Real{0}, Real{0}}, exec);
    inc::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    inc::add_transpose_viscous_async(a.mesh.view(), {}, {}, mgr, rx, ry, rz, g, g, g,
                                    transport::UniformCoefficient<Real>{Real{1}}, status);
    status.check();
}

struct UnsupportedCondition {};

void reject_transpose_unsupported_boundary(const Exec& exec) {
    auto fix = unit_cell(false);
    Attached a(fix, exec);
    bp::Manager<Model, Exec, Real, UnsupportedCondition> mgr(a.layout, Model{{Real{1}}});
    for (mesh::PatchId p = 0; p < 6; ++p) mgr.set(p, bp::AdiabaticWall<Real>{});
    mgr.set(1, UnsupportedCondition{});
    mgr.finalize();
    auto z = upload<Real>({Real{0}}, exec);
    auto g = gr::cell_gradients(z, z, z);
    auto rx = upload<Real>({Real{0}}, exec), ry = upload<Real>({Real{0}}, exec), rz = upload<Real>({Real{0}}, exec);
    inc::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    inc::add_transpose_viscous_async(a.mesh.view(), {}, {}, mgr, rx, ry, rz, g, g, g,
                                     transport::UniformCoefficient<Real>{Real{1.0}}, status);
    status.check();
}

void reject_relaxation_alpha_zero(const Exec& exec) {
    SimpleMatrix<Real> mat{upload<Real>({Real{2}}, exec), {upload<std::size_t>({std::size_t{0}}, exec)}};
    auto vol = upload<Real>({Real{1}}, exec), d = upload<Real>({Real{0}}, exec);
    inc::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    inc::apply_momentum_relaxation_async(mat, vol, d, Real{0}, status);
    status.check();
}

void reject_relaxation_alpha_gt_one(const Exec& exec) {
    SimpleMatrix<Real> mat{upload<Real>({Real{2}}, exec), {upload<std::size_t>({std::size_t{0}}, exec)}};
    auto vol = upload<Real>({Real{1}}, exec), d = upload<Real>({Real{0}}, exec);
    inc::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    inc::apply_momentum_relaxation_async(mat, vol, d, Real{1.1}, status);
    status.check();
}

void reject_relaxation_alpha_nan(const Exec& exec) {
    SimpleMatrix<Real> mat{upload<Real>({Real{2}}, exec), {upload<std::size_t>({std::size_t{0}}, exec)}};
    auto vol = upload<Real>({Real{1}}, exec), d = upload<Real>({Real{0}}, exec);
    inc::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    inc::apply_momentum_relaxation_async(mat, vol, d, Kokkos::quiet_NaN_v<Real>, status);
    status.check();
}

void reject_relaxation_nonpositive_diag(const Exec& exec) {
    SimpleMatrix<Real> mat{upload<Real>({Real{0}}, exec), {upload<std::size_t>({std::size_t{0}}, exec)}};
    auto vol = upload<Real>({Real{1}}, exec), d = upload<Real>({Real{0}}, exec);
    inc::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    inc::apply_momentum_relaxation_async(mat, vol, d, Real{0.5}, status);
    status.check();
}

void reject_relaxation_negative_bc_diag(const Exec& exec) {
    SimpleMatrix<Real> mat{upload<Real>({Real{2}}, exec), {upload<std::size_t>({std::size_t{0}}, exec)}};
    auto bc = upload<Real>({Real{-0.5}}, exec);
    auto z = upload<Real>({Real{0}}, exec);
    inc::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    inc::merge_momentum_boundary_diagonal_async(mat, bc, z, z, z, z, z, z, status);
    status.check();
}

void reject_relaxation_fp32_overflow(const Exec& exec) {
    SimpleMatrix<float> mat{upload<float>({1.0e38f}, exec), {upload<std::size_t>({std::size_t{0}}, exec)}};
    auto vol = upload<double>({1.0}, exec);
    auto d = upload<float>({0.0f}, exec);
    inc::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    inc::apply_momentum_relaxation_async<double>(mat, vol, d, 0.1, status);
    status.check();
}

} // namespace

/// @brief Runs incompressible momentum helper unit, MPI, equivalence, or isolated rejection tests.
int main(int argc, char** argv) {
    const std::array cases{
        test::Case{"component_sources", test_component_sources},
        test::Case{"pressure_source", test_pressure_source},
        test::Case{"transpose_viscous", test_transpose_viscous},
        test::Case{"transpose_viscous_slip_symmetry", test_transpose_viscous_slip_symmetry},
        test::Case{"relaxation", test_relaxation},
        test::Case{"shared_matrix_equivalence", test_shared_matrix_equivalence},
        test::Case{"mixed_conversions", test_mixed_conversions},
        test::Case{"distributed", test_distributed}};
    const std::array rejected{
        test::Case{"reject_pressure_source_bad_component", reject_pressure_source_bad_component},
        test::Case{"reject_pressure_source_nan_gradient", reject_pressure_source_nan_gradient},
        test::Case{"reject_pressure_source_short_gradient", reject_pressure_source_short_gradient},
        test::Case{"reject_pressure_source_mismatched_rhs", reject_pressure_source_mismatched_rhs},
        test::Case{"reject_transpose_bad_viscosity", reject_transpose_bad_viscosity},
        test::Case{"reject_transpose_bad_bulk_viscosity", reject_transpose_bad_bulk_viscosity},
        test::Case{"reject_transpose_nan_gradient", reject_transpose_nan_gradient},
        test::Case{"reject_transpose_bad_normal", reject_transpose_bad_normal},
        test::Case{"reject_transpose_ungrouped_faces", reject_transpose_ungrouped_faces},
        test::Case{"reject_transpose_missing_cell_faces", reject_transpose_missing_cell_faces},
        test::Case{"reject_transpose_unsupported_boundary", reject_transpose_unsupported_boundary},
        test::Case{"reject_relaxation_alpha_zero", reject_relaxation_alpha_zero},
        test::Case{"reject_relaxation_alpha_gt_one", reject_relaxation_alpha_gt_one},
        test::Case{"reject_relaxation_alpha_nan", reject_relaxation_alpha_nan},
        test::Case{"reject_relaxation_nonpositive_diag", reject_relaxation_nonpositive_diag},
        test::Case{"reject_relaxation_negative_bc_diag", reject_relaxation_negative_bc_diag},
        test::Case{"reject_relaxation_fp32_overflow", reject_relaxation_fp32_overflow}};
    if (argc == 2)
        for (const auto& c : rejected)
            if (c.name == argv[1]) return test::run(argc, argv, "transport.incompressible", rejected);
    return test::run(argc, argv, "transport.incompressible", cases);
}
