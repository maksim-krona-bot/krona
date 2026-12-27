#include <krona/transport/incompressible/boundary/pressure_boundary.hpp>
#include <krona/transport/incompressible/continuity.hpp>
#include <krona/transport/incompressible/interpolated_mass_flux.hpp>
#include <krona/transport/incompressible/pressure_pin.hpp>
#include <krona/transport/incompressible/rhie_chow.hpp>
#include <krona/transport/incompressible/status.hpp>

#include <harness/runner.hpp>
#include <harness/snapshot.hpp>
#include <krona/boundary/physical/manager.hpp>
#include <krona/halo/exchange.hpp>
#include <krona/mesh/device/aux_storage.hpp>
#include <krona/mesh/device/mesh_storage.hpp>
#include <krona/mpi/collectives.hpp>
#include <krona/numerics/gradient/correction.hpp>
#include <krona/numerics/time/derivative.hpp>
#include <krona/transport/scalar/diffusion/operator.hpp>
#include <krona/transport/scalar/status.hpp>

#include <Kokkos_NumericTraits.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace {

using namespace krona;
namespace inc = transport::incompressible;
namespace bp = boundary::physical;
namespace ts = transport::scalar;
namespace td = transport::scalar::diffusion;
namespace gr = numerics::gradient;
namespace tm = numerics::time;
using Exec = execution::ExecutionSpace;
using Space = typename Exec::memory_space;
using Real = ComputeReal;
using Vec = math::Vector3<Real>;
using Model = bp::Incompressible<thermodynamics::ConstantDensity<Real>, false>;
using AllStatus = diagnostics::Status<Exec, ts::DiagnosticGroup, inc::DiagnosticGroup>;
using test::check;
using test::host_snapshot;

/// @brief Computes an absolute tolerance keeping strict FP64 checks while scaling with FP32/MIXED precision.
template<class A = Real, class B = Real>
double scaled_tol(double fp64_tol, double scale = 1.0, double factor = 256.0) {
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

/// @brief Owns device mesh, auxiliary buffers, and boundary layout for a fixture.
struct Attached {
    mesh::device::MeshStorage<Exec> mesh;
    mesh::device::AuxConnectivityStorage<Exec> connectivity;
    mesh::device::AuxGeometryStorage<Exec> geometry;
    boundary::BoundaryLayout<Exec, Real> layout;

    Attached(const Fixture& f, const Exec& exec, mesh::device::MeshData extra = mesh::device::MeshData::None)
        : mesh(f.host,
               mesh::device::MeshOptions{mesh::device::MeshData::FaceCells |
                                         mesh::device::MeshData::Geometry | extra},
               exec),
          connectivity(f.connectivity, exec),
          geometry(f.geometry, exec),
          layout(f.host, mesh.view(), exec) {}
};

/// @brief Device functor reading a per-cell value from a rank-1 view.
template<class View>
struct ViewCellProvider {
    View values;
    KOKKOS_INLINE_FUNCTION auto operator()(std::size_t cell) const { return values(cell); }
};

/// @brief Device functor returning a nonzero rate on a single target cell.
struct SingleCellRateProvider {
    std::size_t target = 0;
    Real rate = Real{0};
    KOKKOS_INLINE_FUNCTION Real operator()(std::size_t cell) const {
        return cell == target ? rate : Real{0};
    }
};

/// @brief Uploads a host vector into a rank-1 view in `Space`.
template<class T>
Kokkos::View<T*, Space> upload(const std::vector<T>& data, const Exec& exec, const char* label = "test/vec") {
    return test::upload_values<T>(exec, label, std::span<const T>{data});
}

/// @brief Allocates a zero-initialized rank-1 view in `Space`.
template<class T>
Kokkos::View<T*, Space> zeros(std::size_t n, const Exec& exec, const char* label = "test/zeros") {
    Kokkos::View<T*, Space> view(Kokkos::view_alloc(exec, std::string(label)), n);
    exec.fence("test zeros");
    return view;
}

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

/// @brief Finalizes auxiliary metric metadata on `f`.
void finish_fixture(Fixture& f) {
    auto& m = f.host;
    m.n_faces = static_cast<LocalIndex>(m.face_owner.size());
    m.n_bfaces_g = static_cast<std::uint64_t>(m.n_faces - m.n_inner_faces);
    m.n_labeled_bfaces_g = m.n_bfaces_g;
    f.geometry.n_faces = m.n_faces;
    f.geometry.n_cells = m.n_cells;
    f.geometry.active_mask = mesh::AuxGeomType::FaceNormalDistance | mesh::AuxGeomType::FaceAreaOverNormalDistance |
                             mesh::AuxGeomType::FaceInterpolationWeights | mesh::AuxGeomType::FaceNonOrthogonalityVector;
    build_cell_faces(f);
}

/// @brief Builds a uniform 4-cell 1D mesh along x with spacing 1 and cross-section 1.
Fixture chain_4cell() {
    Fixture f;
    auto& m = f.host;
    m.rank = 0;
    m.nprocs = 1;
    m.n_own = 4;
    m.n_cells = 4;
    m.n_cells_g = 4;
    m.faces_grouped = true;
    m.cell_gid = {0, 1, 2, 3};
    m.cell_donor = {-1, -1, -1, -1};
    m.patches.resize(6);
    const char* names[6]{"inlet", "outlet", "ym", "yp", "zm", "zp"};
    for (std::size_t p = 0; p < 6; ++p) m.patches[p].name = names[p];

    for (LocalIndex c = 0; c < 4; ++c) {
        m.cell_centroid_x.push_back(static_cast<GeometryReal>(c) + GeometryReal{0.5});
        m.cell_centroid_y.push_back(GeometryReal{0.5});
        m.cell_centroid_z.push_back(GeometryReal{0.5});
        m.cell_volume.push_back(GeometryReal{1.0});
    }
    for (LocalIndex c = 0; c < 3; ++c) {
        add_mesh_face(f, c, c + 1, static_cast<GeometryReal>(c + 1), GeometryReal{0.5}, GeometryReal{0.5},
                      GeometryReal{1}, GeometryReal{0}, GeometryReal{0}, GeometryReal{1}, -1);
    }
    m.n_internal_faces = 3;
    m.n_inner_faces = 3;

    add_mesh_face(f, 0, -1, GeometryReal{0}, GeometryReal{0.5}, GeometryReal{0.5}, -1, 0, 0, 1, 0);
    add_mesh_face(f, 3, -1, GeometryReal{4}, GeometryReal{0.5}, GeometryReal{0.5}, 1, 0, 0, 1, 1);
    for (LocalIndex c = 0; c < 4; ++c)
        add_mesh_face(f, c, -1, static_cast<GeometryReal>(c) + GeometryReal{0.5}, 0, GeometryReal{0.5}, 0, -1, 0, 1, 2);
    for (LocalIndex c = 0; c < 4; ++c)
        add_mesh_face(f, c, -1, static_cast<GeometryReal>(c) + GeometryReal{0.5}, 1, GeometryReal{0.5}, 0, 1, 0, 1, 3);
    for (LocalIndex c = 0; c < 4; ++c)
        add_mesh_face(f, c, -1, static_cast<GeometryReal>(c) + GeometryReal{0.5}, GeometryReal{0.5}, 0, 0, 0, -1, 1, 4);
    for (LocalIndex c = 0; c < 4; ++c)
        add_mesh_face(f, c, -1, static_cast<GeometryReal>(c) + GeometryReal{0.5}, GeometryReal{0.5}, 1, 0, 0, 1, 1, 5);
    finish_fixture(f);
    return f;
}

/// @brief Builds a single-cell closed unit box (`n_inner_faces == 0`).
Fixture single_cell_box() {
    Fixture f;
    auto& m = f.host;
    m.rank = 0;
    m.nprocs = 1;
    m.n_own = 1;
    m.n_cells = 1;
    m.n_cells_g = 1;
    m.faces_grouped = true;
    m.cell_gid = {42};
    m.cell_donor = {-1};
    m.cell_centroid_x = {GeometryReal{0.5}};
    m.cell_centroid_y = {GeometryReal{0.5}};
    m.cell_centroid_z = {GeometryReal{0.5}};
    m.cell_volume = {GeometryReal{1.25}};
    m.patches.resize(6);
    const char* names[6]{"xm", "xp", "ym", "yp", "zm", "zp"};
    for (std::size_t p = 0; p < 6; ++p) m.patches[p].name = names[p];
    m.n_internal_faces = 0;
    m.n_inner_faces = 0;
    add_mesh_face(f, 0, -1, 0, GeometryReal{0.5}, GeometryReal{0.5}, -1, 0, 0, 1, 0);
    add_mesh_face(f, 0, -1, 1, GeometryReal{0.5}, GeometryReal{0.5}, 1, 0, 0, 1, 1);
    add_mesh_face(f, 0, -1, GeometryReal{0.5}, 0, GeometryReal{0.5}, 0, -1, 0, 1, 2);
    add_mesh_face(f, 0, -1, GeometryReal{0.5}, 1, GeometryReal{0.5}, 0, 1, 0, 1, 3);
    add_mesh_face(f, 0, -1, GeometryReal{0.5}, GeometryReal{0.5}, 0, 0, 0, -1, 1, 4);
    add_mesh_face(f, 0, -1, GeometryReal{0.5}, GeometryReal{0.5}, 1, 0, 0, 1, 1, 5);
    finish_fixture(f);
    return f;
}

/// @brief Builds a nonorthogonal 3-cell mesh with skewed internal faces and tilted outlet face.
Fixture nonortho_three_cell() {
    Fixture f;
    auto& m = f.host;
    m.rank = 0;
    m.nprocs = 1;
    m.n_own = 3;
    m.n_cells = 3;
    m.n_cells_g = 3;
    m.faces_grouped = true;
    m.cell_gid = {10, 11, 12};
    m.cell_donor = {-1, -1, -1};
    m.patches.resize(5);
    const char* names[5]{"inlet", "wall", "slip", "sym", "outlet"};
    for (std::size_t p = 0; p < 5; ++p) m.patches[p].name = names[p];

    // Staggered centroids create nonorthogonal internal face vectors and non-0.5 owner weights.
    m.cell_centroid_x = {GeometryReal{0.5}, GeometryReal{1.6}, GeometryReal{2.9}};
    m.cell_centroid_y = {GeometryReal{0.5}, GeometryReal{0.95}, GeometryReal{0.35}};
    m.cell_centroid_z = {GeometryReal{0.5}, GeometryReal{0.65}, GeometryReal{0.45}};
    m.cell_volume = {GeometryReal{1.1}, GeometryReal{1.4}, GeometryReal{0.95}};

    const GeometryReal inv_s2 = static_cast<GeometryReal>(1.0 / std::sqrt(2.0));
    const GeometryReal n1_len = static_cast<GeometryReal>(std::sqrt(1.0 + 0.3 * 0.3 + 0.1 * 0.1));
    const GeometryReal n2_len = static_cast<GeometryReal>(std::sqrt(1.0 + 0.25 * 0.25 + 0.15 * 0.15));
    add_mesh_face(f, 0, 1, GeometryReal{1.02}, GeometryReal{0.72}, GeometryReal{0.58},
                  GeometryReal{1.0} / n1_len, GeometryReal{0.3} / n1_len, GeometryReal{0.1} / n1_len,
                  GeometryReal{1.2}, -1);
    add_mesh_face(f, 1, 2, GeometryReal{2.22}, GeometryReal{0.62}, GeometryReal{0.52},
                  GeometryReal{1.0} / n2_len, GeometryReal{-0.25} / n2_len, GeometryReal{-0.15} / n2_len,
                  GeometryReal{1.35}, -1);
    m.n_internal_faces = 2;
    m.n_inner_faces = 2;

    add_mesh_face(f, 0, -1, GeometryReal{0.0}, GeometryReal{0.65}, GeometryReal{0.48}, -1, 0, 0, GeometryReal{1.05}, 0);
    add_mesh_face(f, 0, -1, GeometryReal{0.55}, GeometryReal{0.0}, GeometryReal{0.52}, 0, -1, 0, GeometryReal{1.1}, 1);
    add_mesh_face(f, 1, -1, GeometryReal{1.65}, GeometryReal{1.5}, GeometryReal{0.65}, 0, 1, 0, GeometryReal{1.15}, 2);
    add_mesh_face(f, 1, -1, GeometryReal{1.6}, GeometryReal{0.95}, GeometryReal{0.0}, 0, 0, -1, GeometryReal{1.0}, 3);
    add_mesh_face(f, 2, -1, GeometryReal{3.45}, GeometryReal{0.65}, GeometryReal{0.55},
                  inv_s2, inv_s2, 0, GeometryReal{1.25}, 4);
    finish_fixture(f);
    return f;
}

/// @brief Duck-typed CSR entry map for a dense square matrix stored row-major.
struct DenseEntryMap {
    using memory_space = Space;
    Kokkos::View<std::size_t*, Space> owner_entries;
    Kokkos::View<std::size_t*, Space> neighbour_entries;
    Kokkos::View<std::size_t*, Space> diagonal;
};

/// @brief Duck-typed matrix + RHS view matching `DiffusionOperator` and `pin_pressure_system_async`.
template<class Value>
struct DenseSystemView {
    Kokkos::View<Value*, Space> values;
    Kokkos::View<Value*, Space> rhs;
    DenseEntryMap entries;
};

/// @brief Builds row-major dense slot maps matching `mesh`.
DenseEntryMap make_dense_entry_map(const mesh::host::MeshPart& m, const Exec& exec) {
    const auto n = static_cast<std::size_t>(m.n_own);
    const auto cols = static_cast<std::size_t>(m.n_cells);
    std::vector<std::size_t> diag(n, 0);
    std::vector<std::size_t> owner(static_cast<std::size_t>(m.n_inner_faces), 0);
    std::vector<std::size_t> neigh(static_cast<std::size_t>(m.n_internal_faces), 0);
    for (std::size_t i = 0; i < n; ++i) diag[i] = i * cols + i;
    for (LocalIndex f = 0; f < m.n_inner_faces; ++f) {
        const auto k = static_cast<std::size_t>(f);
        const auto o = static_cast<std::size_t>(m.face_owner[k]);
        const auto ng = static_cast<std::size_t>(m.face_neigh[k]);
        owner[k] = o * cols + ng;
        if (f < m.n_internal_faces) neigh[k] = ng * cols + o;
    }
    return {upload(owner, exec, "test/owner_slots"),
            upload(neigh, exec, "test/neigh_slots"),
            upload(diag, exec, "test/diag_slots")};
}

/// @brief Solves a small dense linear system `A * x = b` via Gaussian elimination with partial pivoting.
std::vector<double> solve_dense(std::size_t n, std::vector<double> a, std::vector<double> b) {
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t pivot = k;
        double best = std::abs(a[k * n + k]);
        for (std::size_t i = k + 1; i < n; ++i) {
            const double cand = std::abs(a[i * n + k]);
            if (cand > best) {
                best = cand;
                pivot = i;
            }
        }
        check(best > 0.0, "dense solver encountered singular matrix");
        if (pivot != k) {
            for (std::size_t j = k; j < n; ++j) std::swap(a[k * n + j], a[pivot * n + j]);
            std::swap(b[k], b[pivot]);
        }
        for (std::size_t i = k + 1; i < n; ++i) {
            const double factor = a[i * n + k] / a[k * n + k];
            for (std::size_t j = k; j < n; ++j) a[i * n + j] -= factor * a[k * n + j];
            b[i] -= factor * b[k];
        }
    }
    std::vector<double> x(n, 0.0);
    for (std::size_t i = n; i-- > 0;) {
        double sum = b[i];
        for (std::size_t j = i + 1; j < n; ++j) sum -= a[i * n + j] * x[j];
        x[i] = sum / a[i * n + i];
    }
    return x;
}

/// @brief Verifies symmetry and strict positive definiteness via Cholesky factorization.
bool is_spd(std::size_t n, const std::vector<double>& a, double sym_tol = 1.0e-12) {
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = i + 1; j < n; ++j)
            if (std::abs(a[i * n + j] - a[j * n + i]) > sym_tol * std::max(1.0, std::abs(a[i * n + j])))
                return false;
    std::vector<double> l(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            double sum = a[i * n + j];
            for (std::size_t k = 0; k < j; ++k) sum -= l[i * n + k] * l[j * n + k];
            if (i == j) {
                if (!(sum > 0.0) || !std::isfinite(sum)) return false;
                l[i * n + i] = std::sqrt(sum);
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    return true;
}

/// @brief Computes cell-wise discrete continuity residual `sum_{f in dP} (+/- m_f) + V_P * drho_dt`.
std::vector<double> cell_continuity_residuals(const mesh::host::MeshPart& m,
                                              const std::vector<double>& flux,
                                              const std::vector<double>& drho_dt = {}) {
    std::vector<double> res(static_cast<std::size_t>(m.n_own), 0.0);
    for (LocalIndex f = 0; f < m.n_faces; ++f) {
        const auto k = static_cast<std::size_t>(f);
        const auto o = static_cast<std::size_t>(m.face_owner[k]);
        res[o] += flux[k];
        if (f < m.n_internal_faces) {
            const auto ng = static_cast<std::size_t>(m.face_neigh[k]);
            res[ng] -= flux[k];
        }
    }
    if (!drho_dt.empty()) {
        for (std::size_t i = 0; i < res.size(); ++i)
            res[i] += static_cast<double>(m.cell_volume[i]) * drho_dt[i];
    }
    return res;
}

/// @brief Converts a Kokkos view snapshot into `std::vector<double>`.
template<class View>
std::vector<double> to_doubles(const Exec& exec, const View& view) {
    const auto snap = host_snapshot(exec, view);
    std::vector<double> out(snap.size());
    for (std::size_t i = 0; i < snap.size(); ++i) out[i] = static_cast<double>(snap[i]);
    return out;
}

/// @brief Evaluates the exact linear pressure field `p0 + dot(grad, x)`.
Real eval_linear(Real p0, Vec g, GeometryReal x, GeometryReal y, GeometryReal z) {
    return p0 + g.x * static_cast<Real>(x) + g.y * static_cast<Real>(y) + g.z * static_cast<Real>(z);
}

/// @brief Verifies exact linear-pressure cancellation in Rhie-Chow on both orthogonal and nonorthogonal meshes.
void test_rhie_chow_linear_pressure(const Exec& exec) {
    const auto run_mesh = [&](const Fixture& fix, bool tilted_outlet) {
        Attached a(fix, exec);
        const auto& m = fix.host;
        const std::size_t n_cells = static_cast<std::size_t>(m.n_cells);
        const std::size_t n_faces = static_cast<std::size_t>(m.n_faces);

        const Real p0 = Real{101.0};
        const Vec gp{Real{3.5}, Real{-2.25}, Real{1.75}};
        const Real rho = Real{2.5};

        bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{rho}});
        if (!tilted_outlet) {
            mgr.set(0, bp::VelocityInlet<Real>{{Real{1.5}, Real{-0.5}, Real{0.25}}, Real{300}});
            mgr.set(1, bp::PressureOutlet<Real>{eval_linear(p0, gp, 4, GeometryReal{0.5}, GeometryReal{0.5}), {}});
            mgr.set(2, bp::AdiabaticWall<Real>{{Real{0.2}, Real{0}, Real{0}}});
            mgr.set(3, bp::SlipWall<Real>{{Real{0.4}, Real{0}, Real{0}}});
            mgr.set(4, bp::Symmetry{});
            mgr.set(5, bp::AdiabaticWall<Real>{{Real{0}, Real{0}, Real{0}}});
        } else {
            mgr.set(0, bp::VelocityInlet<Real>{{Real{2.0}, Real{0.5}, Real{-0.25}}, Real{300}});
            mgr.set(1, bp::AdiabaticWall<Real>{{Real{0}, Real{0}, Real{0}}});
            mgr.set(2, bp::SlipWall<Real>{{Real{0.5}, Real{0}, Real{0}}});
            mgr.set(3, bp::Symmetry{});
            mgr.set(4, bp::PressureOutlet<Real>{
                eval_linear(p0, gp, GeometryReal{3.45}, GeometryReal{0.65}, GeometryReal{0.55}), {}});
        }
        mgr.finalize();

        std::vector<Real> p_host(n_cells), d_host(n_cells), ux_host(n_cells), uy_host(n_cells), uz_host(n_cells);
        std::vector<Real> gpx_host(n_cells, gp.x), gpy_host(n_cells, gp.y), gpz_host(n_cells, gp.z);
        for (std::size_t i = 0; i < n_cells; ++i) {
            p_host[i] = eval_linear(p0, gp, m.cell_centroid_x[i], m.cell_centroid_y[i], m.cell_centroid_z[i]);
            d_host[i] = Real{0.35} + Real{0.15} * static_cast<Real>(i);
            ux_host[i] = Real{1.2} + Real{0.3} * static_cast<Real>(i);
            uy_host[i] = Real{0.4} - Real{0.1} * static_cast<Real>(i);
            uz_host[i] = Real{-0.2} + Real{0.05} * static_cast<Real>(i);
        }
        auto p = upload(p_host, exec);
        auto d = upload(d_host, exec);
        auto ux = upload(ux_host, exec);
        auto uy = upload(uy_host, exec);
        auto uz = upload(uz_host, exec);
        auto gpx = upload(gpx_host, exec);
        auto gpy = upload(gpy_host, exec);
        auto gpz = upload(gpz_host, exec);
        auto mdot = zeros<Real>(n_faces, exec);

        AllStatus status(exec);
        status.begin_async();
        inc::compute_rhie_chow_mass_flux_async(
            a.mesh.view(), a.geometry.view(), mgr, mdot, ux, uy, uz, p,
            gr::cell_gradients(gpx, gpy, gpz), d, transport::UniformCoefficient<Real>{rho}, status);
        status.check();

        const auto flux = to_doubles(exec, mdot);
        const double tol = scaled_tol(1.0e-12, 120.0, 2048.0);
        for (LocalIndex f = 0; f < m.n_inner_faces; ++f) {
            const auto k = static_cast<std::size_t>(f);
            const auto o = static_cast<std::size_t>(m.face_owner[k]);
            const auto ng = static_cast<std::size_t>(m.face_neigh[k]);
            const double w_o = static_cast<double>(fix.geometry.face_interp_weight[k]);
            const double ufx = w_o * static_cast<double>(ux_host[o]) + (1.0 - w_o) * static_cast<double>(ux_host[ng]);
            const double ufy = w_o * static_cast<double>(uy_host[o]) + (1.0 - w_o) * static_cast<double>(uy_host[ng]);
            const double ufz = w_o * static_cast<double>(uz_host[o]) + (1.0 - w_o) * static_cast<double>(uz_host[ng]);
            const double un = ufx * static_cast<double>(m.face_normal_x[k]) +
                              ufy * static_cast<double>(m.face_normal_y[k]) +
                              ufz * static_cast<double>(m.face_normal_z[k]);
            const double expected = static_cast<double>(rho) * static_cast<double>(m.face_area[k]) * un;
            check(std::abs(flux[k] - expected) <= tol, "Rhie-Chow linear pressure must cancel on inner faces");
        }
        // Outlet face is the last face in nonortho_three_cell, and face index 4 in chain_4cell.
        const std::size_t out_f = tilted_outlet ? (n_faces - 1) : std::size_t{4};
        const auto o = static_cast<std::size_t>(m.face_owner[out_f]);
        const double un = static_cast<double>(ux_host[o]) * static_cast<double>(m.face_normal_x[out_f]) +
                          static_cast<double>(uy_host[o]) * static_cast<double>(m.face_normal_y[out_f]) +
                          static_cast<double>(uz_host[o]) * static_cast<double>(m.face_normal_z[out_f]);
        const double expected_out = static_cast<double>(rho) * static_cast<double>(m.face_area[out_f]) * un;
        check(std::abs(flux[out_f] - expected_out) <= tol, "Rhie-Chow linear pressure must cancel at outlet");

        // Verify symmetry boundary flux is identically zero.
        for (LocalIndex f = m.n_inner_faces; f < m.n_faces; ++f) {
            const auto k = static_cast<std::size_t>(f);
            const auto patch = m.face_patch[k];
            if ((!tilted_outlet && patch == 4) || (tilted_outlet && patch == 3))
                check(flux[k] == 0.0, "Symmetry patch must produce zero mass flux");
        }

        // Stationary cell (u = 0) with linear pressure under BackflowMode::Reject must clamp roundoff to 0.
        auto z_cells = zeros<Real>(n_cells, exec);
        auto mdot_zero = zeros<Real>(n_faces, exec);
        status.begin_async();
        inc::compute_rhie_chow_mass_flux_async(
            a.mesh.view(), a.geometry.view(), mgr, mdot_zero, z_cells, z_cells, z_cells, p,
            gr::cell_gradients(gpx, gpy, gpz), d, transport::UniformCoefficient<Real>{rho}, status);
        status.check();
        check(to_doubles(exec, mdot_zero)[out_f] == 0.0,
              "stationary outlet with linear pressure must zero cancellation noise without triggering Reject");
    };

    run_mesh(chain_4cell(), false);
    run_mesh(nonortho_three_cell(), true);

    // Explicit non-dyadic 1D stationary cell case reproducing FP64 negative cancellation noise (~-8.33e-17).
    {
        const auto fix = single_cell_box();
        Attached a(fix, exec);
        const Real rho = Real{1.0};
        const Real p0 = Real{0.1};
        const Vec gp{Real{0.3}, Real{0.0}, Real{0.0}};
        bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{rho}});
        mgr.set(0, bp::AdiabaticWall<Real>{});
        mgr.set(1, bp::PressureOutlet<Real>{eval_linear(p0, gp, GeometryReal{1.0}, GeometryReal{0.5}, GeometryReal{0.5}), {}});
        for (mesh::PatchId patch = 2; patch < 6; ++patch) mgr.set(patch, bp::AdiabaticWall<Real>{});
        mgr.finalize();

        auto p = upload<Real>({eval_linear(p0, gp, GeometryReal{0.5}, GeometryReal{0.5}, GeometryReal{0.5})}, exec);
        auto d = upload<Real>({Real{1.0}}, exec);
        auto z = zeros<Real>(1, exec);
        auto gx = upload<Real>({gp.x}, exec);
        auto mdot = zeros<Real>(static_cast<std::size_t>(fix.host.n_faces), exec);
        AllStatus status(exec);
        status.begin_async();
        inc::compute_rhie_chow_mass_flux_async(
            a.mesh.view(), a.geometry.view(), mgr, mdot, z, z, z, p,
            gr::cell_gradients(gx, z, z), d, transport::UniformCoefficient<Real>{rho}, status);
        status.check();
        check(to_doubles(exec, mdot)[1] == 0.0,
              "single-cell stationary linear pressure must zero negative roundoff noise under Reject");
    }

    // Equal pressure shift on outlet (p_o = p_out = 101325) must not clamp physical outflow (+0.02) to zero.
    for (const Real p_shift : {Real{0.0}, Real{101325.0}}) {
        const auto fix = single_cell_box();
        Attached a(fix, exec);
        const Real rho = Real{1.0};
        bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{rho}});
        mgr.set(0, bp::AdiabaticWall<Real>{});
        mgr.set(1, bp::PressureOutlet<Real>{p_shift, {}});
        for (mesh::PatchId patch = 2; patch < 6; ++patch) mgr.set(patch, bp::AdiabaticWall<Real>{});
        mgr.finalize();

        auto ux = upload<Real>({Real{0.02}}, exec);
        auto p = upload<Real>({p_shift}, exec);
        auto d = upload<Real>({Real{0.01}}, exec);
        auto z = zeros<Real>(1, exec);
        auto mdot = zeros<Real>(static_cast<std::size_t>(fix.host.n_faces), exec);
        AllStatus status(exec);
        status.begin_async();
        inc::compute_rhie_chow_mass_flux_async(
            a.mesh.view(), a.geometry.view(), mgr, mdot, ux, z, z, p,
            gr::cell_gradients(z, z, z), d, transport::UniformCoefficient<Real>{rho}, status);
        status.check();
        check(std::abs(to_doubles(exec, mdot)[1] - 0.02) <= scaled_tol(1.0e-12, 0.02),
              "uniform pressure shift must preserve physical outlet mass flux");
    }
}

/// @brief Compares startup and Rhie-Chow mass rates for the same variable face density.
/// @param exec Execution instance for the two independent flux paths.
void test_face_density(const Exec& exec) {
    const auto fix = chain_4cell();
    Attached a(fix, exec);
    bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{Real{1}}});
    mgr.set(0, bp::VelocityInlet<Real>{{Real{2}, Real{0}, Real{0}}, Real{300}});
    mgr.set(1, bp::PressureOutlet<Real>{Real{0}, {}});
    for (mesh::PatchId p = 2; p < 6; ++p) mgr.set(p, bp::AdiabaticWall<Real>{});
    mgr.finalize();
    const auto cells = upload<Real>({1, 3, 5, 7}, exec);
    const auto density = transport::InterpolatedCellCoefficient{cells, transport::ArithmeticCoefficient{}};
    const auto u = upload<Real>({2, 2, 2, 2}, exec);
    const auto z = zeros<Real>(4, exec);
    const auto n = static_cast<std::size_t>(fix.host.n_faces);
    auto startup = zeros<Real>(n, exec);
    auto predicted = zeros<Real>(n, exec);
    AllStatus status(exec);
    status.begin_async();
    inc::compute_interpolated_mass_flux_async(a.mesh.view(), a.geometry.view(), mgr, startup,
                                               u, z, z, density, status, Real{0});
    inc::compute_rhie_chow_mass_flux_async(a.mesh.view(), a.geometry.view(), mgr, predicted,
        u, z, z, z, gr::cell_gradients(z, z, z), u, density, status);
    (void)status.check();
    const auto first = to_doubles(exec, startup);
    const auto second = to_doubles(exec, predicted);
    for (std::size_t f = 0; f < n; ++f)
        test::near(first[f], second[f], scaled_tol(1e-13, 14), "inconsistent face density");
    test::near(first[0], 4.0, 0.0, "wrong density at interior face");
    test::near(first[3], -2.0, 0.0, "wrong inlet density");
    test::near(first[4], 14.0, 0.0, "wrong outlet density");
}

/// @brief Checks the frozen mass flux slopes by perturbing both sides of skewed faces.
/// @param exec Execution instance for the face evaluation and snapshots.
void test_rhie_chow_coefficients(const Exec& exec) {
    const auto fix = nonortho_three_cell();
    Attached a(fix, exec);
    const td::StencilData<Space> stencil(a.mesh.view(), {}, a.geometry.view());
    const auto count = static_cast<std::size_t>(fix.host.n_inner_faces);
    Kokkos::View<Real**, Space> errors("test/face_slopes", count, 8);
    ts::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    const auto flags = status.template device_flags<ts::DiagnosticGroup>(exec);
    using Range = Kokkos::RangePolicy<Exec, Kokkos::IndexType<LocalIndex>>;
    Kokkos::parallel_for("test/frozen_flux", Range(exec, 0, fix.host.n_inner_faces),
        KOKKOS_LAMBDA(LocalIndex face) {
            const auto metrics = stencil.template interior<Real, true>(face, Real{0});
            const auto relation = inc::rhie_chow_face(
                metrics, Real{2}, Real{0.25}, Vec{Real{1}, Real{-1}, Real{2}}, flags);
            const Vec u{Real{1}, Real{2}, Real{3}};
            const Real base = relation.mass_flux(u, Real{4}, Real{3});
            const auto w = metrics.context.owner_weight;
            const auto f = static_cast<std::size_t>(face);
            errors(f, 0) = relation.mass_flux(u, Real{5}, Real{3}) - base - relation.pressure_coefficient();
            errors(f, 1) = relation.mass_flux(u, Real{4}, Real{4}) - base + relation.pressure_coefficient();
            for (std::size_t j = 0; j < 3; ++j) {
                Vec step{};
                step[j] = Real{1};
                errors(f, 2 + j) = relation.mass_flux(u + step * w, Real{4}, Real{3}) - base
                                 - relation.owner_velocity_coefficient()[j];
                errors(f, 5 + j) = relation.mass_flux(u + step * (Real{1} - w), Real{4}, Real{3}) - base
                                 - relation.neighbour_velocity_coefficient()[j];
            }
        });
    (void)status.check();
    const auto result = host_snapshot(exec, errors);
    for (std::size_t f = 0; f < count; ++f)
        for (std::size_t c = 0; c < 8; ++c)
            check(std::abs(result(f, c)) <= scaled_tol(1e-13, 8), "inconsistent frozen mass flux coefficient");
}

/// @brief Verifies Rhie-Chow damps odd-even checkerboard pressure modes even when cell gradients vanish.
void test_rhie_chow_checkerboard_damping(const Exec& exec) {
    const auto fix = chain_4cell();
    Attached a(fix, exec);
    const auto& m = fix.host;
    const Real rho = Real{2.0};
    bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{rho}});
    mgr.set(0, bp::VelocityInlet<Real>{{Real{0}, Real{0}, Real{0}}, Real{300}});
    // Match cell 3's pressure (-1) so the outlet does not experience pressure-driven backflow under Reject.
    mgr.set(1, bp::PressureOutlet<Real>{Real{-1}, {}});
    for (mesh::PatchId p = 2; p < 6; ++p) mgr.set(p, bp::AdiabaticWall<Real>{});
    mgr.finalize();

    auto p = upload<Real>({Real{1}, Real{-1}, Real{1}, Real{-1}}, exec);
    auto d = upload<Real>({Real{0.5}, Real{0.5}, Real{0.5}, Real{0.5}}, exec);
    auto z = zeros<Real>(4, exec);
    auto mdot = zeros<Real>(static_cast<std::size_t>(m.n_faces), exec);

    AllStatus status(exec);
    status.begin_async();
    inc::compute_rhie_chow_mass_flux_async(
        a.mesh.view(), a.geometry.view(), mgr, mdot, z, z, z, p,
        gr::cell_gradients(z, z, z), d, transport::UniformCoefficient<Real>{rho}, status);
    status.check();

    const auto flux = to_doubles(exec, mdot);
    const double tol = scaled_tol(1.0e-13, 2.0);
    check(std::abs(flux[0] - 2.0) <= tol, "face 0 must carry +2*rho*d*A/h from +1 to -1");
    check(std::abs(flux[1] + 2.0) <= tol, "face 1 must carry -2*rho*d*A/h from +1 to -1");
    check(std::abs(flux[2] - 2.0) <= tol, "face 2 must carry +2*rho*d*A/h from +1 to -1");
}

/// @brief Verifies relaxation lag, BackwardEuler/BDF2 transient lag, and outlet backflow handling.
void test_rhie_chow_relaxation_transient_and_backflow(const Exec& exec) {
    const auto fix = chain_4cell();
    Attached a(fix, exec);
    const auto& m = fix.host;
    const std::size_t n_faces = static_cast<std::size_t>(m.n_faces);
    const Real rho = Real{2.0};
    bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{rho}});
    mgr.set(0, bp::VelocityInlet<Real>{{Real{1}, Real{0}, Real{0}}, Real{300}});
    bp::PressureOutlet<Real> outlet{Real{0}, {}};
    outlet.backflow.mode = bp::BackflowMode::DirectionTemperature;
    outlet.backflow.direction = Vec{Real{-1}, Real{0}, Real{0}};
    outlet.backflow.temperature = Real{300};
    mgr.set(1, outlet);
    for (mesh::PatchId p = 2; p < 6; ++p) mgr.set(p, bp::AdiabaticWall<Real>{});
    mgr.finalize();

    // Put negative x-velocity in cell 3 to exercise backflow branch on outlet face.
    auto ux = upload<Real>({Real{1}, Real{1}, Real{1}, Real{-0.75}}, exec);
    auto z = zeros<Real>(4, exec);
    auto p = zeros<Real>(4, exec);
    auto d = upload<Real>({Real{0.25}, Real{0.25}, Real{0.25}, Real{0.25}}, exec);
    auto m_prev = upload<Real>(std::vector<Real>(n_faces, Real{5.0}), exec);
    auto ux_prev = upload<Real>({Real{0.5}, Real{0.5}, Real{0.5}, Real{0.5}}, exec);
    auto m_old1 = upload<Real>(std::vector<Real>(n_faces, Real{7.0}), exec);
    auto ux_old1 = upload<Real>({Real{0.25}, Real{0.25}, Real{0.25}, Real{0.25}}, exec);
    auto m_old2 = upload<Real>(std::vector<Real>(n_faces, Real{3.0}), exec);
    auto ux_old2 = upload<Real>({Real{0.1}, Real{0.1}, Real{0.1}, Real{0.1}}, exec);
    auto m_base = zeros<Real>(n_faces, exec);
    auto m_relax = zeros<Real>(n_faces, exec);
    auto m_be = zeros<Real>(n_faces, exec);
    auto m_bdf2 = zeros<Real>(n_faces, exec);
    auto m_alpha1 = zeros<Real>(n_faces, exec);

    const Real alpha_u = Real{0.6};
    const Real dt = Real{0.5};
    const auto be = tm::BackwardEuler{}.coefficients(dt);
    const auto bdf2 = tm::Bdf2{}.coefficients(dt);
    const transport::UniformCoefficient<Real> rho_prov{rho};
    using Level = inc::TransientLevel<decltype(m_old1), decltype(ux_old1), decltype(z), decltype(z), decltype(rho_prov)>;

    AllStatus status(exec);
    status.begin_async();
    inc::compute_rhie_chow_mass_flux_async(
        a.mesh.view(), a.geometry.view(), mgr, m_base, ux, z, z, p,
        gr::cell_gradients(z, z, z), d, rho_prov, status);
    inc::compute_rhie_chow_mass_flux_async(
        a.mesh.view(), a.geometry.view(), mgr, m_alpha1, ux, z, z, p,
        gr::cell_gradients(z, z, z), d, rho_prov, status, Real{0},
        inc::relaxation_lag(Real{1}, m_prev, ux_prev, z, z));
    inc::compute_rhie_chow_mass_flux_async(
        a.mesh.view(), a.geometry.view(), mgr, m_relax, ux, z, z, p,
        gr::cell_gradients(z, z, z), d, rho_prov, status, Real{0},
        inc::relaxation_lag(alpha_u, m_prev, ux_prev, z, z));
    inc::compute_rhie_chow_mass_flux_async(
        a.mesh.view(), a.geometry.view(), mgr, m_be, ux, z, z, p,
        gr::cell_gradients(z, z, z), d, rho_prov, status, Real{0},
        inc::NoRelaxationLag{},
        inc::transient_lag(be, Kokkos::Array<Level, 1>{Level{m_old1, ux_old1, z, z, rho_prov}}));
    inc::compute_rhie_chow_mass_flux_async(
        a.mesh.view(), a.geometry.view(), mgr, m_bdf2, ux, z, z, p,
        gr::cell_gradients(z, z, z), d, rho_prov, status, Real{0},
        inc::relaxation_lag(alpha_u, m_prev, ux_prev, z, z),
        inc::transient_lag(bdf2, Kokkos::Array<Level, 2>{
            Level{m_old1, ux_old1, z, z, rho_prov},
            Level{m_old2, ux_old2, z, z, rho_prov}}));
    status.check();

    const auto f_base = to_doubles(exec, m_base);
    const auto f_alpha1 = to_doubles(exec, m_alpha1);
    const auto f_relax = to_doubles(exec, m_relax);
    const auto f_be = to_doubles(exec, m_be);
    const auto f_bdf2 = to_doubles(exec, m_bdf2);
    const double tol = scaled_tol(1.0e-12, 16.0);

    // Backflow at outlet face 4 preserves normal velocity u_n = -0.75.
    check(std::abs(f_base[4] - (-1.5)) <= tol, "outlet backflow must preserve rho*A*u_n");
    for (std::size_t f = 0; f < 3; ++f) {
        check(std::abs(f_alpha1[f] - f_base[f]) <= tol, "alpha_u == 1 must skip relaxation lag");
        const double lag_r = (1.0 - static_cast<double>(alpha_u)) * (5.0 - 2.0 * 1.0 * 0.5);
        const double lag_be = 2.0 * 0.25 * (1.0 / 0.5) * (7.0 - 2.0 * 1.0 * 0.25);
        const double lag_bdf2 = 2.0 * 0.25 *
            ((2.0 / 0.5) * (7.0 - 2.0 * 1.0 * 0.25) + (-0.5 / 0.5) * (3.0 - 2.0 * 1.0 * 0.1));
        check(std::abs(f_relax[f] - (f_base[f] + lag_r)) <= tol, "relaxation lag mismatch");
        check(std::abs(f_be[f] - (f_base[f] + lag_be)) <= tol, "BackwardEuler lag mismatch");
        check(std::abs(f_bdf2[f] - (f_base[f] + lag_r + lag_bdf2)) <= tol, "BDF2 + relaxation lag mismatch");
    }

    // Small-dt limit with BackwardEuler: when u* matches the dt -> 0 momentum limit
    // (1 - alpha_u)*u_prev + alpha_u*u_old1 and d_P = alpha_u / (w0 * rho),
    // m_f* reduces to (1 - alpha_u)*m_prev + alpha_u*m_old1.
    const Real small_dt = static_cast<Real>(std::is_same_v<Real, float> ? 1.0e-4f : 1.0e-8);
    const auto be_small = tm::BackwardEuler{}.coefficients(small_dt);
    const Real d_small_val = alpha_u / (be_small.weights[0] * rho);
    const Real u_lim_val = (Real{1} - alpha_u) * Real{0.5} + alpha_u * Real{0.25};
    auto ux_lim = upload<Real>({u_lim_val, u_lim_val, u_lim_val, u_lim_val}, exec);
    auto d_small = upload<Real>({d_small_val, d_small_val, d_small_val, d_small_val}, exec);
    auto m_lim = zeros<Real>(n_faces, exec);
    status.begin_async();
    inc::compute_rhie_chow_mass_flux_async(
        a.mesh.view(), a.geometry.view(), mgr, m_lim, ux_lim, z, z, p,
        gr::cell_gradients(z, z, z), d_small, rho_prov, status, Real{0},
        inc::relaxation_lag(alpha_u, m_prev, ux_prev, z, z),
        inc::transient_lag(be_small, Kokkos::Array<Level, 1>{Level{m_old1, ux_old1, z, z, rho_prov}}));
    status.check();
    const auto f_lim = to_doubles(exec, m_lim);
    const double expected_lim = (1.0 - static_cast<double>(alpha_u)) * 5.0 + static_cast<double>(alpha_u) * 7.0;
    check(std::abs(f_lim[0] - expected_lim) <= scaled_tol(1.0e-12, 10.0), "small-dt transient limit mismatch");

    // Outward owner velocity (u_n = +1) reversed by Rhie-Chow (m_out = -3) succeeds under DirectionTemperature.
    bp::Manager<Model, Exec, Real> mgr_rev(a.layout, Model{{Real{1}}});
    mgr_rev.set(0, bp::VelocityInlet<Real>{{Real{1}, Real{0}, Real{0}}, Real{300}});
    outlet.pressure = Real{2.0};
    mgr_rev.set(1, outlet);
    for (mesh::PatchId patch = 2; patch < 6; ++patch) mgr_rev.set(patch, bp::AdiabaticWall<Real>{});
    mgr_rev.finalize();
    auto ux_out = upload<Real>({Real{1}, Real{1}, Real{1}, Real{1}}, exec);
    auto d_one = upload<Real>({Real{1}, Real{1}, Real{1}, Real{1}}, exec);
    auto m_rev = zeros<Real>(n_faces, exec);
    status.begin_async();
    inc::compute_rhie_chow_mass_flux_async(
        a.mesh.view(), a.geometry.view(), mgr_rev, m_rev, ux_out, z, z, p,
        gr::cell_gradients(z, z, z), d_one, transport::UniformCoefficient<Real>{Real{1}}, status);
    status.check();
    // Cell 3 centroid x=3.5, outlet face x=4.0 -> h=0.5, a_b=1/0.5=2, m_out = 1 + 2*(0 - 2) = -3.
    check(std::abs(to_doubles(exec, m_rev)[4] - (-3.0)) <= tol,
          "DirectionTemperature outlet must accept pressure-reversed negative flux");
}

/// @brief Verifies continuity source gather with and without a nonzero `d(rho)/dt` provider.
void test_continuity_source(const Exec& exec) {
    const auto fix = nonortho_three_cell();
    Attached a(fix, exec);
    const auto& m = fix.host;
    const std::vector<Real> flux_host{Real{1.2}, Real{-0.4}, Real{-2.0}, Real{0.5}, Real{0.0}, Real{0.0}, Real{1.1}};
    const std::vector<double> flux_d(flux_host.begin(), flux_host.end());
    const std::vector<double> drho_d{0.3, -0.2, 0.5};
    auto flux = upload(flux_host, exec);
    auto drho = upload<Real>({Real{0.3}, Real{-0.2}, Real{0.5}}, exec);
    auto rhs_const = zeros<Real>(3, exec);
    auto rhs_var = zeros<Real>(3, exec);

    AllStatus status(exec);
    status.begin_async();
    inc::add_continuity_source_async(a.mesh.view(), a.connectivity.view(), rhs_const, flux, status);
    inc::add_continuity_source_async(a.mesh.view(), a.connectivity.view(), rhs_var, flux, status,
        ViewCellProvider<decltype(drho)>{drho});
    status.check();

    const auto r_const = to_doubles(exec, rhs_const);
    const auto r_var = to_doubles(exec, rhs_var);
    const auto expected_const = cell_continuity_residuals(m, flux_d);
    const auto expected_var = cell_continuity_residuals(m, flux_d, drho_d);
    const double tol = scaled_tol(1.0e-13, 4.0);
    for (std::size_t i = 0; i < 3; ++i) {
        check(std::abs(r_const[i] + expected_const[i]) <= tol, "constant-density continuity RHS mismatch");
        check(std::abs(r_var[i] + expected_var[i]) <= tol, "variable-density continuity RHS mismatch");
    }
}

/// @brief Verifies a scalar-only batch adds integrated fluxes to a single strided equation.
/// @param exec Execution instance shared with the residual kernel.
void test_flux_residual(const Exec& exec) {
    const auto fix = nonortho_three_cell();
    Attached a(fix, exec);
    const std::vector<double> q{1, -2, 3, -4, 5, -6, 7};
    const std::vector<double> rates{2, -1, 3};
    const auto expected = cell_continuity_residuals(fix.host, q, rates);
    auto flux = upload<Real>({1, -2, 3, -4, 5, -6, 7}, exec);
    auto rate = upload<Real>({2, -1, 3}, exec);
    Kokkos::View<Real**, Kokkos::LayoutRight, Space> rhs("test/strided_rhs", 3, 4);
    Kokkos::deep_copy(exec, rhs, Real{9});
    const auto slice = Kokkos::subview(rhs, Kokkos::ALL(), 2);
    const auto flux_only = Kokkos::subview(rhs, Kokkos::ALL(), 0);
    const auto divergence = cell_continuity_residuals(fix.host, q);
    mesh::device::MeshStorage<Exec> topology(fix.host, {mesh::device::MeshData::FaceCells}, exec);
    ts::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    transport::balance::add_flux_residual_async(a.mesh.view(), a.connectivity.view(), slice, flux, status, rate);
    transport::balance::add_flux_residual_async(topology.view(), a.connectivity.view(), flux_only, flux, status);
    (void)status.check();
    const auto out = host_snapshot(exec, rhs);
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t c = 0; c < 4; ++c) {
            const double value = c == 0 ? 9.0 - divergence[i] : (c == 2 ? 9.0 - expected[i] : 9.0);
            test::near(static_cast<double>(out(i, c)), value, scaled_tol(1e-13, 15), "flux residual slice");
        }
}

/// @brief Requires the Poisson operator to check nested d_P storage before any device read.
/// @param exec Execution instance used for the operator and batch.
void reject_short_pressure_diffusivity(const Exec& exec) {
    const auto fix = chain_4cell();
    Attached a(fix, exec);
    td::DiffusionOperator<Exec, Real> diffusion(td::DiffusionPlan<Exec, Real>(
        a.mesh.view(), a.connectivity.view(), a.geometry.view(), mpi::CommView::world(), exec));
    const auto gamma = inc::pressure_diffusivity(transport::UniformCoefficient<Real>{Real{1}}, zeros<Real>(3, exec));
    auto input = zeros<Real>(4, exec);
    auto output = zeros<Real>(4, exec);
    ts::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    diffusion.add_inner_residual_async(input, output, status, {}, transport::IsotropicDiffusion{gamma});
    (void)status.check();
}

/// @brief Verifies exact discrete continuity with frozen nonorthogonal `c_f^{(k)}`, boundary fill, and u/p updates.
void test_discrete_continuity_nonorthogonal(const Exec& exec) {
    const auto run_case = [&](bool pure_neumann, bool in_place) {
        const auto fix = nonortho_three_cell();
        Attached a(fix, exec);
        const auto& m = fix.host;
        const std::size_t n = static_cast<std::size_t>(m.n_own);
        const std::size_t n_faces = static_cast<std::size_t>(m.n_faces);

        const Real rho = Real{1.75};
        bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{rho}});
        mgr.set(0, bp::VelocityInlet<Real>{{Real{1}, Real{0}, Real{0}}, Real{300}});
        mgr.set(1, bp::AdiabaticWall<Real>{});
        mgr.set(2, bp::SlipWall<Real>{});
        mgr.set(3, bp::Symmetry{});
        if (pure_neumann) mgr.set(4, bp::VelocityInlet<Real>{{Real{0}, Real{0}, Real{0}}, Real{300}});
        else mgr.set(4, bp::PressureOutlet<Real>{Real{2.5}, {}});
        mgr.finalize();

        const auto p_bc = inc::pressure_correction_boundary_view(mgr);
        td::DiffusionOperator<Exec, Real> diff(
            td::DiffusionPlan<Exec, Real>(a.mesh.view(), a.connectivity.view(), a.geometry.view(),
                                          mpi::CommView{MPI_COMM_WORLD}, exec, {false, 0.0}));
        auto d_p = upload<Real>({Real{0.4}, Real{0.25}, Real{0.6}}, exec);
        const auto gamma = inc::pressure_diffusivity(transport::UniformCoefficient<Real>{rho}, d_p);
        const auto law = transport::IsotropicDiffusion{gamma};

        // Nonzero frozen gradient simulating pass k of a nonorthogonal corrector loop.
        auto fgx = upload<Real>({Real{1.3}, Real{-0.7}, Real{0.9}}, exec);
        auto fgy = upload<Real>({Real{-2.1}, Real{1.4}, Real{-0.5}}, exec);
        auto fgz = upload<Real>({Real{0.6}, Real{-0.3}, Real{1.2}}, exec);
        const auto frozen_corr = gr::GradientCorrection{gr::cell_gradients(fgx, fgy, fgz)};

        // Balance boundary fluxes for pure Neumann while keeping nonzero internal fluxes.
        std::vector<Real> m_star_host{Real{1.1}, Real{-0.45}, Real{-2.0}, Real{0.6}, Real{0.4}, Real{0.0}, Real{1.0}};
        auto m_star = upload(m_star_host, exec);

        DenseSystemView<Real> sys{zeros<Real>(n * n, exec), zeros<Real>(n, exec), make_dense_entry_map(m, exec)};
        AllStatus status(exec);
        status.begin_async();
        diff.add_system_async(sys, p_bc, status, law, frozen_corr);
        inc::add_continuity_source_async(a.mesh.view(), a.connectivity.view(), sys.rhs, m_star, status);
        const auto report = status.check();

        const bool local_anchor = ts::has_local_diffusion_anchor(report);
        check(local_anchor == !pure_neumann, "anchor flag mismatch");
        const auto compat = inc::check_pressure_compatibility(
            mpi::CommView{MPI_COMM_WORLD}, exec, a.mesh.view(), sys.rhs, m_star, local_anchor);
        check(compat.anchored == !pure_neumann && compat.compatible, "expected compatible system");

        if (pure_neumann) {
            auto sel = inc::select_pressure_pin(mpi::CommView{MPI_COMM_WORLD}, m.n_own);
            auto mask = inc::build_pin_mask_from_gids(
                mpi::CommView{MPI_COMM_WORLD}, m.n_own,
                std::span<const GlobalIndex>{m.cell_gid}, exec, sel);
            status.begin_async();
            inc::pin_pressure_system_async(a.mesh.view(), sys, mask, status);
            status.check();

            const auto mat_pinned = to_doubles(exec, sys.values);
            check(is_spd(n, mat_pinned), "pinned pure-Neumann matrix must be SPD");
            check(mat_pinned[0] > 0.0, "pinned diagonal must remain strictly positive");
            for (std::size_t j = 1; j < n; ++j) {
                check(mat_pinned[j] == 0.0 && mat_pinned[j * n] == 0.0,
                      "pinned row and column off-diagonals must be zero");
            }
            check(to_doubles(exec, sys.rhs)[0] == 0.0, "pinned RHS entry must be zero");
        }

        const auto sol_d = solve_dense(n, to_doubles(exec, sys.values), to_doubles(exec, sys.rhs));
        std::vector<Real> p_prime_ext_host(p_bc.required_field_size(), Real{0});
        for (std::size_t i = 0; i < n; ++i) p_prime_ext_host[i] = static_cast<Real>(sol_d[i]);
        auto p_prime_ext = upload(p_prime_ext_host, exec);

        // Fresh status batch before flux correction so HasAnchor from Poisson stays isolated.
        auto m_corr = in_place ? m_star : zeros<Real>(n_faces, exec);
        status.begin_async();
        inc::correct_face_fluxes_async(
            a.mesh.view(), a.geometry.view(), p_bc, m_star, m_corr, p_prime_ext, gamma, status, frozen_corr);
        inc::fill_pressure_boundary_async(p_bc, p_prime_ext, status, frozen_corr);
        status.check();

        const auto div = cell_continuity_residuals(m, to_doubles(exec, m_corr));
        const double tol = scaled_tol(1.0e-12, 10.0, 2048.0);
        for (std::size_t i = 0; i < n; ++i) {
            check(std::abs(div[i]) <= tol, "discrete continuity must hold cell-by-cell with frozen c_f^(k)");
        }

        // Verify boundary slots filled cleanly (outlet = 0, Neumann = p'_O + dot(frozen_grad, t)).
        const auto pp = to_doubles(exec, p_prime_ext);
        const auto h_fgx = to_doubles(exec, fgx);
        const auto h_fgy = to_doubles(exec, fgy);
        const auto h_fgz = to_doubles(exec, fgz);
        for (LocalIndex f = m.n_inner_faces; f < m.n_faces; ++f) {
            const auto k = static_cast<std::size_t>(f);
            const auto o = static_cast<std::size_t>(m.face_owner[k]);
            const auto ext_idx = static_cast<std::size_t>(m.n_cells + (f - m.n_inner_faces));
            if (!pure_neumann && m.face_patch[k] == 4) {
                check(std::abs(pp[ext_idx]) <= tol, "outlet p' boundary slot must be 0");
            } else {
                const double dx = static_cast<double>(m.face_centroid_x[k] - m.cell_centroid_x[o]);
                const double dy = static_cast<double>(m.face_centroid_y[k] - m.cell_centroid_y[o]);
                const double dz = static_cast<double>(m.face_centroid_z[k] - m.cell_centroid_z[o]);
                const double nx = static_cast<double>(m.face_normal_x[k]);
                const double ny = static_cast<double>(m.face_normal_y[k]);
                const double nz = static_cast<double>(m.face_normal_z[k]);
                const double dn = dx * nx + dy * ny + dz * nz;
                const double g_dot_t = h_fgx[o] * (dx - dn * nx) +
                                       h_fgy[o] * (dy - dn * ny) +
                                       h_fgz[o] * (dz - dn * nz);
                check(std::abs(pp[ext_idx] - (pp[o] + g_dot_t)) <= tol,
                      "Neumann p' boundary slot must include tangential correction");
            }
        }

        // Confirm velocity and pressure updates leave trailing ghost slots untouched.
        auto ux = upload<Real>({Real{1}, Real{2}, Real{3}, Real{99}}, exec);
        auto uy = upload<Real>({Real{-1}, Real{-2}, Real{-3}, Real{88}}, exec);
        auto uz = upload<Real>({Real{0.5}, Real{1.5}, Real{2.5}, Real{77}}, exec);
        auto p = upload<Real>({Real{10}, Real{20}, Real{30}, Real{66}}, exec);
        const Real alpha_p = Real{0.3};
        status.begin_async();
        inc::apply_velocity_correction_async(m.n_own, ux, uy, uz, d_p, gr::cell_gradients(fgx, fgy, fgz), status);
        inc::apply_pressure_correction_async(m.n_own, p, p_prime_ext, alpha_p, status);
        status.check();

        const auto ux_s = to_doubles(exec, ux), uy_s = to_doubles(exec, uy), uz_s = to_doubles(exec, uz), p_s = to_doubles(exec, p);
        const auto d_s = to_doubles(exec, d_p), gx_s = to_doubles(exec, fgx), gy_s = to_doubles(exec, fgy), gz_s = to_doubles(exec, fgz);
        for (std::size_t i = 0; i < n; ++i) {
            const double idx = static_cast<double>(i);
            check(std::abs(ux_s[i] - ((idx + 1.0) - d_s[i] * gx_s[i])) <= tol, "u_x update mismatch");
            check(std::abs(uy_s[i] - (-(idx + 1.0) - d_s[i] * gy_s[i])) <= tol, "u_y update mismatch");
            check(std::abs(uz_s[i] - ((idx + 0.5) - d_s[i] * gz_s[i])) <= tol, "u_z update mismatch");
            check(std::abs(p_s[i] - (10.0 * (idx + 1.0) + static_cast<double>(alpha_p) * sol_d[i])) <= tol,
                  "p update mismatch");
        }
        check(ux_s[3] == 99.0 && uy_s[3] == 88.0 && uz_s[3] == 77.0 && p_s[3] == 66.0,
              "ghost slots must remain untouched");
    };

    run_case(false, false);
    run_case(true, false);
    run_case(true, true);
}

/// @brief Verifies pure-Neumann compatibility detection, tiny-scale sensitivity, and single-cell pinning.
void test_pressure_pin_and_compatibility(const Exec& exec) {
    // 1. Single-cell closed box (`n_inner_faces == 0`) assembled through DiffusionOperator (`0 * p' = 0`).
    {
        const auto fix = single_cell_box();
        Attached a(fix, exec);
        const auto& m = fix.host;
        bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{Real{1}}});
        for (mesh::PatchId patch = 0; patch < 6; ++patch) mgr.set(patch, bp::AdiabaticWall<Real>{});
        mgr.finalize();
        const auto p_bc = inc::pressure_correction_boundary_view(mgr);
        td::DiffusionOperator<Exec, Real> diff(
            td::DiffusionPlan<Exec, Real>(a.mesh.view(), a.connectivity.view(), a.geometry.view(),
                                          mpi::CommView{MPI_COMM_WORLD}, exec, {false, 0.0}));
        auto d_p = upload<Real>({Real{1}}, exec);
        const auto gamma = inc::pressure_diffusivity(transport::UniformCoefficient<Real>{Real{1}}, d_p);
        auto m_zero = zeros<Real>(static_cast<std::size_t>(m.n_faces), exec);
        DenseSystemView<Real> sys{zeros<Real>(1, exec), zeros<Real>(1, exec), make_dense_entry_map(m, exec)};

        AllStatus status(exec);
        status.begin_async();
        diff.add_system_async(sys, p_bc, status, transport::IsotropicDiffusion{gamma});
        inc::add_continuity_source_async(a.mesh.view(), a.connectivity.view(), sys.rhs, m_zero, status);
        const auto report = status.check();
        const bool local_anchor = ts::has_local_diffusion_anchor(report);
        check(!local_anchor, "single-cell closed box must be unanchored");
        check(to_doubles(exec, sys.values)[0] == 0.0 && to_doubles(exec, sys.rhs)[0] == 0.0,
              "DiffusionOperator must assemble 0 * p' = 0 on a closed single-cell mesh");

        const auto compat = inc::check_pressure_compatibility(
            mpi::CommView{MPI_COMM_WORLD}, exec, a.mesh.view(), sys.rhs, m_zero, local_anchor);
        check(!compat.anchored && compat.compatible, "0 * p' = 0 must be compatible");

        auto sel = inc::select_pressure_pin(mpi::CommView{MPI_COMM_WORLD}, m.n_own);
        auto mask = inc::build_pin_mask_from_gids(
            mpi::CommView{MPI_COMM_WORLD}, m.n_own,
            std::span<const GlobalIndex>{m.cell_gid}, exec, sel);
        check(sel.global_cell == 42, "selected global cell ID mismatch");
        status.begin_async();
        inc::pin_pressure_system_async(a.mesh.view(), sys, mask, status);
        status.check();
        check(is_spd(1, to_doubles(exec, sys.values)) &&
                  to_doubles(exec, sys.values)[0] == 1.0 &&
                  to_doubles(exec, sys.rhs)[0] == 0.0,
              "single-cell zero-diagonal pin must produce 1 * p' = 0");

        // Positive diagonal on an isolated cell is still preserved.
        DenseSystemView<Real> pos_sys{upload<Real>({Real{4.5}}, exec), upload<Real>({Real{0}}, exec),
                                      make_dense_entry_map(m, exec)};
        status.begin_async();
        inc::pin_pressure_system_async(a.mesh.view(), pos_sys, mask, status);
        status.check();
        check(to_doubles(exec, pos_sys.values)[0] == 4.5 && to_doubles(exec, pos_sys.rhs)[0] == 0.0,
              "single-cell pin must preserve an existing positive diagonal");
    }

    // 1b. Two cells sharing two parallel inner faces mapped to the same CSR off-diagonal slots.
    {
        Fixture multi;
        auto& m = multi.host;
        m.rank = 0;
        m.nprocs = 1;
        m.n_own = 2;
        m.n_cells = 2;
        m.n_cells_g = 2;
        m.faces_grouped = true;
        m.cell_gid = {100, 101};
        m.cell_donor = {-1, -1};
        m.cell_centroid_x = {GeometryReal{0.5}, GeometryReal{1.5}};
        m.cell_centroid_y = {GeometryReal{0.5}, GeometryReal{0.5}};
        m.cell_centroid_z = {GeometryReal{0.5}, GeometryReal{0.5}};
        m.cell_volume = {GeometryReal{1}, GeometryReal{1}};
        add_mesh_face(multi, 0, 1, GeometryReal{1}, GeometryReal{0.25}, GeometryReal{0.5},
                      GeometryReal{1}, GeometryReal{0}, GeometryReal{0}, GeometryReal{0.5}, -1);
        add_mesh_face(multi, 0, 1, GeometryReal{1}, GeometryReal{0.75}, GeometryReal{0.5},
                      GeometryReal{1}, GeometryReal{0}, GeometryReal{0}, GeometryReal{0.5}, -1);
        m.n_internal_faces = 2;
        m.n_inner_faces = 2;
        finish_fixture(multi);

        Attached a(multi, exec);
        // Slots: 0 = A(0,0), 1 = A(0,1) shared by both faces, 2 = A(1,0) shared by both faces, 3 = A(1,1).
        DenseEntryMap shared_entries{
            upload<std::size_t>({1, 1}, exec),
            upload<std::size_t>({2, 2}, exec),
            upload<std::size_t>({0, 3}, exec)};
        DenseSystemView<Real> sys{
            upload<Real>({Real{2}, Real{-2}, Real{-2}, Real{2}}, exec),
            upload<Real>({Real{0.5}, Real{-0.5}}, exec),
            shared_entries};
        auto sel = inc::select_pressure_pin(mpi::CommView{MPI_COMM_WORLD}, m.n_own);
        auto mask = inc::build_pin_mask_from_gids(
            mpi::CommView{MPI_COMM_WORLD}, m.n_own,
            std::span<const GlobalIndex>{m.cell_gid}, exec, sel);
        AllStatus status(exec);
        status.begin_async();
        inc::pin_pressure_system_async(a.mesh.view(), sys, mask, status);
        status.check();
        const auto vals = to_doubles(exec, sys.values);
        const auto rhs = to_doubles(exec, sys.rhs);
        check(is_spd(2, vals) && vals[0] == 2.0 && vals[1] == 0.0 && vals[2] == 0.0 && vals[3] == 2.0 && rhs[0] == 0.0,
              "multi-face shared CSR slots must be symmetrically zeroed");
    }

    // 2. Incompatible pure-Neumann RHS via boundary leak and via nonzero d(rho)/dt.
    {
        const auto fix = nonortho_three_cell();
        Attached a(fix, exec);
        auto flux = upload<Real>({Real{0}, Real{0}, Real{-1.0}, Real{0}, Real{0}, Real{0}, Real{1.2}}, exec);
        auto rhs = zeros<Real>(3, exec);
        AllStatus status(exec);
        status.begin_async();
        inc::add_continuity_source_async(a.mesh.view(), a.connectivity.view(), rhs, flux, status);
        status.check();

        inc::CompatibilityOptions opts;
        opts.fail_on_incompatible = false;
        const auto report = inc::check_pressure_compatibility(
            mpi::CommView{MPI_COMM_WORLD}, exec, a.mesh.view(), rhs, flux, false, opts);
        check(!report.anchored && !report.compatible, "unbalanced boundary flux must be incompatible");
        const double tol = scaled_tol(1.0e-12, 2.5);
        check(std::abs(static_cast<double>(report.imbalance) - (-0.2)) <= tol, "imbalance report mismatch");
        check(std::abs(static_cast<double>(report.boundary_flux) - 0.2) <= tol, "boundary flux sum mismatch");

        // Anchored call ignores RHS sum.
        const auto anchored = inc::check_pressure_compatibility(
            mpi::CommView{MPI_COMM_WORLD}, exec, a.mesh.view(), rhs, flux, true, opts);
        check(anchored.anchored && anchored.compatible, "anchored system must skip compatibility failure");

        // Tiny-scale incompatibility must not be masked by a hardcoded floor of 1.
        auto tiny_flux = upload<Real>({Real{0}, Real{0}, Real{-1.0e-8}, Real{0}, Real{0}, Real{0}, Real{1.1e-8}}, exec);
        auto tiny_rhs = zeros<Real>(3, exec);
        status.begin_async();
        inc::add_continuity_source_async(a.mesh.view(), a.connectivity.view(), tiny_rhs, tiny_flux, status);
        status.check();
        const auto tiny_report = inc::check_pressure_compatibility(
            mpi::CommView{MPI_COMM_WORLD}, exec, a.mesh.view(), tiny_rhs, tiny_flux, false, opts);
        check(!tiny_report.compatible, "tiny-scale incompatibility must be detected");

        // Balanced boundary fluxes with nonzero d(rho)/dt must be flagged incompatible.
        auto bal_flux = upload<Real>({Real{0}, Real{0}, Real{-1.0}, Real{0}, Real{0}, Real{0}, Real{1.0}}, exec);
        auto drho_rhs = zeros<Real>(3, exec);
        status.begin_async();
        inc::add_continuity_source_async(a.mesh.view(), a.connectivity.view(), drho_rhs, bal_flux, status,
            SingleCellRateProvider{1, Real{0.5}});
        status.check();
        const auto drho_report = inc::check_pressure_compatibility(
            mpi::CommView{MPI_COMM_WORLD}, exec, a.mesh.view(), drho_rhs, bal_flux, false, opts);
        check(!drho_report.compatible, "nonzero int d(rho)/dt dV must break pure-Neumann compatibility");
    }
}

/// @brief Exercises mixed `float` stored fields with `ComputeReal` arithmetic and `SolverReal` systems.
void test_mixed_conversions(const Exec& exec) {
    const auto fix = nonortho_three_cell();
    Attached a(fix, exec);
    const auto& m = fix.host;
    const std::size_t n = static_cast<std::size_t>(m.n_own);
    const std::size_t n_faces = static_cast<std::size_t>(m.n_faces);

    bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{Real{1.5}}});
    mgr.set(0, bp::VelocityInlet<Real>{{Real{1}, Real{0}, Real{0}}, Real{300}});
    mgr.set(1, bp::AdiabaticWall<Real>{});
    mgr.set(2, bp::SlipWall<Real>{});
    mgr.set(3, bp::Symmetry{});
    mgr.set(4, bp::PressureOutlet<Real>{Real{2.0}, {}});
    mgr.finalize();

    auto p_f = upload<float>({1.0f, 1.5f, 2.0f}, exec);
    auto d_f = upload<float>({0.4f, 0.3f, 0.5f}, exec);
    auto ux_f = upload<float>({1.0f, 0.8f, 0.9f}, exec);
    auto uy_f = upload<float>({0.1f, -0.2f, 0.05f}, exec);
    auto uz_f = upload<float>({0.0f, 0.1f, -0.1f}, exec);
    auto gx_f = upload<float>({0.5f, 0.5f, 0.5f}, exec);
    auto gy_f = upload<float>({-0.25f, -0.25f, -0.25f}, exec);
    auto gz_f = upload<float>({0.1f, 0.1f, 0.1f}, exec);
    auto mdot_f = zeros<float>(n_faces, exec);

    AllStatus status(exec);
    status.begin_async();
    inc::compute_rhie_chow_mass_flux_async<Real>(
        a.mesh.view(), a.geometry.view(), mgr, mdot_f, ux_f, uy_f, uz_f, p_f,
        gr::cell_gradients(gx_f, gy_f, gz_f), d_f, transport::UniformCoefficient<float>{1.5f}, status);
    status.check();

    const auto p_bc = inc::pressure_correction_boundary_view(mgr);
    td::DiffusionOperator<Exec, Real> diff(
        td::DiffusionPlan<Exec, Real>(a.mesh.view(), a.connectivity.view(), a.geometry.view(),
                                      mpi::CommView{MPI_COMM_WORLD}, exec, {false, 0.0}));
    const auto gamma = inc::pressure_diffusivity(transport::UniformCoefficient<float>{1.5f}, d_f);
    DenseSystemView<SolverReal> sys{zeros<SolverReal>(n * n, exec), zeros<SolverReal>(n, exec),
                                    make_dense_entry_map(m, exec)};
    const auto frozen_corr = gr::GradientCorrection{gr::cell_gradients(gx_f, gy_f, gz_f)};

    status.begin_async();
    diff.add_system_async(sys, p_bc, status, transport::IsotropicDiffusion{gamma}, frozen_corr);
    inc::add_continuity_source_async<Real>(a.mesh.view(), a.connectivity.view(), sys.rhs, mdot_f, status);
    status.check();

    const auto sol = solve_dense(n, to_doubles(exec, sys.values), to_doubles(exec, sys.rhs));
    auto pp_f = zeros<float>(p_bc.required_field_size(), exec);
    {
        auto h = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, pp_f);
        Kokkos::deep_copy(h, 0.0f);
        for (std::size_t i = 0; i < n; ++i) h(i) = static_cast<float>(sol[i]);
        Kokkos::deep_copy(exec, pp_f, h);
        exec.fence("upload mixed p'");
    }
    auto m_corr_f = zeros<float>(n_faces, exec);
    status.begin_async();
    inc::correct_face_fluxes_async<Real>(
        a.mesh.view(), a.geometry.view(), p_bc, mdot_f, m_corr_f, pp_f, gamma, status, frozen_corr);
    inc::fill_pressure_boundary_async(p_bc, pp_f, status, frozen_corr);
    inc::apply_velocity_correction_async<Real>(m.n_own, ux_f, uy_f, uz_f, d_f,
                                               gr::cell_gradients(gx_f, gy_f, gz_f), status);
    inc::apply_pressure_correction_async<Real>(m.n_own, p_f, pp_f, Real{0.5}, status);
    status.check();

    const auto div = cell_continuity_residuals(m, to_doubles(exec, m_corr_f));
    const double tol = scaled_tol<float, SolverReal>(1.0e-5, 10.0, 512.0);
    for (std::size_t i = 0; i < n; ++i)
        check(std::abs(div[i]) <= tol, "mixed float/ComputeReal continuity mismatch");
}

/// @brief Builds a distributed 1D chain with 2 skewed cells per rank (`2 * nprocs` cells total).
Fixture distributed_chain(int rank, int nprocs) {
    Fixture f;
    auto& m = f.host;
    m.rank = rank;
    m.nprocs = nprocs;
    const LocalIndex g_base = static_cast<LocalIndex>(rank * 2);
    const bool has_left = rank > 0;
    const bool has_right = rank + 1 < nprocs;
    m.n_own = 2;
    m.n_cells = 2 + (has_left ? 1 : 0) + (has_right ? 1 : 0);
    m.n_cells_g = static_cast<std::uint64_t>(2 * nprocs);
    m.faces_grouped = true;
    m.patches.resize(6);
    const char* names[6]{"inlet", "outlet", "ym", "yp", "zm", "zp"};
    for (std::size_t p = 0; p < 6; ++p) m.patches[p].name = names[p];

    const auto push_cell = [&](LocalIndex g, int donor) {
        const GeometryReal gx = static_cast<GeometryReal>(g) + GeometryReal{0.5};
        const GeometryReal gy = GeometryReal{0.5} + GeometryReal{0.15} * static_cast<GeometryReal>(g % 2);
        const GeometryReal gz = GeometryReal{0.5} + GeometryReal{0.05} * static_cast<GeometryReal>(g % 3);
        m.cell_gid.push_back(static_cast<GlobalIndex>(g));
        m.cell_donor.push_back(donor);
        m.cell_centroid_x.push_back(gx);
        m.cell_centroid_y.push_back(gy);
        m.cell_centroid_z.push_back(gz);
        m.cell_volume.push_back(GeometryReal{1.0});
    };

    push_cell(g_base, -1);
    push_cell(g_base + 1, -1);
    LocalIndex left_ghost = -1, right_ghost = -1;
    if (has_left) {
        left_ghost = static_cast<LocalIndex>(m.cell_gid.size());
        push_cell(g_base - 1, rank - 1);
    }
    if (has_right) {
        right_ghost = static_cast<LocalIndex>(m.cell_gid.size());
        push_cell(g_base + 2, rank + 1);
    }

    // Internal face between owned cells 0 and 1.
    add_mesh_face(f, 0, 1, static_cast<GeometryReal>(g_base + 1), GeometryReal{0.58}, GeometryReal{0.52},
                  GeometryReal{1}, GeometryReal{0}, GeometryReal{0}, GeometryReal{1}, -1);
    m.n_internal_faces = 1;

    // Interface faces in sorted peer rank order matching halo::Exchange.
    m.send_offsets = {0};
    m.recv_offsets = {0};
    if (has_left) {
        add_mesh_face(f, 0, left_ghost, static_cast<GeometryReal>(g_base), GeometryReal{0.55}, GeometryReal{0.51},
                      GeometryReal{-1}, GeometryReal{0}, GeometryReal{0}, GeometryReal{1}, -1);
        m.nb_ranks.push_back(rank - 1);
        m.send_owned_local.push_back(0);
        m.recv_ghost_local.push_back(left_ghost);
        m.send_offsets.push_back(m.send_owned_local.size());
        m.recv_offsets.push_back(m.recv_ghost_local.size());
    }
    if (has_right) {
        add_mesh_face(f, 1, right_ghost, static_cast<GeometryReal>(g_base + 2), GeometryReal{0.55}, GeometryReal{0.51},
                      GeometryReal{1}, GeometryReal{0}, GeometryReal{0}, GeometryReal{1}, -1);
        m.nb_ranks.push_back(rank + 1);
        m.send_owned_local.push_back(1);
        m.recv_ghost_local.push_back(right_ghost);
        m.send_offsets.push_back(m.send_owned_local.size());
        m.recv_offsets.push_back(m.recv_ghost_local.size());
    }
    m.n_inner_faces = static_cast<LocalIndex>(m.face_owner.size());

    // Boundary faces grouped by patch ID.
    if (!has_left)
        add_mesh_face(f, 0, -1, GeometryReal{0}, GeometryReal{0.5}, GeometryReal{0.5}, -1, 0, 0, 1, 0);
    if (!has_right)
        add_mesh_face(f, 1, -1, static_cast<GeometryReal>(2 * nprocs), GeometryReal{0.5}, GeometryReal{0.5}, 1, 0, 0, 1, 1);
    for (LocalIndex c = 0; c < 2; ++c)
        add_mesh_face(f, c, -1, static_cast<GeometryReal>(g_base + c) + GeometryReal{0.5}, 0, GeometryReal{0.5}, 0, -1, 0, 1, 2);
    for (LocalIndex c = 0; c < 2; ++c)
        add_mesh_face(f, c, -1, static_cast<GeometryReal>(g_base + c) + GeometryReal{0.5}, 1, GeometryReal{0.5}, 0, 1, 0, 1, 3);
    for (LocalIndex c = 0; c < 2; ++c)
        add_mesh_face(f, c, -1, static_cast<GeometryReal>(g_base + c) + GeometryReal{0.5}, GeometryReal{0.5}, 0, 0, 0, -1, 1, 4);
    for (LocalIndex c = 0; c < 2; ++c)
        add_mesh_face(f, c, -1, static_cast<GeometryReal>(g_base + c) + GeometryReal{0.5}, GeometryReal{0.5}, 1, 0, 0, 1, 1, 5);

    finish_fixture(f);
    return f;
}

/// @brief Exercises Rhie-Chow, anchor detection, compatibility, ghost-column pinning, and discrete continuity on 2-4 MPI ranks.
void test_distributed(const Exec& exec) {
    const mpi::CommView comm{MPI_COMM_WORLD};
    const int rank = comm.rank();
    const int nprocs = comm.size();
    check(nprocs >= 2 && nprocs <= 4, "distributed test expects 2..4 ranks");

    const auto fix = distributed_chain(rank, nprocs);
    Attached a(fix, exec, mesh::device::MeshData::Halo);
    const auto& m = fix.host;
    const mesh::host::HaloPlanView halo_plan{m.nb_ranks, m.send_offsets, m.recv_offsets};
    const std::size_t n_own = static_cast<std::size_t>(m.n_own);
    const std::size_t n_cells = static_cast<std::size_t>(m.n_cells);
    const std::size_t n_faces = static_cast<std::size_t>(m.n_faces);
    const std::size_t n_global = static_cast<std::size_t>(m.n_cells_g);

    const Real rho = Real{2.0};
    const Real p0 = Real{50.0};
    const Vec gp{Real{1.5}, Real{-0.8}, Real{0.4}};
    const double tol = scaled_tol(1.0e-12, 120.0, 2048.0);

    // 1. Anchored channel: verify Rhie-Chow linear-pressure cancellation and global anchor agreement.
    {
        bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{rho}});
        mgr.set(0, bp::VelocityInlet<Real>{{Real{1.0}, Real{0}, Real{0}}, Real{300}});
        mgr.set(1, bp::PressureOutlet<Real>{
            eval_linear(p0, gp, static_cast<GeometryReal>(2 * nprocs), GeometryReal{0.5}, GeometryReal{0.5}), {}});
        for (mesh::PatchId p = 2; p < 6; ++p) mgr.set(p, bp::AdiabaticWall<Real>{});
        mgr.finalize();

        std::vector<Real> p_h(n_cells), d_h(n_cells), ux_h(n_cells), uy_h(n_cells), uz_h(n_cells);
        for (std::size_t i = 0; i < n_cells; ++i) {
            p_h[i] = eval_linear(p0, gp, m.cell_centroid_x[i], m.cell_centroid_y[i], m.cell_centroid_z[i]);
            d_h[i] = Real{0.3} + Real{0.05} * static_cast<Real>(m.cell_gid[i]);
            ux_h[i] = Real{1.0} + Real{0.1} * static_cast<Real>(m.cell_gid[i]);
            uy_h[i] = Real{-0.2} * static_cast<Real>(m.cell_gid[i]);
            uz_h[i] = Real{0.05};
        }
        auto p = upload(p_h, exec), d = upload(d_h, exec);
        auto ux = upload(ux_h, exec), uy = upload(uy_h, exec), uz = upload(uz_h, exec);
        auto gpx = upload(std::vector<Real>(n_cells, gp.x), exec);
        auto gpy = upload(std::vector<Real>(n_cells, gp.y), exec);
        auto gpz = upload(std::vector<Real>(n_cells, gp.z), exec);
        auto mdot = zeros<Real>(n_faces, exec);

        AllStatus status(exec);
        status.begin_async();
        inc::compute_rhie_chow_mass_flux_async(
            a.mesh.view(), a.geometry.view(), mgr, mdot, ux, uy, uz, p,
            gr::cell_gradients(gpx, gpy, gpz), d, transport::UniformCoefficient<Real>{rho}, status);
        status.check();

        const auto flux = to_doubles(exec, mdot);
        for (LocalIndex f = 0; f < m.n_inner_faces; ++f) {
            const auto k = static_cast<std::size_t>(f);
            const auto o = static_cast<std::size_t>(m.face_owner[k]);
            const auto ng = static_cast<std::size_t>(m.face_neigh[k]);
            const double w_o = static_cast<double>(fix.geometry.face_interp_weight[k]);
            const double ufx = w_o * static_cast<double>(ux_h[o]) + (1.0 - w_o) * static_cast<double>(ux_h[ng]);
            const double expected = static_cast<double>(rho) * static_cast<double>(m.face_area[k]) *
                                    ufx * static_cast<double>(m.face_normal_x[k]);
            check(std::abs(flux[k] - expected) <= tol, "MPI Rhie-Chow linear pressure mismatch");
        }

        // Check global anchor on pressure-correction Poisson assembly (only last rank has PressureOutlet).
        const auto p_bc = inc::pressure_correction_boundary_view(mgr);
        td::DiffusionOperator<Exec, Real> diff(
            td::DiffusionPlan<Exec, Real>(a.mesh.view(), a.connectivity.view(), a.geometry.view(),
                                          mpi::CommView{MPI_COMM_WORLD}, exec, {false, 0.0}));
        DenseSystemView<Real> sys{zeros<Real>(n_own * n_cells, exec), zeros<Real>(n_own, exec),
                                  make_dense_entry_map(m, exec)};
        status.begin_async();
        diff.add_system_async(sys, p_bc, status,
                              transport::IsotropicDiffusion{inc::pressure_diffusivity(
                                  transport::UniformCoefficient<Real>{rho}, d)});
        const auto report = status.check();
        const bool local_anchor = ts::has_local_diffusion_anchor(report);
        check(local_anchor == (rank + 1 == nprocs), "only last rank should have local outlet anchor");
        check(inc::has_global_diffusion_anchor(comm, local_anchor),
              "all ranks must observe global diffusion anchor");
    }

    // 2. Pure-Neumann distributed chain: verify halo vs GID pin masks, ghost-column zeroing,
    //    exact discrete continuity after halo-exchanging p', and incompatible detection across ranks.
    {
        bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{rho}});
        mgr.set(0, bp::VelocityInlet<Real>{{Real{1.0}, Real{0}, Real{0}}, Real{300}});
        mgr.set(1, bp::VelocityInlet<Real>{{Real{1.0}, Real{0}, Real{0}}, Real{300}});
        for (mesh::PatchId p = 2; p < 6; ++p) mgr.set(p, bp::AdiabaticWall<Real>{});
        mgr.finalize();

        const auto p_bc = inc::pressure_correction_boundary_view(mgr);
        td::DiffusionOperator<Exec, Real> diff(
            td::DiffusionPlan<Exec, Real>(a.mesh.view(), a.connectivity.view(), a.geometry.view(),
                                          mpi::CommView{MPI_COMM_WORLD}, exec, {false, 0.0}));
        std::vector<Real> d_h(n_cells);
        std::vector<Real> fgx_h(n_cells), fgy_h(n_cells), fgz_h(n_cells);
        for (std::size_t i = 0; i < n_cells; ++i) {
            const double gid = static_cast<double>(m.cell_gid[i]);
            d_h[i] = static_cast<Real>(0.35 + 0.07 * gid);
            fgx_h[i] = static_cast<Real>(0.4 - 0.1 * gid);
            fgy_h[i] = static_cast<Real>(0.8 + 0.2 * gid);
            fgz_h[i] = static_cast<Real>(-0.3 + 0.15 * gid);
        }
        auto d = upload(d_h, exec);
        auto fgx = upload(fgx_h, exec), fgy = upload(fgy_h, exec), fgz = upload(fgz_h, exec);
        const auto gamma = inc::pressure_diffusivity(transport::UniformCoefficient<Real>{rho}, d);
        const auto frozen_corr = gr::GradientCorrection{gr::cell_gradients(fgx, fgy, fgz)};

        // Skew-symmetric interface fluxes + balanced global inlet/outlet flux (with internal imbalance).
        std::vector<Real> m_star_h(n_faces, Real{0});
        for (LocalIndex f = 0; f < m.n_inner_faces; ++f) {
            const auto k = static_cast<std::size_t>(f);
            const auto o_gid = static_cast<double>(m.cell_gid[static_cast<std::size_t>(m.face_owner[k])]);
            const auto n_gid = static_cast<double>(m.cell_gid[static_cast<std::size_t>(m.face_neigh[k])]);
            const double sign = o_gid < n_gid ? 1.0 : -1.0;
            m_star_h[k] = static_cast<Real>(sign * (1.2 + 0.25 * std::min(o_gid, n_gid)));
        }
        for (LocalIndex f = m.n_inner_faces; f < m.n_faces; ++f) {
            const auto k = static_cast<std::size_t>(f);
            if (m.face_patch[k] == 0) m_star_h[k] = Real{-2.0};
            else if (m.face_patch[k] == 1) m_star_h[k] = Real{2.0};
        }
        auto m_star = upload(m_star_h, exec);

        DenseSystemView<Real> sys{zeros<Real>(n_own * n_cells, exec), zeros<Real>(n_own, exec),
                                  make_dense_entry_map(m, exec)};
        AllStatus status(exec);
        status.begin_async();
        diff.add_system_async(sys, p_bc, status, transport::IsotropicDiffusion{gamma}, frozen_corr);
        inc::add_continuity_source_async(a.mesh.view(), a.connectivity.view(), sys.rhs, m_star, status);
        const auto report = status.check();
        const bool local_anchor = ts::has_local_diffusion_anchor(report);
        check(!inc::has_global_diffusion_anchor(comm, local_anchor), "closed box must be globally unanchored");

        const auto compat = inc::check_pressure_compatibility(comm, exec, a.mesh.view(), sys.rhs, m_star, local_anchor);
        check(!compat.anchored && compat.compatible, "balanced distributed pure-Neumann box must be compatible");

        auto sel = inc::select_pressure_pin(comm, m.n_own);
        const auto mask_halo = inc::build_pin_mask_from_halo(a.mesh.view(), halo_plan, comm, 41, exec, sel);
        const auto mask_gid = inc::build_pin_mask_from_gids(
            comm, m.n_own, std::span<const GlobalIndex>{m.cell_gid}, exec, sel);
        const auto mh = host_snapshot(exec, mask_halo);
        const auto mg = host_snapshot(exec, mask_gid);
        for (std::size_t i = 0; i < n_cells; ++i) {
            const std::int32_t expected = (m.cell_gid[i] == 0) ? 1 : 0;
            check(mh[i] == expected && mg[i] == expected, "halo and GID pin masks must agree on every rank");
        }

        status.begin_async();
        inc::pin_pressure_system_async(a.mesh.view(), sys, mask_halo, status);
        status.check();

        // Gather global matrix and RHS to verify SPD + pinned row/column, then solve globally.
        const auto local_a = to_doubles(exec, sys.values);
        const auto local_b = to_doubles(exec, sys.rhs);
        std::vector<double> packed_a(n_own * n_global, 0.0);
        for (std::size_t i = 0; i < n_own; ++i)
            for (std::size_t j = 0; j < n_cells; ++j)
                packed_a[i * n_global + static_cast<std::size_t>(m.cell_gid[j])] = local_a[i * n_cells + j];

        std::vector<double> global_a(n_global * n_global, 0.0);
        std::vector<double> global_b(n_global, 0.0);
        mpi::allgather(comm, std::span<const double>{packed_a}, std::span<double>{global_a});
        mpi::allgather(comm, std::span<const double>{local_b}, std::span<double>{global_b});

        check(is_spd(n_global, global_a), "distributed pinned matrix must be globally SPD");
        check(global_a[0] > 0.0 && global_b[0] == 0.0, "global pinned diagonal/RHS mismatch");
        for (std::size_t j = 1; j < n_global; ++j) {
            check(global_a[j] == 0.0 && global_a[j * n_global] == 0.0,
                  "global pinned row and column off-diagonals must vanish (including ghost column)");
        }

        const auto global_p = solve_dense(n_global, global_a, global_b);
        auto p_prime = zeros<Real>(n_cells, exec);
        {
            auto hp = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, p_prime);
            Kokkos::deep_copy(hp, Real{0});
            for (std::size_t i = 0; i < n_own; ++i)
                hp(i) = static_cast<Real>(global_p[static_cast<std::size_t>(m.cell_gid[i])]);
            Kokkos::deep_copy(exec, p_prime, hp);
            exec.fence("upload owned p'");
        }
        halo::Exchange<Real, Exec> pp_halo(a.mesh.view(), halo_plan, comm, 42, exec);
        pp_halo.add_component(p_prime);
        pp_halo.prepare();
        pp_halo.exchange();

        auto m_corr = zeros<Real>(n_faces, exec);
        status.begin_async();
        inc::correct_face_fluxes_async(
            a.mesh.view(), a.geometry.view(), p_bc, m_star, m_corr, p_prime, gamma, status, frozen_corr);
        status.check();

        const auto div = cell_continuity_residuals(m, to_doubles(exec, m_corr));
        for (std::size_t i = 0; i < n_own; ++i)
            check(std::abs(div[i]) <= tol, "distributed discrete continuity failed on owned cell");

        // Verify skew-symmetry of corrected fluxes across every MPI cut face.
        const auto mc = to_doubles(exec, m_corr);
        std::vector<double> cut_send(static_cast<std::size_t>(m.nb_ranks.size()), 0.0);
        std::vector<double> cut_recv(cut_send.size(), 0.0);
        std::vector<MPI_Request> reqs(cut_send.size() * 2, MPI_REQUEST_NULL);
        for (std::size_t p = 0; p < m.nb_ranks.size(); ++p) {
            const auto face = static_cast<std::size_t>(m.n_internal_faces) + p;
            cut_send[p] = mc[face];
            mpi::check(MPI_Irecv(&cut_recv[p], 1, MPI_DOUBLE, m.nb_ranks[p], 43, comm.native(), &reqs[p]), "MPI_Irecv");
            mpi::check(MPI_Isend(&cut_send[p], 1, MPI_DOUBLE, m.nb_ranks[p], 43, comm.native(), &reqs[cut_send.size() + p]), "MPI_Isend");
        }
        mpi::check(MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE), "MPI_Waitall");
        for (std::size_t p = 0; p < cut_send.size(); ++p)
            check(std::abs(cut_send[p] + cut_recv[p]) <= tol, "corrected MPI cut-face flux must be skew-symmetric");

        // Incompatible perturbation on rank 0 must fail compatibility on ALL ranks.
        auto bad_rhs = zeros<Real>(n_own, exec);
        if (rank == 0) Kokkos::deep_copy(exec, bad_rhs, Real{0.25});
        inc::CompatibilityOptions opts;
        opts.fail_on_incompatible = false;
        const auto bad = inc::check_pressure_compatibility(comm, exec, a.mesh.view(), bad_rhs, m_star, local_anchor, opts);
        check(!bad.compatible, "every rank must reject globally incompatible pure-Neumann RHS");
    }
}

/// @brief Isolated negative contract tests verifying loud failures on invalid inputs.
void reject_rhie_chow_bad_density(const Exec& exec) {
    const auto fix = chain_4cell();
    Attached a(fix, exec);
    bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{Real{1}}});
    mgr.set(0, bp::VelocityInlet<Real>{{Real{1}, Real{0}, Real{0}}, Real{300}});
    mgr.set(1, bp::PressureOutlet<Real>{Real{0}, {}});
    for (mesh::PatchId p = 2; p < 6; ++p) mgr.set(p, bp::AdiabaticWall<Real>{});
    mgr.finalize();
    auto z = zeros<Real>(4, exec), d = upload<Real>({Real{1}, Real{1}, Real{1}, Real{1}}, exec);
    auto mdot = zeros<Real>(static_cast<std::size_t>(fix.host.n_faces), exec);
    AllStatus status(exec);
    status.begin_async();
    inc::compute_rhie_chow_mass_flux_async(
        a.mesh.view(), a.geometry.view(), mgr, mdot, z, z, z, z,
        gr::cell_gradients(z, z, z), d, transport::UniformCoefficient<Real>{Real{-1}}, status);
    status.check();
}

void reject_rhie_chow_bad_d_p(const Exec& exec) {
    const auto fix = chain_4cell();
    Attached a(fix, exec);
    bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{Real{1}}});
    mgr.set(0, bp::VelocityInlet<Real>{{Real{1}, Real{0}, Real{0}}, Real{300}});
    mgr.set(1, bp::PressureOutlet<Real>{Real{0}, {}});
    for (mesh::PatchId p = 2; p < 6; ++p) mgr.set(p, bp::AdiabaticWall<Real>{});
    mgr.finalize();
    auto z = zeros<Real>(4, exec);
    // Negative cell 0 would average with cell 1 to +1 if individual cell checks were missing.
    auto d = upload<Real>({Real{-1}, Real{3}, Real{1}, Real{1}}, exec);
    auto mdot = zeros<Real>(static_cast<std::size_t>(fix.host.n_faces), exec);
    AllStatus status(exec);
    status.begin_async();
    inc::compute_rhie_chow_mass_flux_async(
        a.mesh.view(), a.geometry.view(), mgr, mdot, z, z, z, z,
        gr::cell_gradients(z, z, z), d, transport::UniformCoefficient<Real>{Real{1}}, status);
    status.check();
}

void reject_rhie_chow_bad_alpha(const Exec& exec) {
    const auto fix = chain_4cell();
    Attached a(fix, exec);
    bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{Real{1}}});
    mgr.set(0, bp::VelocityInlet<Real>{{Real{1}, Real{0}, Real{0}}, Real{300}});
    mgr.set(1, bp::PressureOutlet<Real>{Real{0}, {}});
    for (mesh::PatchId p = 2; p < 6; ++p) mgr.set(p, bp::AdiabaticWall<Real>{});
    mgr.finalize();
    auto z = zeros<Real>(4, exec), d = upload<Real>({Real{1}, Real{1}, Real{1}, Real{1}}, exec);
    auto mdot = zeros<Real>(static_cast<std::size_t>(fix.host.n_faces), exec);
    AllStatus status(exec);
    status.begin_async();
    inc::compute_rhie_chow_mass_flux_async(
        a.mesh.view(), a.geometry.view(), mgr, mdot, z, z, z, z,
        gr::cell_gradients(z, z, z), d, transport::UniformCoefficient<Real>{Real{1}}, status,
        Real{0}, inc::relaxation_lag(Real{0}, mdot, z, z, z));
    status.check();
}

void reject_rhie_chow_backflow_reject(const Exec& exec) {
    const auto fix = chain_4cell();
    Attached a(fix, exec);
    bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{Real{1}}});
    mgr.set(0, bp::VelocityInlet<Real>{{Real{1}, Real{0}, Real{0}}, Real{300}});
    mgr.set(1, bp::PressureOutlet<Real>{Real{0}, {}});
    for (mesh::PatchId p = 2; p < 6; ++p) mgr.set(p, bp::AdiabaticWall<Real>{});
    mgr.finalize();
    auto ux = upload<Real>({Real{1}, Real{1}, Real{1}, Real{-0.5}}, exec);
    auto z = zeros<Real>(4, exec), d = upload<Real>({Real{1}, Real{1}, Real{1}, Real{1}}, exec);
    auto mdot = zeros<Real>(static_cast<std::size_t>(fix.host.n_faces), exec);
    AllStatus status(exec);
    status.begin_async();
    inc::compute_rhie_chow_mass_flux_async(
        a.mesh.view(), a.geometry.view(), mgr, mdot, ux, z, z, z,
        gr::cell_gradients(z, z, z), d, transport::UniformCoefficient<Real>{Real{1}}, status);
    status.check();
}

void reject_rhie_chow_outlet_reversed_flux(const Exec& exec) {
    const auto fix = chain_4cell();
    Attached a(fix, exec);
    bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{Real{1}}});
    mgr.set(0, bp::VelocityInlet<Real>{{Real{1}, Real{0}, Real{0}}, Real{300}});
    mgr.set(1, bp::PressureOutlet<Real>{Real{2}, {}});
    for (mesh::PatchId p = 2; p < 6; ++p) mgr.set(p, bp::AdiabaticWall<Real>{});
    mgr.finalize();
    // Outward velocity u_n = +1 combined with p_o = 0 < p_out = 2 gives m_out = 1 + 2*(0 - 2) = -3.
    auto ux = upload<Real>({Real{1}, Real{1}, Real{1}, Real{1}}, exec);
    auto z = zeros<Real>(4, exec), d = upload<Real>({Real{1}, Real{1}, Real{1}, Real{1}}, exec);
    auto mdot = zeros<Real>(static_cast<std::size_t>(fix.host.n_faces), exec);
    AllStatus status(exec);
    status.begin_async();
    inc::compute_rhie_chow_mass_flux_async(
        a.mesh.view(), a.geometry.view(), mgr, mdot, ux, z, z, z,
        gr::cell_gradients(z, z, z), d, transport::UniformCoefficient<Real>{Real{1}}, status);
    status.check();
}

void reject_rhie_chow_outlet_reversed_flux_shifted(const Exec& exec) {
    const auto fix = single_cell_box();
    Attached a(fix, exec);
    bp::Manager<Model, Exec, Real> mgr(a.layout, Model{{Real{1}}});
    mgr.set(0, bp::AdiabaticWall<Real>{});
    mgr.set(1, bp::PressureOutlet<Real>{Real{101327}, {}});
    for (mesh::PatchId p = 2; p < 6; ++p) mgr.set(p, bp::AdiabaticWall<Real>{});
    mgr.finalize();
    // Uniform pressure shift (+101325) leaves m_out = 1 + 2*(101325 - 101327) = -3; Reject must still trigger.
    auto ux = upload<Real>({Real{1}}, exec);
    auto p = upload<Real>({Real{101325}}, exec);
    auto d = upload<Real>({Real{1}}, exec);
    auto z = zeros<Real>(1, exec);
    auto mdot = zeros<Real>(static_cast<std::size_t>(fix.host.n_faces), exec);
    AllStatus status(exec);
    status.begin_async();
    inc::compute_rhie_chow_mass_flux_async(
        a.mesh.view(), a.geometry.view(), mgr, mdot, ux, z, z, p,
        gr::cell_gradients(z, z, z), d, transport::UniformCoefficient<Real>{Real{1}}, status);
    status.check();
}

struct UnsupportedCondition {};

void reject_rhie_chow_unsupported_boundary(const Exec& exec) {
    const auto fix = single_cell_box();
    Attached a(fix, exec);
    bp::Manager<Model, Exec, Real, UnsupportedCondition> mgr(a.layout, Model{{Real{1}}});
    for (mesh::PatchId p = 0; p < 5; ++p) mgr.set(p, bp::AdiabaticWall<Real>{});
    mgr.set(5, UnsupportedCondition{});
    mgr.finalize();
    auto z = zeros<Real>(1, exec), d = upload<Real>({Real{1}}, exec);
    auto mdot = zeros<Real>(static_cast<std::size_t>(fix.host.n_faces), exec);
    AllStatus status(exec);
    status.begin_async();
    inc::compute_rhie_chow_mass_flux_async(
        a.mesh.view(), a.geometry.view(), mgr, mdot, z, z, z, z,
        gr::cell_gradients(z, z, z), d, transport::UniformCoefficient<Real>{Real{1}}, status);
    status.check();
}

void reject_continuity_bad_flux(const Exec& exec) {
    const auto fix = single_cell_box();
    Attached a(fix, exec);
    auto flux = upload<Real>(std::vector<Real>(static_cast<std::size_t>(fix.host.n_faces), Kokkos::quiet_NaN_v<Real>), exec);
    auto rhs = zeros<Real>(1, exec);
    AllStatus status(exec);
    status.begin_async();
    inc::add_continuity_source_async(a.mesh.view(), a.connectivity.view(), rhs, flux, status);
    status.check();
}

void reject_continuity_missing_cell_faces(const Exec& exec) {
    const auto fix = single_cell_box();
    Attached a(fix, exec);
    auto flux = zeros<Real>(static_cast<std::size_t>(fix.host.n_faces), exec);
    auto rhs = zeros<Real>(1, exec);
    AllStatus status(exec);
    status.begin_async();
    inc::add_continuity_source_async(a.mesh.view(), {}, rhs, flux, status);
    status.check();
}

void reject_continuity_incompatible_neumann(const Exec& exec) {
    const auto fix = single_cell_box();
    Attached a(fix, exec);
    auto rhs = upload<Real>({Real{1.0}}, exec);
    (void)inc::check_pressure_compatibility(mpi::CommView{MPI_COMM_WORLD}, exec, rhs, false);
}

void reject_continuity_bad_alpha_p(const Exec& exec) {
    auto p = zeros<Real>(1, exec), pp = zeros<Real>(1, exec);
    inc::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    inc::apply_pressure_correction_async(1, p, pp, Real{0}, status);
    status.check();
}

void reject_continuity_bad_d_p(const Exec& exec) {
    auto z = zeros<Real>(1, exec), d = upload<Real>({Real{-0.1}}, exec);
    inc::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    inc::apply_velocity_correction_async(1, z, z, z, d, gr::cell_gradients(z, z, z), status);
    status.check();
}

void reject_pin_nonpositive_diag(const Exec& exec) {
    const auto fix = chain_4cell();
    Attached a(fix, exec);
    DenseSystemView<Real> sys{zeros<Real>(16, exec), upload<Real>({Real{1}, Real{0}, Real{0}, Real{0}}, exec),
                              make_dense_entry_map(fix.host, exec)};
    auto mask = upload<std::int32_t>({1, 0, 0, 0}, exec);
    inc::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    inc::pin_pressure_system_async(a.mesh.view(), sys, mask, status);
    status.check();
}

void reject_pin_mismatched_entries(const Exec& exec) {
    const auto fix = chain_4cell();
    Attached a(fix, exec);
    DenseSystemView<Real> sys{zeros<Real>(16, exec), zeros<Real>(4, exec),
                              {zeros<std::size_t>(1, exec), zeros<std::size_t>(3, exec), zeros<std::size_t>(4, exec)}};
    auto mask = zeros<std::int32_t>(4, exec);
    inc::AssemblyStatus<Exec> status(exec);
    status.begin_async();
    inc::pin_pressure_system_async(a.mesh.view(), sys, mask, status);
    status.check();
}

void reject_pin_duplicate_gid(const Exec& exec) {
    const std::vector<GlobalIndex> gids{7, 7};
    auto sel = inc::select_pressure_pin(mpi::CommView{MPI_COMM_WORLD}, 2);
    (void)inc::build_pin_mask_from_gids(mpi::CommView{MPI_COMM_WORLD}, 2, std::span<const GlobalIndex>{gids}, exec, sel);
}

} // namespace

/// @brief Runs incompressible pressure-coupling unit, MPI, mixed-precision, and rejection tests.
int main(int argc, char** argv) {
    const std::array cases{
        test::Case{"face_density", test_face_density},
        test::Case{"rhie_chow_coefficients", test_rhie_chow_coefficients},
        test::Case{"flux_residual", test_flux_residual},
        test::Case{"rhie_chow_linear_pressure", test_rhie_chow_linear_pressure},
        test::Case{"rhie_chow_checkerboard_damping", test_rhie_chow_checkerboard_damping},
        test::Case{"rhie_chow_relaxation_transient_and_backflow", test_rhie_chow_relaxation_transient_and_backflow},
        test::Case{"continuity_source", test_continuity_source},
        test::Case{"discrete_continuity_nonorthogonal", test_discrete_continuity_nonorthogonal},
        test::Case{"pressure_pin_and_compatibility", test_pressure_pin_and_compatibility},
        test::Case{"pressure_coupling_mixed_conversions", test_mixed_conversions},
        test::Case{"distributed", test_distributed}};
    const std::array rejected{
        test::Case{"reject_short_pressure_diffusivity", reject_short_pressure_diffusivity},
        test::Case{"reject_rhie_chow_bad_density", reject_rhie_chow_bad_density},
        test::Case{"reject_rhie_chow_bad_d_p", reject_rhie_chow_bad_d_p},
        test::Case{"reject_rhie_chow_bad_alpha", reject_rhie_chow_bad_alpha},
        test::Case{"reject_rhie_chow_backflow_reject", reject_rhie_chow_backflow_reject},
        test::Case{"reject_rhie_chow_outlet_reversed_flux", reject_rhie_chow_outlet_reversed_flux},
        test::Case{"reject_rhie_chow_outlet_reversed_flux_shifted", reject_rhie_chow_outlet_reversed_flux_shifted},
        test::Case{"reject_rhie_chow_unsupported_boundary", reject_rhie_chow_unsupported_boundary},
        test::Case{"reject_continuity_bad_flux", reject_continuity_bad_flux},
        test::Case{"reject_continuity_missing_cell_faces", reject_continuity_missing_cell_faces},
        test::Case{"reject_continuity_incompatible_neumann", reject_continuity_incompatible_neumann},
        test::Case{"reject_continuity_bad_alpha_p", reject_continuity_bad_alpha_p},
        test::Case{"reject_continuity_bad_d_p", reject_continuity_bad_d_p},
        test::Case{"reject_pin_nonpositive_diag", reject_pin_nonpositive_diag},
        test::Case{"reject_pin_mismatched_entries", reject_pin_mismatched_entries},
        test::Case{"reject_pin_duplicate_gid", reject_pin_duplicate_gid}};
    if (argc == 2)
        for (const auto& c : rejected)
            if (c.name == argv[1]) return test::run(argc, argv, "transport.incompressible", rejected);
    return test::run(argc, argv, "transport.incompressible", cases);
}
