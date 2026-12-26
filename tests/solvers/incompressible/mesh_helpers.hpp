#pragma once

#include <krona/boundary/layout.hpp>
#include <krona/mesh/device/aux_storage.hpp>
#include <krona/mesh/device/mesh_storage.hpp>
#include <krona/mesh/host/aux_connectivity.hpp>
#include <krona/mesh/host/aux_geometry.hpp>
#include <krona/mesh/host/halo_plan.hpp>
#include <krona/mesh/host/mesh_part.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>

namespace krona::test_incompressible {

/// @brief Host mesh partition paired with built auxiliary connectivity and geometry caches.
struct MeshFixture {
    mesh::host::MeshPart host;
    mesh::host::MeshAuxConnectivity connectivity;
    mesh::host::MeshAuxGeometry geometry;

    /// @brief Returns a non-owning host halo peer plan matching `host`.
    [[nodiscard]] mesh::host::HaloPlanView halo_plan() const noexcept {
        return {host.nb_ranks, host.send_offsets, host.recv_offsets};
    }
};

/// @brief Owns device mesh buffers, auxiliary tables, and the shared boundary layout.
template<class Exec, class Real>
struct DeviceFixture {
    mesh::device::MeshStorage<Exec> mesh;
    mesh::device::AuxConnectivityStorage<Exec> connectivity;
    mesh::device::AuxGeometryStorage<Exec> geometry;
    boundary::BoundaryLayout<Exec, Real> layout;

    DeviceFixture(const MeshFixture& f, const Exec& exec)
        : mesh(f.host,
               mesh::device::MeshOptions{mesh::device::MeshData::FaceCells |
                                         mesh::device::MeshData::Geometry |
                                         mesh::device::MeshData::Halo},
               exec),
          connectivity(f.connectivity, exec),
          geometry(f.geometry, exec),
          layout(f.host, mesh.view(), exec) {}
};

namespace detail {

struct Pt2 {
    double x = 0.0;
    double y = 0.0;
};

inline void quad_area_centroid(const std::array<Pt2, 4>& v, double& area_out, Pt2& c_out) {
    double twice_area = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    for (std::size_t k = 0; k < 4; ++k) {
        const auto& a = v[k];
        const auto& b = v[(k + 1) % 4];
        const double cross = a.x * b.y - b.x * a.y;
        twice_area += cross;
        cx += (a.x + b.x) * cross;
        cy += (a.y + b.y) * cross;
    }
    area_out = 0.5 * std::abs(twice_area);
    c_out = {cx / (3.0 * twice_area), cy / (3.0 * twice_area)};
}

inline void add_face(mesh::host::MeshPart& m, LocalIndex owner, LocalIndex neigh,
                     double fx, double fy, double fz,
                     double nx, double ny, double nz,
                     double area, mesh::PatchId patch) {
    const double len = std::sqrt(nx * nx + ny * ny + nz * nz);
    m.face_owner.push_back(owner);
    m.face_neigh.push_back(neigh);
    m.face_patch.push_back(patch);
    m.face_centroid_x.push_back(static_cast<GeometryReal>(fx));
    m.face_centroid_y.push_back(static_cast<GeometryReal>(fy));
    m.face_centroid_z.push_back(static_cast<GeometryReal>(fz));
    m.face_normal_x.push_back(static_cast<GeometryReal>(nx / len));
    m.face_normal_y.push_back(static_cast<GeometryReal>(ny / len));
    m.face_normal_z.push_back(static_cast<GeometryReal>(nz / len));
    m.face_area.push_back(static_cast<GeometryReal>(area));
}

} // namespace detail

/// @brief Builds a 1-cell-thick structured hex mesh on `[0, lx] x [0, ly] x [0, lz]`,
/// optionally skewed smoothly in the interior while keeping outer boundaries flat.
/// @details Partitions columns along `x` across `nprocs` ranks (patches: 0=xm, 1=xp, 2=ym, 3=yp, 4=zm, 5=zp).
inline MeshFixture make_quad_box_mesh(int nx, int ny, double lx, double ly, double lz,
                                      double skew_x = 0.0, double skew_y = 0.0,
                                      int rank = 0, int nprocs = 1) {
    MeshFixture fix;
    auto& m = fix.host;
    m.rank = rank;
    m.nprocs = nprocs;
    m.faces_grouped = true;
    m.patches.resize(6);
    const char* names[6]{"xm", "xp", "ym", "yp", "zm", "zp"};
    for (std::size_t p = 0; p < 6; ++p) m.patches[p].name = names[p];

    const int base = nx / nprocs;
    const int rem = nx % nprocs;
    const int i_begin = rank * base + std::min(rank, rem);
    const int i_count = base + (rank < rem ? 1 : 0);
    const int i_end = i_begin + i_count;
    const bool has_left = (rank > 0) && (i_count > 0);
    const bool has_right = (rank + 1 < nprocs) && (i_count > 0);

    const double dx = lx / static_cast<double>(nx);
    const double dy = ly / static_cast<double>(ny);
    const double pi = std::numbers::pi;

    const auto vertex = [&](int i, int j) -> detail::Pt2 {
        const double s = static_cast<double>(i) / static_cast<double>(nx);
        const double t = static_cast<double>(j) / static_cast<double>(ny);
        const double x = lx * s + skew_x * dx * std::sin(pi * s) * std::sin(2.0 * pi * t);
        const double y = ly * t + skew_y * dy * std::sin(2.0 * pi * s) * std::sin(pi * t);
        return {x, y};
    };

    const auto cell_quad = [&](int i, int j) -> std::array<detail::Pt2, 4> {
        return {vertex(i, j), vertex(i + 1, j), vertex(i + 1, j + 1), vertex(i, j + 1)};
    };

    const auto gid_of = [&](int i, int j) -> GlobalIndex {
        return static_cast<GlobalIndex>(i * ny + j);
    };

    const auto push_cell = [&](int i, int j, int donor) {
        double area = 0.0;
        detail::Pt2 c{};
        detail::quad_area_centroid(cell_quad(i, j), area, c);
        m.cell_gid.push_back(gid_of(i, j));
        m.cell_donor.push_back(donor);
        m.cell_centroid_x.push_back(static_cast<GeometryReal>(c.x));
        m.cell_centroid_y.push_back(static_cast<GeometryReal>(c.y));
        m.cell_centroid_z.push_back(static_cast<GeometryReal>(0.5 * lz));
        m.cell_volume.push_back(static_cast<GeometryReal>(area * lz));
    };

    // Owned cells: column-major in (i, j).
    for (int i = i_begin; i < i_end; ++i)
        for (int j = 0; j < ny; ++j)
            push_cell(i, j, -1);
    m.n_own = static_cast<LocalIndex>(m.cell_gid.size());

    // Ghost cells grouped in sorted peer-rank order (rank - 1, then rank + 1).
    m.send_offsets.clear();
    m.recv_offsets.clear();
    const LocalIndex left_ghost_base = m.n_own;
    if (has_left) {
        m.nb_ranks.push_back(rank - 1);
        m.send_offsets.push_back(m.send_owned_local.size());
        m.recv_offsets.push_back(m.recv_ghost_local.size());
        for (int j = 0; j < ny; ++j) {
            const LocalIndex ghost_id = static_cast<LocalIndex>(m.cell_gid.size());
            push_cell(i_begin - 1, j, rank - 1);
            m.send_owned_local.push_back(static_cast<LocalIndex>(j));
            m.recv_ghost_local.push_back(ghost_id);
        }
    }
    const LocalIndex right_ghost_base = static_cast<LocalIndex>(m.cell_gid.size());
    if (has_right) {
        m.nb_ranks.push_back(rank + 1);
        m.send_offsets.push_back(m.send_owned_local.size());
        m.recv_offsets.push_back(m.recv_ghost_local.size());
        for (int j = 0; j < ny; ++j) {
            const LocalIndex ghost_id = static_cast<LocalIndex>(m.cell_gid.size());
            push_cell(i_end, j, rank + 1);
            m.send_owned_local.push_back(static_cast<LocalIndex>((i_count - 1) * ny + j));
            m.recv_ghost_local.push_back(ghost_id);
        }
    }
    m.send_offsets.push_back(m.send_owned_local.size());
    m.recv_offsets.push_back(m.recv_ghost_local.size());

    m.n_cells = static_cast<LocalIndex>(m.cell_gid.size());
    m.n_cells_g = static_cast<std::uint64_t>(nx) * static_cast<std::uint64_t>(ny);

    const auto own_id = [&](int i, int j) -> LocalIndex {
        return static_cast<LocalIndex>((i - i_begin) * ny + j);
    };

    const auto add_edge_face = [&](LocalIndex owner, LocalIndex neigh, detail::Pt2 a, detail::Pt2 b,
                                   double ref_x, double ref_y, mesh::PatchId patch) {
        const double ex = b.x - a.x;
        const double ey = b.y - a.y;
        const double len = std::sqrt(ex * ex + ey * ey);
        const double mx = 0.5 * (a.x + b.x);
        const double my = 0.5 * (a.y + b.y);
        double nx_v = ey / len;
        double ny_v = -ex / len;
        const double cx = static_cast<double>(m.cell_centroid_x[static_cast<std::size_t>(owner)]);
        const double cy = static_cast<double>(m.cell_centroid_y[static_cast<std::size_t>(owner)]);
        // Orient normal from owner outward toward ref (neighbor centroid or exterior).
        if ((ref_x - cx) * nx_v + (ref_y - cy) * ny_v < 0.0) {
            nx_v = -nx_v;
            ny_v = -ny_v;
        }
        detail::add_face(m, owner, neigh, mx, my, 0.5 * lz, nx_v, ny_v, 0.0, len * lz, patch);
    };

    // 1. Internal faces (both cells owned).
    for (int i = i_begin; i < i_end - 1; ++i) {
        for (int j = 0; j < ny; ++j) {
            const LocalIndex o = own_id(i, j);
            const LocalIndex nb = own_id(i + 1, j);
            add_edge_face(o, nb, vertex(i + 1, j), vertex(i + 1, j + 1),
                          static_cast<double>(m.cell_centroid_x[static_cast<std::size_t>(nb)]),
                          static_cast<double>(m.cell_centroid_y[static_cast<std::size_t>(nb)]), -1);
        }
    }
    for (int i = i_begin; i < i_end; ++i) {
        for (int j = 0; j < ny - 1; ++j) {
            const LocalIndex o = own_id(i, j);
            const LocalIndex nb = own_id(i, j + 1);
            add_edge_face(o, nb, vertex(i, j + 1), vertex(i + 1, j + 1),
                          static_cast<double>(m.cell_centroid_x[static_cast<std::size_t>(nb)]),
                          static_cast<double>(m.cell_centroid_y[static_cast<std::size_t>(nb)]), -1);
        }
    }
    m.n_internal_faces = static_cast<LocalIndex>(m.face_owner.size());

    // 2. MPI interface faces (owned -> ghost).
    if (has_left) {
        for (int j = 0; j < ny; ++j) {
            const LocalIndex o = own_id(i_begin, j);
            const LocalIndex nb = left_ghost_base + static_cast<LocalIndex>(j);
            add_edge_face(o, nb, vertex(i_begin, j), vertex(i_begin, j + 1),
                          static_cast<double>(m.cell_centroid_x[static_cast<std::size_t>(nb)]),
                          static_cast<double>(m.cell_centroid_y[static_cast<std::size_t>(nb)]), -1);
        }
    }
    if (has_right) {
        for (int j = 0; j < ny; ++j) {
            const LocalIndex o = own_id(i_end - 1, j);
            const LocalIndex nb = right_ghost_base + static_cast<LocalIndex>(j);
            add_edge_face(o, nb, vertex(i_end, j), vertex(i_end, j + 1),
                          static_cast<double>(m.cell_centroid_x[static_cast<std::size_t>(nb)]),
                          static_cast<double>(m.cell_centroid_y[static_cast<std::size_t>(nb)]), -1);
        }
    }
    m.n_inner_faces = static_cast<LocalIndex>(m.face_owner.size());

    // 3. Physical boundary faces.
    if (i_count > 0) {
        if (i_begin == 0) {
            for (int j = 0; j < ny; ++j) {
                const auto a = vertex(0, j);
                const auto b = vertex(0, j + 1);
                add_edge_face(own_id(0, j), -1, a, b, -1.0, 0.5 * (a.y + b.y), 0);
            }
        }
        if (i_end == nx) {
            for (int j = 0; j < ny; ++j) {
                const auto a = vertex(nx, j);
                const auto b = vertex(nx, j + 1);
                add_edge_face(own_id(nx - 1, j), -1, a, b, lx + 1.0, 0.5 * (a.y + b.y), 1);
            }
        }
        for (int i = i_begin; i < i_end; ++i) {
            const auto a = vertex(i, 0);
            const auto b = vertex(i + 1, 0);
            add_edge_face(own_id(i, 0), -1, a, b, 0.5 * (a.x + b.x), -1.0, 2);
        }
        for (int i = i_begin; i < i_end; ++i) {
            const auto a = vertex(i, ny);
            const auto b = vertex(i + 1, ny);
            add_edge_face(own_id(i, ny - 1), -1, a, b, 0.5 * (a.x + b.x), ly + 1.0, 3);
        }
        for (int i = i_begin; i < i_end; ++i) {
            for (int j = 0; j < ny; ++j) {
                const LocalIndex o = own_id(i, j);
                const double cx = static_cast<double>(m.cell_centroid_x[static_cast<std::size_t>(o)]);
                const double cy = static_cast<double>(m.cell_centroid_y[static_cast<std::size_t>(o)]);
                const double area = static_cast<double>(m.cell_volume[static_cast<std::size_t>(o)]) / lz;
                detail::add_face(m, o, -1, cx, cy, 0.0, 0.0, 0.0, -1.0, area, 4);
            }
        }
        for (int i = i_begin; i < i_end; ++i) {
            for (int j = 0; j < ny; ++j) {
                const LocalIndex o = own_id(i, j);
                const double cx = static_cast<double>(m.cell_centroid_x[static_cast<std::size_t>(o)]);
                const double cy = static_cast<double>(m.cell_centroid_y[static_cast<std::size_t>(o)]);
                const double area = static_cast<double>(m.cell_volume[static_cast<std::size_t>(o)]) / lz;
                detail::add_face(m, o, -1, cx, cy, lz, 0.0, 0.0, 1.0, area, 5);
            }
        }
    }

    m.n_faces = static_cast<LocalIndex>(m.face_owner.size());
    m.n_bfaces_g = static_cast<std::uint64_t>(2 * nx + 2 * ny + 2 * nx * ny);
    m.n_labeled_bfaces_g = m.n_bfaces_g;

    fix.connectivity = mesh::host::build_aux_connectivity(m, mesh::AuxConnType::CellFaces);
    fix.geometry = mesh::host::build_aux_geometry(
        m, mesh::AuxGeomType::FaceNormalDistance |
               mesh::AuxGeomType::FaceAreaOverNormalDistance |
               mesh::AuxGeomType::FaceInterpolationWeights |
               mesh::AuxGeomType::FaceNonOrthogonalityVector);
    return fix;
}

/// @brief Builds the same structured 1-cell-thick box mesh with hex cell-node topology populated
/// so `QuadraticWorkspace` can compute `CellSecondMoments`.
inline MeshFixture make_hex_box_mesh(int nx, int ny, double lx, double ly, double lz,
                                     double skew_x = 0.0, double skew_y = 0.0,
                                     int rank = 0, int nprocs = 1) {
    MeshFixture fix = make_quad_box_mesh(nx, ny, lx, ly, lz, skew_x, skew_y, rank, nprocs);
    auto& m = fix.host;

    const double dx = lx / static_cast<double>(nx);
    const double dy = ly / static_cast<double>(ny);
    const double pi = std::numbers::pi;
    const auto node_id = [nx, ny](int i, int j, int k) -> LocalIndex {
        return static_cast<LocalIndex>((k * (ny + 1) + j) * (nx + 1) + i);
    };

    m.node_x.reserve(static_cast<std::size_t>(2 * (nx + 1) * (ny + 1)));
    m.node_y.reserve(static_cast<std::size_t>(2 * (nx + 1) * (ny + 1)));
    m.node_z.reserve(static_cast<std::size_t>(2 * (nx + 1) * (ny + 1)));
    for (int k = 0; k <= 1; ++k) {
        for (int j = 0; j <= ny; ++j) {
            for (int i = 0; i <= nx; ++i) {
                const double s = static_cast<double>(i) / static_cast<double>(nx);
                const double t = static_cast<double>(j) / static_cast<double>(ny);
                const double x = lx * s + skew_x * dx * std::sin(pi * s) * std::sin(2.0 * pi * t);
                const double y = ly * t + skew_y * dy * std::sin(pi * s) * std::sin(pi * t);
                m.node_x.push_back(static_cast<GeometryReal>(x));
                m.node_y.push_back(static_cast<GeometryReal>(y));
                m.node_z.push_back(static_cast<GeometryReal>(k * lz));
            }
        }
    }
    m.n_nodes = m.n_nodes_own = static_cast<LocalIndex>(m.node_x.size());

    const int base = nx / nprocs;
    const int rem = nx % nprocs;
    const int i_begin = rank * base + std::min(rank, rem);
    const int i_count = base + (rank < rem ? 1 : 0);
    const int i_end = i_begin + i_count;
    const bool has_left = (rank > 0) && (i_count > 0);
    const bool has_right = (rank + 1 < nprocs) && (i_count > 0);

    m.cell_type.reserve(static_cast<std::size_t>(m.n_cells));
    m.cell_nodes.reserve(static_cast<std::size_t>(m.n_cells) * 8);
    m.cell_nodes_offsets.clear();
    m.cell_nodes_offsets.reserve(static_cast<std::size_t>(m.n_cells) + 1);
    m.cell_nodes_offsets.push_back(0);

    const auto push_hex = [&](int i, int j) {
        const std::array<LocalIndex, 8> c{
            node_id(i, j, 0), node_id(i + 1, j, 0), node_id(i + 1, j + 1, 0), node_id(i, j + 1, 0),
            node_id(i, j, 1), node_id(i + 1, j, 1), node_id(i + 1, j + 1, 1), node_id(i, j + 1, 1)};
        m.cell_type.push_back(mesh::CellType::HEXA);
        m.cell_nodes.insert(m.cell_nodes.end(), c.begin(), c.end());
        m.cell_nodes_offsets.push_back(m.cell_nodes.size());
    };
    for (int i = i_begin; i < i_end; ++i)
        for (int j = 0; j < ny; ++j)
            push_hex(i, j);
    if (has_left)
        for (int j = 0; j < ny; ++j)
            push_hex(i_begin - 1, j);
    if (has_right)
        for (int j = 0; j < ny; ++j)
            push_hex(i_end, j);

    fix.connectivity = mesh::host::build_aux_connectivity(m, mesh::AuxConnType::CellFaces);
    return fix;
}

} // namespace krona::test_incompressible
