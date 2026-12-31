#include <krona/mesh/generation/topology.hpp>

#include <krona/mesh/generation/grading.hpp>
#include <krona/mpi/error.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>

namespace krona::mesh::generation {
namespace {

/// @brief Reports an invalid topology and terminates the MPI job.
/// @param what Human-readable diagnostic message.
[[noreturn]] void fail(const std::string &what) { mpi::fatal("topology: " + what); }

/// @brief Largest supported ID count, reserving room for the writer's one-past-end bound.
constexpr auto kMaxId = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) - 1;

/// @brief Adds two counts without overflowing signed 64-bit CGNS numbering.
/// @param a First operand.
/// @param b Second operand.
/// @return Checked sum `a + b`.
std::uint64_t checked_add(std::uint64_t a, std::uint64_t b) {
    mpi::require(a <= kMaxId && b <= kMaxId - a, "Mesh ID total exceeds signed 64-bit range");
    return a + b;
}

/// @brief Multiplies two extents within `size_t` and signed 64-bit CGNS limits.
/// @param a First factor.
/// @param b Second factor.
/// @return Checked product `a * b`.
std::uint64_t checked_mul(std::size_t a, std::size_t b) {
    const auto value = mpi::checked_product(a, b, "Mesh size overflows size_t");
    mpi::require(value <= kMaxId, "Mesh size exceeds signed 64-bit range");
    return value;
}

} // namespace

void MacroTopology::build(const GeneratorConfig &config, mpi::CommView comm) noexcept {
    mpi::guarded([&] {
        mpi::require(!comm.is_null(), "Topology construction requires a live communicator");
        validate_generator_config(config);

        build_blocks(config);
        build_geometry(config);
        assign_node_ids(config.vertices.size());
        build_node_sources(config);
        build_boundary_patches(config, comm);
    });
}

void MacroTopology::build_blocks(const GeneratorConfig &config) {
    const std::size_t num_blocks = config.blocks.size();
    num_macro_vertices_ = config.vertices.size();

    // Clear all previous state so build() may safely be reused on the same instance.
    edges_.clear();
    faces_.clear();
    edge_lookup_.clear();
    face_lookup_.clear();
    edge_curves_.clear();
    edge_curve_reversed_.clear();
    face_surfaces_.clear();
    face_surface_verts_.clear();
    face_owners_.clear();
    boundary_patches_.clear();
    blocks_.clear();
    node_ranges_.clear();
    blocks_.resize(num_blocks);
    cell_offsets_.assign(num_blocks + 1, 0);

    total_cells_ = 0;
    for (std::size_t b = 0; b < num_blocks; ++b) {
        cell_offsets_[b] = total_cells_;
        const auto &blk = config.blocks[b];
        const auto xy = static_cast<std::size_t>(checked_mul(blk.cells[0], blk.cells[1]));
        total_cells_ = checked_add(total_cells_, checked_mul(xy, blk.cells[2]));
    }
    cell_offsets_[num_blocks] = total_cells_;

    for (std::size_t b = 0; b < num_blocks; ++b) {
        const auto &blk = config.blocks[b];
        auto &bt = blocks_[b];
        bt.vertices = blk.vertices;

        for (std::size_t e = 0; e < 12; ++e) {
            const std::size_t u = blk.vertices[hex::edges[e].first];
            const std::size_t v = blk.vertices[hex::edges[e].second];
            const std::size_t cells = (e < 4) ? blk.cells[0] : ((e < 8) ? blk.cells[1] : blk.cells[2]);
            const std::size_t edge_idx = find_or_add_edge(u, v, cells);
            bt.edges[e] = {edge_idx, (u > v)};
        }

        for (std::size_t f = 0; f < 6; ++f) {
            const auto q_verts = hex::face_vertices(blk.vertices, f);
            const auto &layout = hex::layouts[f];
            const auto cu = blk.cells[layout.u];
            const auto cv = blk.cells[layout.v];

            auto &ref = bt.faces[f];
            ref.index = find_or_add_face(q_verts, cu, cv);
            if (faces_[ref.index].incident_blocks == 1)
                face_owners_[ref.index] = {b, f};

            const auto &canonical = faces_[ref.index];
            ref.orient = hex::map_face_orientation(canonical.vertices, q_verts);
            mpi::require(canonical.cells_u == (ref.orient.swap_uv ? cv : cu) &&
                             canonical.cells_v == (ref.orient.swap_uv ? cu : cv),
                         "Shared face cell counts disagree after axis mapping");
        }

        const auto inner_xy = static_cast<std::size_t>(checked_mul(blk.cells[0] - 1, blk.cells[1] - 1));
        bt.vol_count = static_cast<std::size_t>(checked_mul(inner_xy, blk.cells[2] - 1));

        bt.dist_x = Grading::compute_distribution(blk.cells[0], blk.grading_type[0], blk.grading[0],
                                                  blk.grading_shift[0]);
        bt.dist_y = Grading::compute_distribution(blk.cells[1], blk.grading_type[1], blk.grading[1],
                                                  blk.grading_shift[1]);
        bt.dist_z = Grading::compute_distribution(blk.cells[2], blk.grading_type[2], blk.grading[2],
                                                  blk.grading_shift[2]);
    }
}

void MacroTopology::build_geometry(const GeneratorConfig &config) {
    // Initialize every unique edge to a straight segment in canonical (v0 -> v1) order.
    edge_curves_.clear();
    edge_curves_.reserve(edges_.size());
    edge_curve_reversed_.assign(edges_.size(), false);
    for (const auto &edge : edges_) {
        edge_curves_.push_back(
            CompiledCurve::make_line(config.vertices[edge.v0], config.vertices[edge.v1]));
    }

    for (const auto &spec : config.edges) {
        const auto key = hex::edge_key(spec.vertices[0], spec.vertices[1]);
        const auto it = edge_lookup_.find(key);
        mpi::require(it != edge_lookup_.end(), "Edge curve references an edge absent from all blocks");
        const std::size_t idx = it->second;
        edge_curves_[idx] = CompiledCurve::compile(spec, config.vertices[spec.vertices[0]],
                                                   config.vertices[spec.vertices[1]]);
        edge_curve_reversed_[idx] = (spec.vertices[0] > spec.vertices[1]);
    }

    // Initialize every unique face to an unmodified Coons patch.
    face_surfaces_.clear();
    face_surfaces_.reserve(faces_.size());
    face_surface_verts_.clear();
    face_surface_verts_.reserve(faces_.size());
    for (const auto &face : faces_) {
        face_surfaces_.push_back(CompiledSurface::make_coons());
        face_surface_verts_.push_back(face.vertices);
    }

    for (const auto &spec : config.faces) {
        const auto key = hex::face_key(spec.vertices);
        const auto it = face_lookup_.find(key);
        mpi::require(it != face_lookup_.end(), "Face surface references a face absent from all blocks");
        const std::size_t idx = it->second;
        face_surfaces_[idx] = CompiledSurface::compile(spec);
        face_surface_verts_[idx] = spec.vertices;
    }

    // Bind orientation mappings and trilinear fast-path flags for every block.
    for (std::size_t b = 0; b < blocks_.size(); ++b) {
        auto &bt = blocks_[b];
        bt.is_trilinear = true;
        for (std::size_t e = 0; e < 12; ++e) {
            if (!edge_curves_[bt.edges[e].first].is_line())
                bt.is_trilinear = false;
        }
        for (std::size_t f = 0; f < 6; ++f) {
            const std::size_t f_idx = bt.faces[f].index;
            const auto &surface = face_surfaces_[f_idx];
            if (!surface.is_coons())
                bt.is_trilinear = false;
            const auto q_verts = hex::face_vertices(bt.vertices, f);
            const auto &surf_verts = face_surface_verts_[f_idx];
            bt.surface_orient[f] = hex::map_face_orientation(surf_verts, q_verts);
            bt.meridian_edge[f] = 0;
            bt.meridian_reversed[f] = false;

            if (surface.type() == SurfaceType::REVOLVED) {
                const auto m_key = hex::edge_key(surf_verts[0], surf_verts[1]);
                const auto &fe = hex::face_edges[f];
                bool found = false;
                for (std::size_t local_edge : fe) {
                    const std::size_t ea = bt.vertices[hex::edges[local_edge].first];
                    const std::size_t eb = bt.vertices[hex::edges[local_edge].second];
                    if (hex::edge_key(ea, eb) == m_key) {
                        const std::size_t canon_idx = bt.edges[local_edge].first;
                        const bool need_canon_rev = (surf_verts[0] > surf_verts[1]);
                        bt.meridian_edge[f] = local_edge;
                        bt.meridian_reversed[f] = (need_canon_rev != edge_curve_reversed_[canon_idx]);
                        found = true;
                        break;
                    }
                }
                mpi::require(found, "Revolved surface meridian edge does not bound the face");
            }
        }
    }
}

void MacroTopology::assign_node_ids(std::size_t num_macro_vertices) {
    // Allocate contiguous one-based IDs across four topological strata.
    std::uint64_t current_id = 1;

    // Stratum 0: macro vertices [1, num_macro_vertices].
    current_id = checked_add(current_id, num_macro_vertices);

    // Stratum 1: unique edge interiors.
    for (auto &edge : edges_) {
        const std::size_t count = (edge.num_cells > 1) ? (edge.num_cells - 1) : 0;
        if (count > 0) {
            edge.global_start_id = current_id;
            current_id = checked_add(current_id, count);
        }
    }

    // Stratum 2: unique face interiors.
    for (auto &face : faces_) {
        const std::size_t count = (face.cells_u > 1 && face.cells_v > 1)
                                      ? static_cast<std::size_t>(checked_mul(face.cells_u - 1, face.cells_v - 1))
                                      : 0;
        if (count > 0) {
            face.global_start_id = current_id;
            current_id = checked_add(current_id, count);
        }
    }

    // Stratum 3: block volume interiors.
    for (auto &block : blocks_) {
        if (block.vol_count > 0) {
            block.vol_start_id = current_id;
            current_id = checked_add(current_id, block.vol_count);
        }
    }

    total_nodes_ = current_id - 1;
}

void MacroTopology::build_node_sources(const GeneratorConfig &config) {
    const auto num_blocks = config.blocks.size();

    // First incident block owns each shared edge/face so node ordering stays canonical.
    std::vector<NodeRange> edge_sources(edges_.size());
    std::vector<NodeRange> face_sources(faces_.size());
    node_ranges_.reserve(edges_.size() + faces_.size() + num_blocks);

    for (std::size_t b = 0; b < num_blocks; ++b) {
        const auto &blk = config.blocks[b];
        const auto &bt = blocks_[b];
        const std::array<std::size_t, 3> n = {blk.cells[0], blk.cells[1], blk.cells[2]};

        for (std::size_t e = 0; e < 12; ++e) {
            const auto [idx, reversed] = bt.edges[e];
            if (edges_[idx].num_cells <= 1)
                continue;

            NodeRange r;
            r.first = edges_[idx].global_start_id;
            r.count = edges_[idx].num_cells - 1;
            r.block_idx = b;
            r.reversed = reversed;
            r.axis = e / 4;

            const auto &corner = hex::corners[hex::edges[e].first];
            for (std::size_t d = 0; d < 3; ++d)
                r.origin[d] = corner[d] * n[d];
            r.origin[r.axis] = 1;
            r.shape[r.axis] = n[r.axis] - 1;

            if (edge_sources[idx].count == 0) {
                edge_sources[idx] = r;
            } else {
                const auto &prior = edge_sources[idx];
                const auto &old = blocks_[prior.block_idx];
                const auto &old_dist =
                    (prior.axis == 0) ? old.dist_x : ((prior.axis == 1) ? old.dist_y : old.dist_z);
                const auto &new_dist =
                    (r.axis == 0) ? bt.dist_x : ((r.axis == 1) ? bt.dist_y : bt.dist_z);
                for (std::size_t t = 1; t < edges_[idx].num_cells; ++t) {
                    const double a = prior.reversed ? (1.0 - old_dist[old_dist.size() - 1 - t]) : old_dist[t];
                    const double c = reversed ? (1.0 - new_dist[new_dist.size() - 1 - t]) : new_dist[t];
                    if (std::abs(a - c) > 64.0 * std::numeric_limits<double>::epsilon())
                        fail("Shared edge has incompatible grading (accounting for reversed orientation)");
                }
            }
        }

        for (std::size_t f = 0; f < 6; ++f) {
            const auto idx = bt.faces[f].index;
            const auto &face = faces_[idx];
            if (face.cells_u <= 1 || face.cells_v <= 1)
                continue;

            NodeRange r;
            r.first = face.global_start_id;
            r.count = (face.cells_u - 1) * (face.cells_v - 1);
            r.block_idx = b;
            r.origin = {1, 1, 1};
            r.shape = {n[0] - 1, n[1] - 1, n[2] - 1};

            const auto normal = hex::layouts[f].normal;
            r.origin[normal] = hex::layouts[f].upper ? n[normal] : 0;
            r.shape[normal] = 1;

            if (face_sources[idx].count == 0)
                face_sources[idx] = r;
        }

        if (bt.vol_count > 0) {
            NodeRange r;
            r.first = bt.vol_start_id;
            r.count = bt.vol_count;
            r.block_idx = b;
            r.origin = {1, 1, 1};
            r.shape = {n[0] - 1, n[1] - 1, n[2] - 1};
            node_ranges_.push_back(r);
        }
    }

    for (const auto &r : edge_sources)
        if (r.count > 0)
            node_ranges_.push_back(r);
    for (const auto &r : face_sources)
        if (r.count > 0)
            node_ranges_.push_back(r);

    std::sort(node_ranges_.begin(), node_ranges_.end(),
              [](const NodeRange &a, const NodeRange &b) { return a.first < b.first; });
}

void MacroTopology::build_boundary_patches(const GeneratorConfig &config, mpi::CommView comm) {
    std::set<hex::FaceKey> assigned;
    for (const auto &patch : config.boundaries) {
        for (const auto &mf : patch.faces) {
            const auto key = hex::face_key(mf.vertices);
            const auto it = face_lookup_.find(key);
            if (it == face_lookup_.end())
                fail("patch '" + patch.name + "' references a face absent from the blocks");
            const auto &face = faces_[it->second];
            mpi::require(face.incident_blocks == 1, "A boundary patch references an internal block face");
            mpi::require(assigned.insert(key).second, "A boundary face is assigned more than once");
            mpi::require(hex::same_perimeter(mf.vertices, face.vertices),
                         "Boundary vertices must follow the face perimeter");
        }
    }

    boundary_patches_ = config.boundaries;
    BoundaryPatch automatic;
    std::uint64_t automatic_quads = 0;
    for (const auto &face : faces_) {
        if (face.incident_blocks != 1)
            continue;
        const auto key = hex::face_key(face.vertices);
        if (assigned.contains(key))
            continue;
        automatic.faces.push_back({face.vertices});
        automatic_quads = checked_add(automatic_quads, checked_mul(face.cells_u, face.cells_v));
    }
    if (!automatic.faces.empty()) {
        automatic.name = "patch_automatic";
        const auto name_in_use = [&](std::string_view name) {
            return std::any_of(boundary_patches_.begin(), boundary_patches_.end(),
                               [&](const BoundaryPatch &patch) { return patch.name == name; });
        };
        for (std::size_t suffix = 1; name_in_use(automatic.name); ++suffix) {
            automatic.name = "patch_automatic_" + std::to_string(suffix);
            mpi::require(automatic.name.size() <= 32, "Automatic patch name exceeds CGNS name limit");
        }
        boundary_patches_.push_back(std::move(automatic));
        if (comm.rank() == 0) {
            const auto &patch = boundary_patches_.back();
            std::fprintf(stderr,
                         "[KRONA warning] %zu unassigned outer macro face(s) "
                         "(%llu boundary quads) were added to patch '%s'.\n",
                         patch.faces.size(), static_cast<unsigned long long>(automatic_quads),
                         patch.name.c_str());
        }
    }
}

bool MacroTopology::find_face_owner(const hex::FaceKey &key, std::size_t &block_idx,
                                    std::size_t &local_face_idx) const noexcept {
    const auto it = face_lookup_.find(key);
    if (it == face_lookup_.end())
        return false;
    std::tie(block_idx, local_face_idx) = face_owners_[it->second];
    return true;
}

std::size_t MacroTopology::find_or_add_edge(std::size_t u, std::size_t v, std::size_t cells) {
    const auto key = hex::edge_key(u, v);
    const auto it = edge_lookup_.find(key);
    if (it != edge_lookup_.end()) {
        const std::size_t idx = it->second;
        if (edges_[idx].num_cells != cells) {
            fail("Shared edge (" + std::to_string(key.first) + "," + std::to_string(key.second) +
                 ") cell count mismatch: " + std::to_string(edges_[idx].num_cells) + " vs " +
                 std::to_string(cells));
        }
        return idx;
    }

    const std::size_t idx = edges_.size();
    edges_.push_back({key.first, key.second, cells, 0});
    edge_lookup_.emplace(key, idx);
    return idx;
}

std::size_t MacroTopology::find_or_add_face(const hex::FaceKey &quad_v, std::size_t cu, std::size_t cv) {
    const auto key = hex::face_key(quad_v);
    const auto it = face_lookup_.find(key);
    if (it != face_lookup_.end()) {
        const std::size_t idx = it->second;
        mpi::require(++faces_[idx].incident_blocks <= 2, "More than two blocks share a face");
        mpi::require(hex::same_perimeter(quad_v, faces_[idx].vertices),
                     "Shared faces have different edge connectivity");
        return idx;
    }

    const std::size_t idx = faces_.size();
    faces_.push_back({quad_v, 1, cu, cv, 0});
    face_owners_.emplace_back(0, 0);
    face_lookup_.emplace(key, idx);
    return idx;
}

BlockGeometry MacroTopology::make_block_geometry(std::size_t block_idx,
                                                 const GeneratorConfig &config) const noexcept {
    const auto &bt = blocks_[block_idx];
    const auto &blk = config.blocks[block_idx];
    BlockGeometry geom;
    geom.is_trilinear = bt.is_trilinear;
    for (std::size_t c = 0; c < 8; ++c)
        geom.corners[c] = config.vertices[blk.vertices[c]];
    for (std::size_t e = 0; e < 12; ++e) {
        const auto [edge_idx, block_rev] = bt.edges[e];
        geom.edges[e] = &edge_curves_[edge_idx];
        geom.edge_reversed[e] = (block_rev != edge_curve_reversed_[edge_idx]);
    }
    for (std::size_t f = 0; f < 6; ++f) {
        geom.faces[f] = &face_surfaces_[bt.faces[f].index];
        geom.face_orient[f] = bt.surface_orient[f];
        geom.face_meridian_edge[f] = bt.meridian_edge[f];
        geom.face_meridian_reversed[f] = bt.meridian_reversed[f];
    }
    return geom;
}

std::uint64_t MacroTopology::get_node_id(std::size_t b, std::size_t i, std::size_t j,
                                         std::size_t k) const noexcept {
    mpi::require(b < blocks_.size(), "Block index is out of bounds");
    const auto &bt = blocks_[b];
    mpi::require(i < bt.dist_x.size() && j < bt.dist_y.size() && k < bt.dist_z.size(),
                 "Block node index is out of bounds");

    const std::size_t nx = bt.dist_x.size() - 1;
    const std::size_t ny = bt.dist_y.size() - 1;
    const std::size_t nz = bt.dist_z.size() - 1;

    const bool on_x0 = (i == 0), on_x1 = (i == nx);
    const bool on_y0 = (j == 0), on_y1 = (j == ny);
    const bool on_z0 = (k == 0), on_z1 = (k == nz);
    const int bnd_count =
        (on_x0 || on_x1 ? 1 : 0) + (on_y0 || on_y1 ? 1 : 0) + (on_z0 || on_z1 ? 1 : 0);

    // 1. Macro vertex.
    if (bnd_count == 3) {
        const std::size_t corner = (on_z0 ? 0 : 4) + (on_y0 ? (on_x0 ? 0 : 1) : (on_x0 ? 3 : 2));
        return static_cast<std::uint64_t>(bt.vertices[corner] + 1);
    }

    // 2. Macro edge interior.
    if (bnd_count == 2) {
        std::size_t e = 0;
        std::size_t step = 0;
        std::size_t max_step = 0;
        if (!on_x0 && !on_x1) {
            step = i;
            max_step = nx;
            e = on_y0 ? (on_z0 ? 0 : 2) : (on_z0 ? 1 : 3);
        } else if (!on_y0 && !on_y1) {
            step = j;
            max_step = ny;
            e = on_x0 ? (on_z0 ? 4 : 6) : (on_z0 ? 5 : 7);
        } else {
            step = k;
            max_step = nz;
            e = on_x0 ? (on_y0 ? 8 : 11) : (on_y0 ? 9 : 10);
        }

        const auto [edge_idx, is_reversed] = bt.edges[e];
        const auto &edge = edges_[edge_idx];
        const std::size_t interior_idx = is_reversed ? (max_step - step - 1) : (step - 1);
        return edge.global_start_id + interior_idx;
    }

    // 3. Macro face interior.
    if (bnd_count == 1) {
        std::size_t f = 0;
        std::size_t u = 0;
        std::size_t v = 0;
        if (on_z0) {
            f = 0;
            u = i;
            v = j;
        } else if (on_z1) {
            f = 5;
            u = i;
            v = j;
        } else if (on_y0) {
            f = 1;
            u = i;
            v = k;
        } else if (on_y1) {
            f = 3;
            u = i;
            v = k;
        } else if (on_x0) {
            f = 4;
            u = j;
            v = k;
        } else {
            f = 2;
            u = j;
            v = k;
        }

        const auto &ref = bt.faces[f];
        const auto &face = faces_[ref.index];
        if (ref.orient.swap_uv)
            std::swap(u, v);
        if (ref.orient.reverse_u)
            u = face.cells_u - u;
        if (ref.orient.reverse_v)
            v = face.cells_v - v;
        return face.global_start_id + (v - 1) * (face.cells_u - 1) + (u - 1);
    }

    // 4. Block volume interior.
    const std::uint64_t v_idx = static_cast<std::uint64_t>(k - 1) * (nx - 1) * (ny - 1) +
                                static_cast<std::uint64_t>(j - 1) * (nx - 1) +
                                static_cast<std::uint64_t>(i - 1);
    return bt.vol_start_id + v_idx;
}

const MacroTopology::NodeRange &MacroTopology::find_node_range(std::uint64_t id) const noexcept {
    auto it = std::upper_bound(node_ranges_.begin(), node_ranges_.end(), id,
                               [](std::uint64_t value, const NodeRange &r) { return value < r.first; });
    mpi::require(it != node_ranges_.begin(), "Node ID is outside topology ranges");
    --it;
    mpi::require(id - it->first < it->count, "Node ID is outside topology ranges");
    return *it;
}

Vec3 MacroTopology::evaluate_node_coord(std::uint64_t global_node_id,
                                        const GeneratorConfig &config) const noexcept {
    mpi::require(global_node_id > 0 && global_node_id <= total_nodes_, "Node ID is out of bounds");
    if (global_node_id <= num_macro_vertices_)
        return config.vertices[global_node_id - 1];

    const auto &r = find_node_range(global_node_id);
    std::uint64_t q = global_node_id - r.first;
    if (r.reversed)
        q = r.count - 1 - q;
    const std::size_t i = r.origin[0] + static_cast<std::size_t>(q % r.shape[0]);
    q /= r.shape[0];
    const std::size_t j = r.origin[1] + static_cast<std::size_t>(q % r.shape[1]);
    const std::size_t k = r.origin[2] + static_cast<std::size_t>(q / r.shape[1]);

    const auto &bt = blocks_[r.block_idx];
    const auto geom = make_block_geometry(r.block_idx, config);
    return TFI::interpolate_block(geom, bt.dist_x[i], bt.dist_y[j], bt.dist_z[k]);
}

void MacroTopology::evaluate_node_coords(std::uint64_t first_node_id, std::size_t count,
                                         const GeneratorConfig &config, double *x, double *y,
                                         double *z) const noexcept {
    if (count == 0)
        return;
    mpi::require(x && y && z, "Coordinate output buffers must be non-null");
    mpi::require(first_node_id > 0 && first_node_id <= total_nodes_ &&
                     count <= total_nodes_ - first_node_id + 1,
                 "Coordinate interval is out of bounds");

    std::size_t out = 0;
    while (out < count && first_node_id <= num_macro_vertices_) {
        const auto &p = config.vertices[first_node_id - 1];
        x[out] = p.x;
        y[out] = p.y;
        z[out] = p.z;
        ++first_node_id;
        ++out;
    }
    if (out == count)
        return;

    // One binary search per batch, then step sequentially through adjacent descriptors.
    const NodeRange *range = &find_node_range(first_node_id);
    while (out < count) {
        const auto &r = *range;
        const auto &bt = blocks_[r.block_idx];
        const auto geom = make_block_geometry(r.block_idx, config);
        const std::uint64_t offset = first_node_id - r.first;
        const std::size_t span =
            static_cast<std::size_t>(std::min<std::uint64_t>(count - out, r.count - offset));
        std::uint64_t q = r.reversed ? (r.count - 1 - offset) : offset;
        std::size_t i = static_cast<std::size_t>(q % r.shape[0]);
        q /= r.shape[0];
        std::size_t j = static_cast<std::size_t>(q % r.shape[1]);
        std::size_t k = static_cast<std::size_t>(q / r.shape[1]);

        for (std::size_t t = 0; t < span; ++t, ++out) {
            const auto p = TFI::interpolate_block(geom, bt.dist_x[r.origin[0] + i],
                                                  bt.dist_y[r.origin[1] + j],
                                                  bt.dist_z[r.origin[2] + k]);
            x[out] = p.x;
            y[out] = p.y;
            z[out] = p.z;
            if (!r.reversed) {
                if (++i == r.shape[0]) {
                    i = 0;
                    if (++j == r.shape[1]) {
                        j = 0;
                        ++k;
                    }
                }
            } else {
                if (i > 0) {
                    --i;
                } else {
                    i = r.shape[0] - 1;
                    if (j > 0) {
                        --j;
                    } else {
                        j = r.shape[1] - 1;
                        if (k > 0)
                            --k;
                    }
                }
            }
        }
        first_node_id += span;
        ++range;
    }
}

void MacroTopology::get_cell_block_and_ijk(std::uint64_t global_cell_id, std::size_t &block_idx,
                                           std::size_t &i, std::size_t &j, std::size_t &k) const noexcept {
    mpi::require(global_cell_id < total_cells_, "Cell ID must be zero-based and within the mesh");
    auto it = std::upper_bound(cell_offsets_.begin(), cell_offsets_.end(), global_cell_id);
    block_idx = static_cast<std::size_t>(std::distance(cell_offsets_.begin(), it) - 1);

    const std::uint64_t local_c = global_cell_id - cell_offsets_[block_idx];
    const auto &bt = blocks_[block_idx];
    const std::size_t nx = bt.dist_x.size() - 1;
    const std::size_t ny = bt.dist_y.size() - 1;

    k = static_cast<std::size_t>(local_c / (nx * ny));
    j = static_cast<std::size_t>((local_c % (nx * ny)) / nx);
    i = static_cast<std::size_t>(local_c % nx);
}

std::array<std::uint64_t, 8> MacroTopology::get_block_cell_nodes(std::size_t b, std::size_t i, std::size_t j,
                                                                 std::size_t k) const noexcept {
    mpi::require(b < blocks_.size(), "Block index is out of bounds");
    const auto &bt = blocks_[b];
    mpi::require(i < bt.dist_x.size() - 1 && j < bt.dist_y.size() - 1 && k < bt.dist_z.size() - 1,
                 "Block cell index is out of bounds");

    std::array<std::uint64_t, 8> nodes{};
    for (std::size_t corner = 0; corner < nodes.size(); ++corner) {
        const auto &offset = hex::corners[corner];
        nodes[corner] = get_node_id(b, i + offset[0], j + offset[1], k + offset[2]);
    }
    return nodes;
}

std::array<std::uint64_t, 8> MacroTopology::get_cell_nodes(std::uint64_t global_cell_id) const noexcept {
    std::size_t b = 0, i = 0, j = 0, k = 0;
    get_cell_block_and_ijk(global_cell_id, b, i, j, k);
    return get_block_cell_nodes(b, i, j, k);
}

} // namespace krona::mesh::generation
