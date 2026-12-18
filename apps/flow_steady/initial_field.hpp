#pragma once

#include "cli.hpp"
#include "../field_snapshot.hpp"

#include <krona/flow/primitive.hpp>
#include <krona/solvers/flow/initial_state.hpp>

#include <Kokkos_MathematicalFunctions.hpp>

#include <array>
#include <limits>

namespace krona::apps::flow_steady {

/// @brief Defines the initial primitive field at an owned cell centre.
template<class Real>
struct InitialField {
    Case problem;
    flow::Primitive<Real, true> reference;

    KOKKOS_INLINE_FUNCTION auto operator()(Real x, Real /*y*/, Real /*z*/) const {
        auto state = reference;
        if (problem == Case::channel) {
            // A pressure perturbation inside the example's unit-length channel.
            const Real coordinate = (x - Real{1} / Real{2}) * Real{8};
            state.pressure *= Real{1} + Kokkos::exp(-coordinate * coordinate) / Real{20};
        }

        // Customize Case::custom here to use other spatial initial conditions.
        return state;
    }
};

/// @brief Loads owned primitives and reconstructs both flow state packs with the current EOS.
/// @tparam Exec Execution space used by the state fields.
/// @tparam Conserved Pack of owned conservative values to initialize.
/// @tparam Primitives Pack of primitive values including the owned prefix.
/// @tparam EOS Equation of state used for the conversion.
/// @param exec Execution instance used to upload and initialize the fields.
/// @param path Decomposition-bound HDF5 snapshot.
/// @param block Local mesh block layout.
/// @param comm Communicator shared by the snapshot readers.
/// @param conserved Writable owned conserved values.
/// @param primitives Writable primitive values.
/// @param eos Equation of state shared with the solver.
/// @return Physical metadata stored in the snapshot.
template<class Exec, class Conserved, class Primitives, class EOS>
io::solver_fields::Step initialize_from_snapshot(const Exec& exec, const std::filesystem::path& path,
                                                 const io::solver_mesh::BlockLayout& block, mpi::CommView comm,
                                                 Conserved conserved, Primitives primitives, EOS eos) {
    using Real = typename Conserved::value_type;
    using Values = Kokkos::View<Real*, typename Exec::memory_space>;
    const auto count = conserved.size();
    mpi::require(count <= std::numeric_limits<std::size_t>::max() / 3, "Steady flow: initial velocity is too large");
    const Values pressure(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "flow_initial/pressure"), count);
    const Values velocity(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "flow_initial/velocity"), 3 * count);
    const Values temperature(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "flow_initial/temperature"), count);
    auto p = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, pressure);
    auto u = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, velocity);
    auto t = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, temperature);
    const std::array fields{
        InitialSnapshotField<Real>{"pressure", 1, {p.data(), p.extent(0)}},
        InitialSnapshotField<Real>{"velocity", 3, {u.data(), u.extent(0)}},
        InitialSnapshotField<Real>{"temperature", 1, {t.data(), t.extent(0)}},
    };
    const auto step = read_initial_snapshot<Real>(path, block, comm, fields);
    Kokkos::deep_copy(exec, pressure, p);
    Kokkos::deep_copy(exec, velocity, u);
    Kokkos::deep_copy(exec, temperature, t);
    solvers::flow::initialize_from_primitive(exec, conserved, primitives, eos, KOKKOS_LAMBDA(std::size_t cell) {
        return flow::Primitive<Real, true>{pressure(cell),
            {velocity(3 * cell), velocity(3 * cell + 1), velocity(3 * cell + 2)}, temperature(cell)};
    });
    return step;
}

} // namespace krona::apps::flow_steady
