#pragma once

#include <krona/execution/utils.hpp>
#include <krona/mpi/error.hpp>
#include <krona/mpi/communicator.hpp>
#include <krona/mpi/context.hpp>
#include <krona/mpi/datatype.hpp>
#include <krona/fields/fields_view.hpp>
#include <krona/fields/component.hpp>
#include <krona/halo/detail/types.hpp>
#include <krona/mesh/host/halo_plan.hpp>
#include <krona/mesh/device/mesh_view.hpp>

#include <algorithm>
#include <limits>
#include <vector>
#include <utility>
#include <type_traits>

namespace krona::halo {

namespace detail {

/// @brief Kokkos kernel that packs owned values into a send buffer or unpacks received ghost values.
/// @tparam Packing True to pack owned cells for sending; false to write received ghost cells.
/// @tparam UnitStride True when every registered component has stride 1 between neighboring cells.
/// @tparam ComponentView View of ComponentDescriptor entries (pointer and stride) for each component.
/// @tparam MapView View mapping each buffer slot to a local cell ID.
/// @tparam PeerView View mapping each slot to its neighbor index in `segments`.
/// @tparam SegmentView View holding each neighbor's offset and cell count in the map.
/// @tparam BufferView Rank-1 view storing the packed values for this direction.
template<bool Packing, bool UnitStride, class ComponentView, class MapView,
         class PeerView, class SegmentView, class BufferView>
struct TransferKernel {
    ComponentView fields; ///< Pointers and strides of the registered components.
    MapView map;          ///< Maps each send or receive slot to a local cell ID.
    PeerView peers;       ///< Maps each slot to its neighbor index in segments.
    SegmentView segments; ///< Offset and cell count for each neighbor's slice.
    BufferView buffer;    ///< Packed message buffer for this direction.
    std::size_t width;    ///< Number of registered scalar components.

    /// @brief Copies one scalar value between field storage and the packed buffer.
    /// @param c Component index in [0, width).
    /// @param i Slot index in the send or receive map.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t c, std::size_t i) const {
        // Look up the component, neighbor slice, and local cell for this slot.
        const auto field = fields(c);
        const auto segment = segments(peers(i));
        const std::size_t cell = static_cast<std::size_t>(map(i));

        // Each neighbor gets its own message, with values grouped by component inside it:
        // skip earlier neighbors, then earlier components, then earlier cells of this component.
        const auto offset = segment.offset * width + c * segment.count + (i - segment.offset);

        // Components can be strided (for example, one component of an AoS vector).
        const auto field_index = UnitStride ? cell : cell * field.stride;
        if constexpr (Packing) buffer(offset) = field.data[field_index];
        else field.data[field_index] = buffer(offset);
    }
};

} // namespace detail

/// @brief Chooses which memory MPI reads from and writes to for packed messages.
enum class Transfer {
    HostStaged,  ///< Always pass host buffers to MPI, copying to/from device memory when needed.
    DeviceDirect ///< Pass device packed buffers straight to MPI (requires GPU-aware MPI).
};

/// @brief Exchanges registered ghost-cell values with neighbor ranks using one packed message per neighbor.
/// @tparam T Non-const scalar type shared by all registered components; must have an `mpi::datatype<T>()` mapping.
/// @tparam Exec Kokkos execution space used for packing, unpacking, and copies. Its memory space holds the packed buffers.
/// @details Typical flow: register components, call prepare() once, then call exchange() (or start()/finish_async()/wait())
/// on each step. Keep the mesh maps, fields, communicator, MPI, and Kokkos alive until this object is destroyed.
template<class T = StorageReal, class Exec = execution::ExecutionSpace>
class Exchange {
    static_assert(!std::is_const_v<T>);
    using value_type = T;
    using memory_space = typename Exec::memory_space;
    using device_type = Kokkos::Device<Exec, memory_space>;
    using buffer_type = Kokkos::View<T*, Kokkos::LayoutRight, device_type>;
    using host_buffer_type = Kokkos::View<T*, Kokkos::LayoutRight, typename detail::StagingSpace<Exec>::type>;
    using component_type = fields::ComponentDescriptor<T, memory_space>;
    using components_type = Kokkos::View<component_type*, device_type>;
    using segments_type = Kokkos::View<detail::Segment*, device_type>;
    using peers_type = Kokkos::View<int*, device_type>;
    using map_type = mesh::device::detail::MeshArray<LocalIndex, memory_space, false>;
    using policy_type = Kokkos::MDRangePolicy<Exec,
                        Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>,
                        Kokkos::IndexType<std::size_t>>;
    static constexpr bool host_memory = std::is_same_v<memory_space, Kokkos::HostSpace>;

    // MPI transfers and ghost-cell unpacking finish at separate times.
    /// @brief Tracks where the current exchange round is.
    enum class State {
        Idle,          ///< Nothing in flight; safe to start a new exchange.
        Communicating, ///< MPI sends and receives have been posted by start().
        Unpacking      ///< MPI is done; receive copy/unpack kernel is still queued on exec_.
    };

    /// @brief Bookkeeping for one neighbor rank.
    struct Peer {
        int rank = 0;                         ///< Neighbor rank in comm_.
        detail::Segment send, recv;           ///< Cell ranges in the send and receive maps.
        int send_values = 0, recv_values = 0; ///< Number of scalar values passed to MPI_Isend and MPI_Irecv.
    };

public:
    /// @brief Creates an exchanger that borrows the mesh's halo maps and copies the neighbor layout.
    /// @param mesh Mesh view built with MeshData::Halo; provides the send/receive cell ID maps.
    /// @param plan Host halo plan from the same mesh storage. Offsets are in cells and are copied here.
    /// @param comm Active MPI communicator matching the ranks in `plan`.
    /// @param tag MPI tag used by all ranks in this exchange group.
    /// @param exec Execution-space instance used for setup copies, packing, unpacking, and staging.
    /// @param transfer Where MPI buffers live. Defaults to Transfer::HostStaged.
    Exchange(mesh::device::MeshView<memory_space> mesh, mesh::host::HaloPlanView plan,
             mpi::CommView comm, int tag, Exec exec, Transfer transfer = Transfer::HostStaged)
        : exec_(exec), comm_(comm), tag_(tag), transfer_(transfer),
          n_own_(mesh.sizes.n_own), n_cells_(mesh.sizes.n_cells),
          send_map_(mesh.halo.send_owned_local), recv_map_(mesh.halo.recv_ghost_local) {
        execution::require_kokkos();
        mpi::require(mpi::is_active(), "Halo requires active MPI and a valid communicator");
        mpi::require(mesh.has(mesh::device::MeshData::Halo), "Halo maps were not selected");
        mpi::require(n_own_ >= 0 && n_cells_ >= n_own_, "Halo: invalid cell counts");
        mpi::require(transfer == Transfer::HostStaged || transfer == Transfer::DeviceDirect, "Halo: invalid transfer mode");

        int size = comm_.size(), flag = 0;
        int* tag_limit = nullptr;
        mpi::check(MPI_Comm_get_attr(comm_.native(), MPI_TAG_UB, &tag_limit, &flag), "MPI_Comm_get_attr");
        // MPI guarantees predefined attributes like MPI_TAG_UB on MPI_COMM_WORLD.
        if (flag == 0)
            mpi::check(MPI_Comm_get_attr(MPI_COMM_WORLD, MPI_TAG_UB, &tag_limit, &flag),
                       "MPI_Comm_get_attr(MPI_COMM_WORLD)");
        mpi::require(flag != 0 && tag_limit != nullptr && tag >= 0 && tag <= *tag_limit,
                     "Halo: tag is outside the communicator's valid range");

        const std::size_t count = plan.n_neighbors();
        mpi::require(count <= static_cast<std::size_t>(std::numeric_limits<int>::max() / 2),
                     "Halo: too many MPI requests");
        mpi::require_offsets(plan.send_offsets, count, send_map_.extent(0));
        mpi::require_offsets(plan.recv_offsets, count, recv_map_.extent(0));

        // Copy each neighbor's map slice so the host plan view does not need to stay alive.
        peers_.reserve(count);
        std::vector<int> ranks;
        ranks.reserve(count);
        for (std::size_t p = 0; p < count; ++p) {
            const int rank = plan.nb_ranks[p];
            mpi::require(rank >= 0 && rank < size, "Halo: peer rank is outside communicator");
            ranks.push_back(rank);
            peers_.push_back({rank, {plan.send_offsets[p], plan.send_count(p)},
                                    {plan.recv_offsets[p], plan.recv_count(p)}, 0, 0});
        }
        std::sort(ranks.begin(), ranks.end());
        mpi::require(std::adjacent_find(ranks.begin(), ranks.end()) == ranks.end(), "Halo: duplicate peer rank");
        datatype_ = mpi::datatype<T>();
    }

    Exchange(const Exchange&) = delete;
    Exchange& operator=(const Exchange&) = delete;
    Exchange(Exchange&&) = delete;
    Exchange& operator=(Exchange&&) = delete;

    /// @brief Waits for any in-flight MPI or unpack work before freeing buffers.
    ~Exchange() { if (state_ != State::Idle) wait(); }

    /// @brief Registers all components of a writable field, in order (0..N-1).
    /// @tparam N Number of components per cell (for example, 3 for velocity).
    /// @tparam Space Kokkos memory space of the field; must be accessible from `Exec`.
    /// @tparam Layout Kokkos layout of the field, used to get each component's stride.
    /// @param field Field indexed by local cell ID, covering at least all owned and ghost cells.
    template<int N, class Space, class Layout>
    void add_field(fields::FieldView<T, N, Space, Layout> field) {
        static_assert(Kokkos::SpaceAccessibility<Exec, Space>::accessible, "Execution space cannot access this field");

        mpi::require(!prepared_, "Halo: registration is closed after prepare");
        mpi::require(field.size() >= static_cast<std::size_t>(n_cells_),
                     "Halo fields must contain all owned and ghost cells");

        for (int c = 0; c < N; ++c) add_component(field.component(c));
    }

    /// @brief Registers all components of a pack in pack order.
    /// @tparam Pack Homogeneous ComponentPack of mutable `T` values accessible from `Exec`.
    /// @param pack Component pack indexed by local cell ID, covering at least all owned and ghost cells.
    /// @details Neighbor ranks must register the same components in the same order.
    template<class Pack>
    void add_pack(const Pack& pack) {
        static_assert(Pack::components > 0);
        static_assert(Pack::homogeneous, "Halo: one exchange requires a homogeneous component pack");
        static_assert(std::is_same_v<typename Pack::value_type, T>, "Halo: pack must be mutable and match the exchange scalar type");
        static_assert(Kokkos::SpaceAccessibility<Exec, typename Pack::memory_space>::accessible, "Halo: execution space cannot access this pack");

        mpi::require(!prepared_, "Halo: registration is closed after prepare");
        mpi::require(pack.size() >= static_cast<std::size_t>(n_cells_),
                     "Halo: pack must contain all owned and ghost cells");

        add_pack_impl(pack, std::make_index_sequence<Pack::components>{});
    }

    /// @brief Registers one writable scalar component per cell (unit-stride or strided).
    /// @tparam View Rank-1 Kokkos view of mutable `T` values accessible from `Exec`.
    /// @param component View covering at least all owned and ghost cells. Must stay alive while this exchanger exists.
    template<class View>
    void add_component(View component) {
        static_assert(Kokkos::is_view<View>::value && View::rank == 1);
        static_assert(std::is_same_v<typename View::value_type, T>);
        static_assert(Kokkos::SpaceAccessibility<Exec, typename View::memory_space>::accessible);

        mpi::require(!prepared_, "Halo: registration is closed after prepare");
        mpi::require(component.extent(0) >= static_cast<std::size_t>(n_cells_),
                     "Halo components must contain all owned and ghost cells");

        const component_type descriptor{component.data(), component.stride(0)};
        if (component.extent(0) != 0) {
            mpi::require(descriptor.data != nullptr && descriptor.stride != 0,
                         "Halo: component requires valid storage and a positive stride");
            for (const auto& previous : registered_)
                mpi::require(previous.data != descriptor.data, "Halo: duplicate field component");
        }
        registered_.push_back(descriptor);
        unit_stride_ = unit_stride_ && descriptor.stride == 1;
    }

    /// @brief Validates the maps, allocates reusable buffers, and locks registration.
    /// @details Call once after registering at least one component (even on ranks with no neighbors).
    /// Waits for setup copies on execution_space() before returning.
    void prepare() {
        mpi::require(!prepared_, "Halo: prepare was already called");
        mpi::require(!registered_.empty(), "Halo: register at least one field");
        const auto width = registered_.size();
        const auto send_values = mpi::checked_product(send_map_.extent(0), width);
        const auto recv_values = mpi::checked_product(recv_map_.extent(0), width);
        static_cast<void>(mpi::checked_product(send_values, sizeof(T)));
        static_cast<void>(mpi::checked_product(recv_values, sizeof(T)));

        // Convert cell counts to scalar counts for MPI_Isend and MPI_Irecv.
        for (auto& peer : peers_) {
            const auto send = mpi::checked_product(peer.send.count, width);
            const auto recv = mpi::checked_product(peer.recv.count, width);
            const std::size_t limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
            mpi::require(send <= limit && recv <= limit,
                         "Halo: peer payload exceeds MPI-3 int count; split the group");
            peer.send_values = static_cast<int>(send);
            peer.recv_values = static_cast<int>(recv);
        }

        // Check map indices on the host; device maps are copied to temporary mirrors first.
        auto send_host = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, Kokkos::HostSpace{}, send_map_);
        auto recv_host = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, Kokkos::HostSpace{}, recv_map_);

        execution::complete(exec_, [&] {
            if constexpr (!host_memory) {
                Kokkos::deep_copy(exec_, send_host, send_map_);
                Kokkos::deep_copy(exec_, recv_host, recv_map_);
            }
        });
        for (std::size_t i = 0; i < send_host.extent(0); ++i)
            mpi::require(send_host(i) >= 0 && send_host(i) < n_own_, "Halo: send map must reference owned cells");

        // Two receive slots targeting the same ghost would race in the unpack kernel.
        std::vector<LocalIndex> destinations;
        destinations.reserve(recv_host.extent(0));
        for (std::size_t i = 0; i < recv_host.extent(0); ++i) {
            mpi::require(recv_host(i) >= n_own_ && recv_host(i) < n_cells_, "Halo: receive map must reference ghost cells");
            destinations.push_back(recv_host(i));
        }
        std::sort(destinations.begin(), destinations.end());
        mpi::require(std::adjacent_find(destinations.begin(), destinations.end()) == destinations.end(),
                     "Halo: receive map contains duplicate ghost cells");

        // Allocate packed send/receive buffers in Exec's memory space (and host staging if needed).
        send_ = buffer_type(Kokkos::view_alloc(exec_, Kokkos::WithoutInitializing, "halo/send"), send_values);
        recv_ = buffer_type(Kokkos::view_alloc(exec_, Kokkos::WithoutInitializing, "halo/recv"), recv_values);
        if constexpr (!host_memory) {
            if (transfer_ == Transfer::HostStaged) {
                send_host_ = host_buffer_type(Kokkos::view_alloc(Kokkos::WithoutInitializing,
                                              "halo/send_host"), send_values);
                recv_host_ = host_buffer_type(Kokkos::view_alloc(Kokkos::WithoutInitializing,
                                              "halo/recv_host"), recv_values);
            }
        }
        // Upload component descriptors and build lookup tables for the pack/unpack kernels.
        components_ = components_type(Kokkos::view_alloc(exec_, Kokkos::WithoutInitializing,
                                      "halo/components"), width);
        auto components_host = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, components_);
        for (std::size_t c = 0; c < width; ++c) components_host(c) = registered_[c];
        execution::complete(exec_, [&] {
            Kokkos::deep_copy(exec_, components_, components_host);
            make_segments(send_segments_, send_peers_, true);
            make_segments(recv_segments_, recv_peers_, false);
            requests_.assign(peers_.size() * 2, MPI_REQUEST_NULL);
        });
        prepared_ = true;
    }

    /// @brief Starts an exchange: posts receives, packs owned cells, and posts sends.
    /// @details If there is outgoing data, waits for packing (and device-to-host staging, if used)
    /// before calling MPI_Isend. If a previous unpack is still pending, waits for it first.
    /// Any kernel writing to the registered fields on a different execution-space instance must finish beforehand.
    void start() {
        mpi::require(prepared_, "Halo: prepare must precede start");
        mpi::require(state_ != State::Communicating, "Halo: exchange is already active");
        if (state_ == State::Unpacking) wait(); // Previous unpack may still be reading the receive buffer.
        state_ = State::Communicating;
        mpi::guarded([&](){
            // Post receives first so neighbors can start sending while we pack.
            for (std::size_t p = 0; p < peers_.size(); ++p) {
                const auto& peer = peers_[p];
                if (peer.recv_values == 0) continue;
                mpi::check(MPI_Irecv(recv_pointer() + peer.recv.offset * registered_.size(),
                    peer.recv_values, datatype_, peer.rank, tag_,
                    comm_.native(), &requests_[p]), "MPI_Irecv");
            }

            if (send_.extent(0) != 0) {
                if (unit_stride_) pack<true>(); else pack<false>();
                if constexpr (!host_memory)
                    if (transfer_ == Transfer::HostStaged) Kokkos::deep_copy(exec_, send_host_, send_);
                // MPI reads the send buffer directly, so packing and staging must finish first.
                exec_.fence("KRONA halo: send buffer ready for MPI");
            }

            // Offset into the packed send buffer is measured in scalar values.
            for (std::size_t p = 0; p < peers_.size(); ++p) {
                const auto& peer = peers_[p];
                if (peer.send_values == 0) continue;
                mpi::check(MPI_Isend(send_pointer() + peer.send.offset * registered_.size(),
                     peer.send_values, datatype_, peer.rank, tag_,
                     comm_.native(), &requests_[peers_.size() + p]), "MPI_Isend");
            }
        });
    }

    /// @brief Waits for all MPI sends and receives to finish, then queues unpacking into ghost cells.
    /// @details Blocks for MPI, then launches receive staging (if used) and the unpack kernel on execution_space().
    /// Later kernels queued on the same instance see the updated ghosts automatically.
    /// Call wait() before reading ghosts on the host or from another execution-space instance.
    void finish_async() {
        mpi::require(state_ == State::Communicating, "Halo: no active MPI exchange");
        mpi::guarded([&](){
            // Wait until MPI is done writing into the receive buffer before staging or unpacking.
            if (!requests_.empty())
                mpi::check(MPI_Waitall(static_cast<int>(requests_.size()), requests_.data(),
                           MPI_STATUSES_IGNORE), "MPI_Waitall");

            if (recv_.extent(0) != 0) {
                state_ = State::Unpacking;
                // Queue the host-to-device copy before unpacking so the kernel reads the new values.
                if constexpr (!host_memory)
                    if (transfer_ == Transfer::HostStaged) Kokkos::deep_copy(exec_, recv_, recv_host_);
                if (unit_stride_) unpack<true>(); else unpack<false>();
            } else state_ = State::Idle;
        });
    }

    /// @brief Finishes any active MPI requests and waits for ghost unpacking to complete.
    /// @details Does nothing if the exchanger is already idle; only fences execution_space() when unpacking ran.
    void wait() {
        if (state_ == State::Communicating) finish_async();
        if (state_ == State::Unpacking) {
            mpi::guarded([&](){exec_.fence("KRONA halo: ghost values ready");});
            state_ = State::Idle;
        }
    }

    /// @brief Runs a blocking exchange (start() followed by wait()).
    void exchange() { start(); wait(); }

    /// @brief Returns how many scalar components are registered (a 3D vector counts as 3).
    /// @return Total number of registered scalar components.
    [[nodiscard]] std::size_t component_count() const noexcept { return registered_.size(); }

    /// @brief Returns the execution-space instance used by this exchanger.
    /// @return Const reference to the instance; queue dependent kernels here after finish_async().
    [[nodiscard]] const Exec& execution_space() const noexcept { return exec_; }

    /// @brief Reports whether an exchange round is still communicating or unpacking.
    /// @return True if state is not Idle.
    /// @details Checks local bookkeeping only; does not poll MPI or test device completion.
    /// Call finish_async() to complete MPI, or wait() to return to Idle.
    [[nodiscard]] bool pending() const noexcept { return state_ != State::Idle; }

private:
    // Execution, communicator, and transfer settings.
    Exec exec_;                                   ///< Execution space for setup, pack/unpack kernels, and staging.
    mpi::CommView comm_;                          ///< Borrowed MPI communicator matching the neighbor ranks.
    int tag_;                                     ///< MPI tag shared across all ranks in this exchange group.
    Transfer transfer_;                           ///< Whether MPI uses host staging or device buffers directly.
    MPI_Datatype datatype_ = MPI_DATATYPE_NULL;   ///< Cached MPI datatype for T.

    // Borrowed mesh sizes and local cell maps.
    LocalIndex n_own_, n_cells_;                  ///< Number of owned cells and total cells (owned + ghost).
    map_type send_map_, recv_map_;                ///< Borrowed maps of owned cells to send and ghost slots to fill.

    // Host-side neighbor info and MPI requests.
    std::vector<Peer> peers_;                     ///< Neighbor ranks, map slices, and scalar message counts.
    std::vector<component_type> registered_;      ///< Components registered before prepare() uploads them.
    std::vector<MPI_Request> requests_;           ///< Active MPI_Irecv and MPI_Isend handles.

    // Device-accessible lookup tables and packed buffers.
    components_type components_;                  ///< Component descriptors uploaded for TransferKernel.
    segments_type send_segments_, recv_segments_; ///< Per-neighbor map slices for packing and unpacking.
    peers_type send_peers_, recv_peers_;          ///< Maps each buffer slot to its neighbor index.
    buffer_type send_, recv_;                     ///< Packed send and receive buffers in Exec::memory_space.
    host_buffer_type send_host_, recv_host_;      ///< Host staging buffers (used when HostStaged runs on a device space).

    // State flags.
    bool prepared_ = false, unit_stride_ = true;  ///< True after prepare(); true if every component has stride 1.
    State state_ = State::Idle;                   ///< Current phase of the exchange round.

    /// @brief Builds the per-neighbor segment table and slot-to-neighbor lookup for one direction.
    /// @param segments Output view storing each neighbor's offset and cell count.
    /// @param lookup Output view mapping each slot in the map to its neighbor index.
    /// @param sending True to build the send tables; false for the receive tables.
    void make_segments(segments_type& segments, peers_type& lookup, bool sending) {
        segments = segments_type(Kokkos::view_alloc(exec_, Kokkos::WithoutInitializing,
                                 "halo/segments"), peers_.size());
        lookup = peers_type(Kokkos::view_alloc(exec_, Kokkos::WithoutInitializing, "halo/slot_peers"),
                            sending ? send_map_.extent(0) : recv_map_.extent(0));
        auto segment_host = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, segments);
        auto lookup_host = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, lookup);

        // Map each slot straight to its neighbor index so the kernel can compute its buffer offset in O(1).
        for (std::size_t p = 0; p < peers_.size(); ++p) {
            const auto segment = sending ? peers_[p].send : peers_[p].recv;
            segment_host(p) = segment;
            for (std::size_t i = segment.offset; i < segment.offset + segment.count; ++i)
                lookup_host(i) = static_cast<int>(p);
        }

        // Wait for the uploads before the temporary host mirrors go out of scope.
        execution::complete(exec_, [&] {
            Kokkos::deep_copy(exec_, segments, segment_host);
            Kokkos::deep_copy(exec_, lookup, lookup_host);
        });
    }

    /// @brief Returns the send buffer pointer to pass to MPI_Isend.
    /// @return Device buffer pointer for host memory or DeviceDirect; host staging pointer otherwise.
    T* send_pointer() const noexcept {
        if constexpr (host_memory) return send_.data();
        else return transfer_ == Transfer::DeviceDirect ? send_.data() : send_host_.data();
    }

    /// @brief Returns the receive buffer pointer to pass to MPI_Irecv.
    /// @return Device buffer pointer for host memory or DeviceDirect; host staging pointer otherwise.
    T* recv_pointer() const noexcept {
        if constexpr (host_memory) return recv_.data();
        else return transfer_ == Transfer::DeviceDirect ? recv_.data() : recv_host_.data();
    }

    /// @brief Registers every component in a pack using its compile-time index sequence.
    /// @tparam Pack Homogeneous ComponentPack of mutable `T` values.
    /// @tparam I Component indices `0, 1, ..., Pack::components - 1`.
    /// @param pack Pack whose components are registered in order.
    template<class Pack, std::size_t... I>
    void add_pack_impl(const Pack& pack, std::index_sequence<I...>) {
        (add_component(pack.template component<I>()), ...);
    }

    /// @brief Launches the kernel that packs owned cell values into `send_`.
    /// @tparam UnitStride True when every registered component has stride 1.
    template<bool UnitStride>
    void pack() {
        const auto width = registered_.size();
        using Kernel = detail::TransferKernel<true, UnitStride, components_type, map_type, peers_type, segments_type, buffer_type>;
        // Walk consecutive slots in the inner dimension, with one component per tile.
        Kokkos::parallel_for("halo/pack", policy_type(exec_, {0, 0}, {width, send_map_.extent(0)}, {1, 128}),
            Kernel{components_, send_map_, send_peers_, send_segments_, send_, width});
    }

    /// @brief Launches the kernel that writes received values from `recv_` into ghost cells.
    /// @tparam UnitStride True when every registered component has stride 1.
    template<bool UnitStride>
    void unpack() {
        const auto width = registered_.size();
        using Kernel = detail::TransferKernel<false, UnitStride, components_type, map_type, peers_type, segments_type, buffer_type>;
        Kokkos::parallel_for("halo/unpack", policy_type(exec_, {0, 0}, {width, recv_map_.extent(0)}, {1, 128}),
            Kernel{components_, recv_map_, recv_peers_, recv_segments_, recv_, width});
    }
};

} // namespace krona::halo