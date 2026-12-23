#include <harness/runner.hpp>
#include <harness/snapshot.hpp>

#include <krona/numerics/reconstruction/reconstruction.hpp>

#include <array>

namespace {
using namespace krona;
namespace rec = numerics::reconstruction;
using test::Exec;
using Space = Exec::memory_space;
using Policy = Kokkos::RangePolicy<Exec>;

/// @brief Reads one prepared QUICK record per face point and side.
struct PreparedQuick {
    using memory_space = Space;
    Kokkos::View<const rec::ThreePointStencil<double>*, Space> sides;

    KOKKOS_INLINE_FUNCTION auto inner_side(rec::NoStencilData, rec::FacePoint<> point, rec::FaceSide side) const {
        return sides(2 * point.slot + (side == rec::FaceSide::Neighbour));
    }

    rec::StencilExtents inner_extents(rec::NoStencilData) const { return {5, 8}; }
};

/// @brief Supplies a physical trace whose only input is one donor value.
struct BoundaryCell {
    KOKKOS_INLINE_FUNCTION rec::CellSide boundary_side(rec::NoStencilData, rec::FacePoint<>) const {
        return {0};
    }

    rec::StencilExtents boundary_extents(rec::NoStencilData) const { return {1}; }
};

void prepared_stencils(const Exec& exec) {
    Kokkos::View<rec::ThreePointStencil<double>*, Space> sides("prepared sides", 4);
    Kokkos::View<double*, Space> values("cell and remote averages", 8);
    Kokkos::View<double**, Space> result("QUICK values", 2, 3);
    Kokkos::parallel_for("test/prepare_quick", Policy(exec, 0, 1), KOKKOS_LAMBDA(int) {
        // Means of 2 + 3x + x^2 in four unit-width cells with non-contiguous local indices.
        values(6) = 1.0 / 12.0;
        values(1) = 2.0 + 1.0 / 12.0;
        values(4) = 6.0 + 1.0 / 12.0;
        values(7) = 12.0 + 1.0 / 12.0;
        const Kokkos::Array<double, 3> variance{1.0 / 12.0, 1.0 / 12.0, 1.0 / 12.0};
        for (std::size_t slot = 0; slot < 2; ++slot) {
            const double target = 0.25 * static_cast<double>(slot + 1);
            sides(2 * slot) = rec::cell_average_quick_stencil(
                Kokkos::Array<std::size_t, 3>{6, 1, 4}, {-1.0, 0.0, 1.0}, variance, target);
            sides(2 * slot + 1) = rec::cell_average_quick_stencil(
                Kokkos::Array<std::size_t, 3>{7, 4, 1}, {2.0, 1.0, 0.0}, variance, target);
        }
    });

    const auto packed = fields::pack(values).as_const();
    const rec::FaceTraces traces{rec::Trace{PreparedQuick{sides}, rec::Quick{}},
                                 rec::Trace{BoundaryCell{}, rec::FirstOrder{}}};
    traces.validate_inner<Exec>(packed);
    traces.validate_boundary<Exec>(fields::pack(Kokkos::subview(values, std::pair{std::size_t{0}, std::size_t{1}})));
    Kokkos::parallel_for("test/quick_traces", Policy(exec, 0, 2), KOKKOS_LAMBDA(int i) {
        const rec::FacePoint<> point{0, {}, static_cast<std::size_t>(i)};
        const auto state = traces.inner_values<double>(packed, point);
        result(i, 0) = state.left[0];
        result(i, 1) = state.right[0];
        result(i, 2) = packed(4, 0) + traces.inner_increment<double>(packed, point, rec::FaceSide::Neighbour, 0);
    });
    const auto host = test::host_snapshot(exec, result);
    for (int i = 0; i < 2; ++i) {
        const double x = 0.25 * static_cast<double>(i + 1);
        const double exact = 2.0 + 3.0 * x + x * x;
        test::near(host(i, 0), exact, 1e-13, "QUICK owner state");
        test::near(host(i, 1), exact, 1e-13, "QUICK neighbour state");
        test::near(host(i, 2), exact, 1e-13, "QUICK neighbour correction");
    }
}

void reject_short_stencil(const Exec&) {
    Kokkos::View<double*, Space> values("missing distant sample", 7);
    const rec::FaceTraces traces{rec::Trace{PreparedQuick{}, rec::Quick{}},
                                 rec::Trace{BoundaryCell{}, rec::FirstOrder{}}};
    traces.validate_inner<Exec>(fields::pack(values));
    test::check(false, "a missing distant sample passed validation");
}

/// @brief Uses one sample for the bounds and two distinct points for the corrections.
struct CheckRows {
    KOKKOS_INLINE_FUNCTION std::size_t owned_cells() const { return 2; }
    KOKKOS_INLINE_FUNCTION std::size_t required_value_entries() const { return 5; }
    KOKKOS_INLINE_FUNCTION std::size_t sample_count(std::size_t) const { return 1; }
    KOKKOS_INLINE_FUNCTION std::size_t sample(std::size_t, std::size_t) const { return 4; }
    KOKKOS_INLINE_FUNCTION std::size_t point_count(std::size_t) const { return 2; }

    KOKKOS_INLINE_FUNCTION rec::PointSide<double> point(std::size_t cell, std::size_t i) const {
        return {cell, {i == 0 ? 0.5 : 2.0, 0.0, 0.0}};
    }
};

/// @brief Example of a whole-state formula used by the limiter and by scalar and state evaluation.
struct Coupled {
    template <class Real, class Values>
    KOKKOS_INLINE_FUNCTION auto increments(rec::PointSide<double> side, const Values& values) const {
        const auto x = static_cast<Real>(side.offset.x);
        return Kokkos::Array<Real, Values::components>{
            x * static_cast<Real>(values(side.cell, 1)), x * static_cast<Real>(values(side.cell, 0))};
    }
};

void coupled_limiter(const Exec& exec) {
    Kokkos::View<float*, Space> q("q", 5), first("first factor", 2);
    Kokkos::View<double*, Space> t("t", 5), second("second factor", 2), shared("shared factor", 2);
    Kokkos::View<double*, Space> state("limited state", 3);
    Kokkos::deep_copy(exec, first, -1.0f);
    Kokkos::deep_copy(exec, second, -1.0);
    Kokkos::parallel_for("test/coupled_samples", Policy(exec, 0, 1), KOKKOS_LAMBDA(int) {
        q(0) = 1.0f;
        t(0) = 2.0;
        q(4) = 2.0f;
        t(4) = 6.0;
    });
    const auto values = fields::pack(q, t).as_const();
    const auto factors = fields::pack(first, second);
    const rec::CellRange range{0, 1};
    rec::compute_limiters_async(exec, values, CheckRows{}, rec::PointChecks{Coupled{}}, factors,
                                rec::BarthJespersen{}, rec::Componentwise{}, range);
    rec::compute_limiters_async(exec, values, CheckRows{}, rec::PointChecks{Coupled{}}, fields::pack(shared),
                                rec::BarthJespersen{}, rec::SharedMinimum{}, range);
    const rec::Limited limited{Coupled{}, factors.as_const()};
    Kokkos::parallel_for("test/limited_state", Policy(exec, 0, 1), KOKKOS_LAMBDA(int) {
        const auto point = CheckRows{}.point(0, 1);
        const auto trace = rec::evaluate_side<double>(limited, point, values);
        state(0) = trace[0];
        state(1) = trace[1];
        state(2) = rec::evaluate_increment<double>(limited, point, values, 0);
    });

    const auto hstate = test::host_snapshot(exec, state);
    const auto hfirst = test::host_snapshot(exec, first);
    const auto hsecond = test::host_snapshot(exec, second);
    test::equal(hfirst(0), 0.25f, "second check point sets the first component factor");
    test::equal(hsecond(0), 1.0, "second component keeps its full increment");
    test::equal(hfirst(1), -1.0f, "untouched range in float output");
    test::equal(hsecond(1), -1.0, "untouched range in double output");
    test::equal(test::host_snapshot(exec, shared)(0), 0.25, "shared minimum");
    test::equal(hstate(0), 2.0, "limited state first component");
    test::equal(hstate(1), 4.0, "limited state second component");
    test::equal(hstate(2), 1.0, "scalar path through a whole-state formula");
}

struct Derivatives {
    KOKKOS_INLINE_FUNCTION rec::Vector<double> operator()(std::size_t, std::size_t) const { return {3, 0, 0}; }
};

struct Hessians {
    KOKKOS_INLINE_FUNCTION rec::SymmetricTensor<double> operator()(std::size_t, std::size_t) const {
        return {2, 0, 0, 0, 0, 0};
    }
};

struct Moments {
    KOKKOS_INLINE_FUNCTION rec::SymmetricTensor<double> operator()(std::size_t) const {
        return {1.0 / 12.0, 0, 0, 0, 0, 0};
    }
};

void schemes(const Exec& exec) {
    Kokkos::View<double*, Space> values("two adjacent cell averages", 2), result("scheme corrections", 5);
    const auto q = fields::pack(values).as_const();
    Kokkos::parallel_for("test/local_formulas", Policy(exec, 0, 1), KOKKOS_LAMBDA(int) {
        values(0) = 2.0 + 1.0 / 12.0;
        values(1) = values(0) + 3.0;
        const rec::LineSide<double> line{0, 1, {0.5, 0, 0}, {1, 0, 0}, 0.5};
        const rec::PointSide<double> point{0, {0.5, 0, 0}};
        result(0) = rec::evaluate_side<double>(rec::Quadratic{Derivatives{}, Hessians{}, Moments{}}, point, q)[0];
        result(1) = rec::evaluate_increment<double>(rec::MusclKappa{Derivatives{}}, line, q, 0);
        result(2) = rec::evaluate_increment<double>(rec::Tvd{Derivatives{}, rec::tvd::Koren{}}, line, q, 0);

        const auto quick = rec::point_quick_stencil(
            Kokkos::Array<std::size_t, 3>{0, 1, 2}, {-1.0, 0.0, 1.0}, 0.5);
        result(3) = quick.weights[0];
        result(4) = rec::Venkatakrishnan{}(rec::LimiterContext<double>{0, 0, 1.0, 0.0, 2.0, 1.0});
    });
    const auto host = test::host_snapshot(exec, result);
    test::near(host(0), 3.75, 1e-13, "mean-preserving quadratic trace");
    test::near(host(1), 1.5, 1e-13, "affine MUSCL correction");
    test::near(host(2), 1.5, 1e-13, "affine TVD correction");
    test::equal(host(3), -0.125, "point QUICK upstream weight");
    test::equal(host(4), 0.75, "Venkatakrishnan point factor");
}
} // namespace

/// @brief Runs prepared-stencil, limiter, and local-formula checks through the shared harness.
/// @param argc Argument count passed from the runtime.
/// @param argv Argument vector passed from the runtime.
/// @return Exit code reported by the test harness.
int main(int argc, char** argv) {
    const std::array cases{test::Case{"prepared_stencils", prepared_stencils},
                           test::Case{"coupled_limiter", coupled_limiter},
                           test::Case{"schemes", schemes}};
    if (argc == 2 && std::string_view(argv[1]) == "reject_short_stencil") {
        const std::array rejection{test::Case{"reject_short_stencil", reject_short_stencil}};
        return test::run(argc, argv, "numerics.reconstruction", rejection);
    }
    return test::run(argc, argv, "numerics.reconstruction", cases);
}
