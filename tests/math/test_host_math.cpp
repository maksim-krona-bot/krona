#include <krona/math/math.hpp>

// Verifies public math headers work on the host with no MPI, Kokkos runtime, or KRONA config header.
int main() {
    namespace math = krona::math;

    constexpr math::Vector3<double> v{0, 3, 4};
    static_assert(v.norm2() == 25.0);
    if (v.norm() != 5.0) return 1;

    math::Matrix3<double> inverse;
    if (!math::inverse_spd(math::Matrix3<double>::identity(), inverse)) return 2;

    const auto result = inverse * v;
    if (result.y != 3.0 || result.z != 4.0) return 3;

    const auto outer = math::symmetric_outer(v);
    if (math::double_contract(outer, outer) != 625.0) return 4;

    return 0;
}
