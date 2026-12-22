#pragma once

#include <krona/linalg/trilinos/types.hpp>
#include <krona/mpi/error.hpp>

#include <utility>

namespace krona::linalg::detail {

/// @brief Lets Belos call a preconditioner that uses a different scalar type.
/// @tparam Scalar Precision of the vectors Belos passes to this operator.
/// @tparam InnerScalar Precision accepted by the wrapped Tpetra operator.
/// @tparam Exec Kokkos execution space used by both sets of native vectors.
/// @details Each call converts the input and output values. Calls must run one at a time
/// because they reuse the same cached work vectors.
template<class Scalar, class InnerScalar, class Exec>
class PrecisionOperator final : public Types<Scalar, Exec>::operator_type {
    using Outer = Types<Scalar, Exec>;
    using Inner = Types<InnerScalar, Exec>;
    using MV = typename Outer::multivector_type;
    using InnerMV = typename Inner::multivector_type;
    using Map = typename Outer::map_type;
public:
    /// @brief Wraps a non-null inner operator operating in `InnerScalar` precision.
    /// @param inner Native preconditioner operator to adapt.
    explicit PrecisionOperator(Teuchos::RCP<const typename Inner::operator_type> inner)
        : inner_(std::move(inner))
    { mpi::require(!inner_.is_null(), "Linalg: null mixed-precision operator"); }

    /// @brief Returns the inner operator's domain map.
    /// @return Borrowed domain map handle.
    Teuchos::RCP<const Map> getDomainMap() const override { return inner_->getDomainMap(); }
    /// @brief Returns the inner operator's range map.
    /// @return Borrowed range map handle.
    Teuchos::RCP<const Map> getRangeMap() const override { return inner_->getRangeMap(); }
    /// @brief Reports whether the inner operator supports transpose application.
    /// @return `true` if `inner_->hasTransposeApply()` is `true`.
    bool hasTransposeApply() const override { return inner_->hasTransposeApply(); }

    /// @brief Applies `y = alpha * op(inner) * x + beta * y`, converting vectors across precisions.
    /// @details Reuses internal scratch multivectors whenever transpose mode and column count match.
    ///          When `beta != 0`, converts the inner result through a temporary so the linear
    ///          combination runs in `Scalar` precision.
    /// @param x Input multivector in `Scalar` precision.
    /// @param y Output multivector in `Scalar` precision.
    /// @param mode Transpose mode forwarded to the inner operator.
    /// @param alpha Scale factor for the operator product.
    /// @param beta Scale factor for the existing contents of `y`.
    void apply(const MV& x, MV& y, Teuchos::ETransp mode = Teuchos::NO_TRANS,
               Scalar alpha = Scalar{1}, Scalar beta = Scalar{0}) const override {
        mpi::require(x.getNumVectors() == y.getNumVectors(), "Linalg: mixed-precision multivector width mismatch");
        mpi::require(mode == Teuchos::NO_TRANS || hasTransposeApply(), "Linalg: preconditioner does not support transpose apply");
        if (alpha == Scalar{0}) {
            if (beta == Scalar{0}) y.putScalar(Scalar{0});
            else if (beta != Scalar{1}) y.scale(beta);
            return;
        }
        // A transpose swaps the input and output maps. Reuse the scratch vectors
        // while the direction and the number of vector columns stay the same.
        const auto domain = mode == Teuchos::NO_TRANS ? getDomainMap() : getRangeMap();
        const auto range = mode == Teuchos::NO_TRANS ? getRangeMap() : getDomainMap();
        if (x_.is_null() || width_ != x.getNumVectors() || transposed_ != (mode != Teuchos::NO_TRANS)) {
            width_ = x.getNumVectors();
            transposed_ = mode != Teuchos::NO_TRANS;
            x_ = Teuchos::rcp(new InnerMV(domain, width_, false));
            y_ = Teuchos::rcp(new InnerMV(range, width_, false));
            converted_ = Teuchos::null;
        }
        // Convert the input before applying the inner operator. Tpetra's copy also
        // handles multivector subviews whose columns are not at regular strides.
        Tpetra::deep_copy(*x_, x);
        inner_->apply(*x_, *y_, mode, InnerScalar{1}, InnerScalar{0});
        if (beta == Scalar{0}) {
            Tpetra::deep_copy(y, *y_);
            if (alpha != Scalar{1}) y.scale(alpha);
        } else {
            // Keep the original y for the beta term. Convert through a temporary so
            // the final alpha and beta arithmetic uses the solver's precision.
            if (converted_.is_null()) converted_ = Teuchos::rcp(new MV(range, width_, false));
            Tpetra::deep_copy(*converted_, *y_);
            y.update(alpha, *converted_, beta);
        }
    }

private:
    Teuchos::RCP<const typename Inner::operator_type> inner_;
    mutable Teuchos::RCP<InnerMV> x_, y_;
    mutable Teuchos::RCP<MV> converted_;
    mutable std::size_t width_ = 0;
    mutable bool transposed_ = false;
};

} // namespace krona::linalg::detail