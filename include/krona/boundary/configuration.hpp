#pragma once

#include <krona/boundary/patch_config.hpp>
#include <krona/boundary/patches.hpp>
#include <krona/configuration/document.hpp>

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace krona::boundary {

/// @brief Reads patch IDs and names once. Each model reads its own settings.
class Configuration {
public:
    /// @brief Checks the patch list without loading a mesh or opening profile files.
    /// @param document Parsed input with [[boundary]] entries and an optional [unlabelled] table.
    explicit Configuration(const configuration::Document& document);

    /// @brief Returns labelled patches in file order. Use patch_id to index the mesh catalog.
    [[nodiscard]] std::span<const PatchConfig> patches() const noexcept { return patches_; }

    /// @brief Returns a fresh reader for [unlabelled] when the file supplies it.
    [[nodiscard]] std::optional<configuration::Section> unlabelled() const;

    /// @brief Checks all IDs, names and required groups against the mesh.
    /// @param catalog Patch catalog from the host mesh or boundary layout.
    void validate(const PatchCatalog& catalog) const;

    /// @brief Checks the whole catalog, then visits each patch with a fresh reader.
    /// @details Every rank visits all labels in file order, including empty local ranges.
    ///          If the mesh needs unlabelled faces, their table comes last.
    /// @tparam Visit Host callable accepting a PatchRange and a configuration::Section.
    /// @param catalog Patch catalog for this rank.
    /// @param visit Called synchronously for each patch after validation succeeds.
    template<class Visit>
    void for_each_patch(const PatchCatalog& catalog, Visit&& visit) const {
        validate(catalog);
        for (const auto& patch : patches_) {
            const auto id = static_cast<std::size_t>(patch.patch_id);
            visit(catalog.patches()[id].range, patch.table.section());
        }
        if (catalog.needs_unlabelled())
            visit(catalog.unlabelled(), unlabelled_->section());
    }

private:
    configuration::Document document_;               ///< Source for errors about missing groups.
    std::vector<PatchConfig> patches_;               ///< Labelled entries in file order.
    std::optional<configuration::Value> unlabelled_; ///< Shared table for faces without a label.
};

} // namespace krona::boundary
