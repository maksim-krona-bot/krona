#include <krona/boundary/configuration.hpp>

#include <string>
#include <unordered_set>
#include <utility>

namespace krona::boundary {

Configuration::Configuration(const configuration::Document& document) : document_(document) {
    auto root = document_.root();
    unlabelled_ = root.find("unlabelled");
    if (unlabelled_) {
        auto group = unlabelled_->section();
        if (auto id = group.find("patch_id")) id->fail("unlabelled faces have no patch ID");
        if (auto name = group.find("name")) name->fail("unlabelled faces have no patch name");
    }

    const auto entries = root.find("boundary");
    if (!entries) {
        if (!unlabelled_) root.fail("expected [[boundary]] or [unlabelled]");
        return;
    }

    std::unordered_set<mesh::PatchId> seen;
    patches_.reserve(entries->size());
    for (std::size_t i = 0; i < entries->size(); ++i) {
        auto table = entries->at(i);
        auto patch = table.section();
        const auto id_value = patch.get("patch_id");
        const auto id = id_value.as<mesh::PatchId>();
        if (id < 0) id_value.fail("patch_id must be nonnegative");
        if (!seen.insert(id).second) id_value.fail("duplicate patch_id " + std::to_string(id));

        const auto name_value = patch.get("name");
        auto name = name_value.as<std::string>();
        if (name.find('\0') != std::string::npos) name_value.fail("patch name contains a NUL byte");
        patches_.push_back({id, std::move(name), std::move(table)});
    }
}

std::optional<configuration::Section> Configuration::unlabelled() const {
    if (unlabelled_) return unlabelled_->section();
    return std::nullopt;
}

void Configuration::validate(const PatchCatalog& catalog) const {
    const auto mesh_patches = catalog.patches();
    for (const auto& patch : patches_) {
        const auto id = static_cast<std::size_t>(patch.patch_id);
        if (id >= mesh_patches.size())
            patch.table.section().get("patch_id").fail("mesh has no patch " + std::to_string(id));
        const auto& expected = mesh_patches[id].name;
        if (patch.name != expected)
            patch.table.section().get("name").fail("mesh patch " + std::to_string(id) +
                " is named '" + expected + "', got '" + patch.name + "'");
    }

    // IDs are unique and in range. Equal counts guarantee full coverage.
    if (patches_.size() != mesh_patches.size()) {
        std::vector<bool> present(mesh_patches.size(), false);
        for (const auto& patch : patches_) present[static_cast<std::size_t>(patch.patch_id)] = true;
        for (std::size_t id = 0; id < present.size(); ++id) {
            if (!present[id])
                document_.root().fail("missing mesh patch " + std::to_string(id) + " ('" + mesh_patches[id].name + "')");
        }
    }
    if (catalog.needs_unlabelled() && !unlabelled_)
        document_.root().fail("mesh has faces without a label, provide [unlabelled]");
}

} // namespace krona::boundary
