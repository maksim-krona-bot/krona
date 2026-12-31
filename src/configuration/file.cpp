#include <krona/configuration/file.hpp>
#include <krona/mpi/error.hpp>
#include <krona/toml_config/file.hpp>

namespace krona::configuration {

Document read_file(const std::filesystem::path& file, mpi::CommView comm, std::int32_t root) noexcept {
    return mpi::guarded([&] {
        const auto text = toml_config::read_broadcast(file, comm, root);
        return Document::parse(text, file.string());
    });
}

} // namespace krona::configuration
