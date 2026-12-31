#include <harness/host_runner.hpp>
#include <krona/boundary/configuration.hpp>
#include <krona/boundary/parameter.hpp>
#include <krona/configuration/file.hpp>

#include <array>
#include <filesystem>
#include <string_view>

namespace {
using namespace krona;
using configuration::Document;
using configuration::Section;
using test::host::check;
using Real = ComputeReal;

/// @brief Builds two labelled patches and one group of unlabelled faces.
/// @param comm Test communicator. The last rank has no local faces in a three-rank run.
/// @return Catalog with the same names and global counts on every rank.
boundary::PatchCatalog catalog(mpi::CommView comm) {
    mesh::host::MeshPart host;
    host.faces_grouped = true;
    host.patches.resize(2);
    host.patches[0].name = "left";
    host.patches[1].name = "right";
    host.n_bfaces_g = 4;
    host.n_labeled_bfaces_g = 3;
    if (comm.size() == 1) host.face_patch = {0, 0, 1, -1};
    else if (comm.rank() == 0) host.face_patch = {0, 0};
    else if (comm.rank() == 1) host.face_patch = {1, -1};
    host.n_faces = static_cast<LocalIndex>(host.face_patch.size());
    return boundary::PatchCatalog{host};
}

/// @brief Checks that an error identifies the input key and the problem.
/// @tparam Action Operation expected to throw.
/// @param action Read or validation to run.
/// @param path Expected diagnostic path.
/// @param message Required part of the diagnostic.
template<class Action>
void rejected(Action action, std::string_view path, std::string_view message) {
    try {
        action();
    } catch (const configuration::Error& error) {
        check(error.path == path, error.what());
        check(std::string_view{error.what()}.find(message) != std::string_view::npos, error.what());
        return;
    }
    check(false, "invalid input accepted");
}

/// @brief Checks separate readers on the same patch after the original document goes out of scope.
void sections(mpi::CommView) {
    const boundary::Configuration input{Document::read("bc.toml")};
    check(input.patches().size() == 2, "patch count");
    const auto& patch = input.patches().front();
    check(patch.patch_id == 1 && patch.name == "right", "file order");
    auto dye = patch.section("scalar").section("dye.red");
    auto other = patch.section("scalar").section("dye.red");
    check(dye.read<std::string>("type") == "FIXED_VALUE", "selected scalar");
    check(dye.read<std::string>("value") == "right.csv", "profile path");
    dye.require_all_read();
    rejected([&] { other.require_all_read(); }, R"(boundary[0].scalar."dye.red".type)", "unexpected key");
    auto species = patch.section("chemistry").section("species");
    check(species.read<Real>("oxygen") == static_cast<Real>(0.2), "custom section");
    species.require_all_read();
    check(!input.patches()[1].table.section().contains("chemistry"), "optional section");
    rejected([&] { (void)patch.section("missing"); }, "boundary[0].missing", "missing required");
}

/// @brief Checks numeric constants and deferred CSV paths, including mixed components.
void parameters(mpi::CommView) {
    const boundary::Configuration input{Document::read("bc.toml")};
    const auto& patch = input.patches().front();
    const auto velocity = patch.section("physical").get("velocity");
    const auto values = boundary::read_parameters<Real, 3>(velocity);
    check(std::get<std::filesystem::path>(values[0]) == "ux.csv", "component path");
    check(std::get<Real>(values[1]) == 0 && std::get<Real>(values[2]) == Real{-0.5}, "component constants");
    auto sa = patch.section("turbulence");
    const auto nu = boundary::read_parameter<Real>(sa.get("nu_tilde"));
    check(std::get<std::filesystem::path>(nu) == "sa.csv", "turbulence path");
    sa.require_all_read();
    rejected([&] { (void)boundary::read_parameters<Real, 2>(velocity); }, "boundary[0].physical.velocity", "length");

    auto bad = Document::parse(R"(p = ["", "bad\u0000path", inf])").root().get("p");
    rejected([&] { (void)boundary::read_parameter<Real>(bad.at(0)); }, "p[0]", "path");
    rejected([&] { (void)boundary::read_parameter<Real>(bad.at(1)); }, "p[1]", "path");
    rejected([&] { (void)boundary::read_parameter<Real>(bad.at(2)); }, "p[2]", "finite");
    const auto components = Document::parse("v=[1,true]").root().get("v");
    rejected([&] { (void)boundary::read_parameters<Real, 2>(components); }, "v[1]", "number or a CSV path");
}

/// @brief Rejects malformed patch metadata before a mesh is available.
void invalid_input(mpi::CommView) {
    const auto read = [](std::string_view text) {
        return boundary::Configuration{Document::parse(text, "bc.toml")};
    };
    rejected([&] { read(""); }, "", "expected [[boundary]]");
    rejected([&] { read("[boundary]"); }, "boundary", "array");
    rejected([&] { read("boundary = [1]"); }, "boundary[0]", "table");
    rejected([&] { read("[[boundary]]\nname='left'"); }, "boundary[0].patch_id", "missing required");
    rejected([&] { read("[[boundary]]\npatch_id=-1"); }, "boundary[0].patch_id", "nonnegative");
    rejected([&] { read("[[boundary]]\npatch_id=2147483648"); }, "boundary[0].patch_id", "range");
    rejected([&] { read("[[boundary]]\npatch_id=0"); }, "boundary[0].name", "missing required");
    rejected([&] { read("[[boundary]]\npatch_id=0\nname=2"); }, "boundary[0].name", "string");
    rejected([&] { read("[[boundary]]\npatch_id=0\nname=\"bad\\u0000name\""); }, "boundary[0].name", "NUL");
    rejected([&] { read("[[boundary]]\npatch_id=0\nname='left'\n[[boundary]]\npatch_id=0"); },
             "boundary[1].patch_id", "duplicate");
    rejected([&] { read("unlabelled = false"); }, "unlabelled", "table");
    rejected([&] { read("[unlabelled]\npatch_id=1"); }, "unlabelled.patch_id", "no patch ID");
    rejected([&] { read("[unlabelled]\nname='left'"); }, "unlabelled.name", "no patch name");
}

/// @brief Checks that a bad mesh match never reaches the visitor, even for a valid first entry.
/// @param comm Test communicator.
void invalid_mesh(mpi::CommView comm) {
    const auto patches = catalog(comm);
    const auto first = std::string{"[[boundary]]\npatch_id=0\nname='left'\n"};
    const auto visit = [&](std::string_view tail) {
        const boundary::Configuration input{Document::parse(first + std::string{tail})};
        input.for_each_patch(patches, [](boundary::PatchRange, Section) { check(false, "partial binding"); });
    };
    rejected([&] { visit(""); }, "", "missing mesh patch 1 ('right')");
    rejected([&] { visit("[[boundary]]\npatch_id=2\nname='right'"); }, "boundary[1].patch_id", "no patch 2");
    rejected([&] { visit("[[boundary]]\npatch_id=1\nname='wrong'"); }, "boundary[1].name", "right");
    rejected([&] { visit("[[boundary]]\npatch_id=1\nname='right'"); }, "", "provide [unlabelled]");
}

/// @brief Handles meshes with no labels, including an empty local range.
void unlabelled(mpi::CommView) {
    mesh::host::MeshPart host;
    host.faces_grouped = true;
    const boundary::PatchCatalog empty{host};
    const boundary::Configuration none{Document::parse("boundary=[]")};
    none.validate(empty);
    check(!none.unlabelled(), "unexpected unlabelled group");
    const boundary::Configuration only{Document::parse("[unlabelled.custom]\nvalue = 3")};
    only.for_each_patch(empty, [](boundary::PatchRange, Section) { check(false, "unused group"); });
    host.n_bfaces_g = 1;
    const boundary::PatchCatalog remote{host};
    rejected([&] { none.validate(remote); }, "", "provide [unlabelled]");
    check(only.unlabelled()->section("custom").read<Real>("value") == 3, "unlabelled reader");
    std::size_t visits = 0;
    only.for_each_patch(remote, [&](boundary::PatchRange range, Section patch) {
        check(range.patch_id == mesh::invalid_patch_id && range.empty(), "remote unlabelled range");
        check(patch.section("custom").read<Real>("value") == 3, "custom settings");
        ++visits;
    });
    check(visits == 1, "unlabelled visit count");
}

/// @brief Checks the same visit order on all ranks with different local ranges.
/// @param comm Single-rank or three-rank test communicator.
void match(mpi::CommView comm) {
    const auto patches = catalog(comm);
    const boundary::Configuration input{configuration::read_file("bc.toml", comm, comm.size() - 1)};
    const std::array<mesh::PatchId, 3> ids{1, 0, mesh::invalid_patch_id};
    std::size_t visits = 0;
    input.for_each_patch(patches, [&](boundary::PatchRange range, Section patch) {
        check(visits < ids.size() && range.patch_id == ids[visits], "patch order");
        ++visits;
        auto dye = patch.section("scalar").section("dye.red");
        const auto type = dye.read<std::string>("type");
        if (range.patch_id == mesh::invalid_patch_id) {
            check(type == "ZERO_GRADIENT", "unlabelled dye");
            check(range.empty() == (comm.size() > 1 && comm.rank() != 1), "unlabelled range");
        } else {
            check(type == "FIXED_VALUE", "labelled dye");
            const auto value = boundary::read_parameter<Real>(dye.get("value"));
            const auto id = range.patch_id;
            const bool local = comm.size() == 1 || comm.rank() == id;
            check(range.end - range.begin == (local ? 2 - id : 0), "local face count");
            if (id == 1) check(std::get<std::filesystem::path>(value) == "right.csv", "right profile");
            else check(std::get<Real>(value) == Real{2.5}, "left constant");
        }
        dye.require_all_read();
    });
    check(visits == ids.size(), "all ranks visit every patch");
}
} // namespace

/// @brief Runs the boundary configuration tests.
/// @param argc,argv Arguments from CTest.
/// @return Test runner status.
int main(int argc, char** argv) {
    using krona::test::host::Case;
    const std::array cases{Case{"sections", sections}, Case{"parameters", parameters},
                           Case{"invalid_input", invalid_input}, Case{"invalid_mesh", invalid_mesh},
                           Case{"unlabelled", unlabelled}, Case{"match", match}};
    return krona::test::host::run(argc, argv, "boundary.configuration", cases);
}
