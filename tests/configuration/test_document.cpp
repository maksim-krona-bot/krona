#include <krona/configuration/document.hpp>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <variant>

namespace {
using namespace krona::configuration;

/// @brief Keeps checks active in release builds.
/// @param condition Expected result.
/// @param message Failure description.
void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

/// @brief Checks the structured path and message of a rejected input.
/// @tparam Action Operation that must fail.
/// @param action Operation to run.
/// @param path Expected logical path.
/// @param message Expected diagnostic fragment.
/// @return Caught error for further position checks.
template<class Action>
Error rejected(Action action, std::string_view path, std::string_view message) {
    try {
        action();
    } catch (const Error& error) {
        check(error.path == path, "wrong diagnostic path");
        check(std::string_view{error.what()}.find(message) != std::string_view::npos, "wrong diagnostic text");
        return error;
    }
    throw std::runtime_error("accepted invalid input");
}

/// @brief Exercises only the requested scalar. Other sections include intentionally unusable data.
void sections() {
    auto patches = Document::parse(R"(
[[boundary]]
name = "first"
[boundary.physical]
velocity = ["not-opened.csv", 0, 0.0]
[boundary.scalar."dye.red"]
value = 2.5
[boundary.scalar.other]
type = 42
[[boundary]]
name = "second"
[boundary.scalar."dye.red"]
value = "second.csv"
)", "bc.toml").root().get("boundary");

    check(patches.size() == 2, "array of tables");
    using Input = std::variant<double, std::string>;
    const auto read = [](Section patch) -> Input {
        auto fields = patch.section("scalar");
        const auto names = fields.keys();
        check(std::ranges::find(names, "dye.red") != names.end(), "literal field name");
        auto field = fields.section("dye.red");
        auto value = field.get("value");
        field.require_all_read();
        if (value.kind() == Kind::String) return value.as<std::string>();
        return value.as<double>();
    };
    check(std::get<double>(read(patches.at(0).section())) == 2.5, "constant parameter");
    check(std::get<std::string>(read(patches.at(1).section())) == "second.csv", "profile reference");

    auto a = patches.at(0).section().section("scalar").section("dye.red");
    auto b = a;
    check(a.read<double>("value") == 2.5, "copy");
    a.require_all_read();
    check(b.contains("value") && b.keys().size() == 1, "inspection");
    rejected([&] { b.require_all_read(); }, R"(boundary[0].scalar."dye.red".value)", "unexpected key");
    auto velocity = patches.at(0).section().section("physical").get("velocity");
    check(velocity.at(0).kind() == Kind::String && velocity.at(1).kind() == Kind::Integer &&
          velocity.at(2).kind() == Kind::FloatingPoint, "mixed components");
}

/// @brief Checks typed reads, defaults and nested arrays.
void values() {
    const auto doc = Document::parse(R"(
enabled = true
iterations = 17
method = "linear"
points = [[1, 2.5, 3], [4, 5, 6]]
empty = []
)");
    auto root = doc.root();
    check(root.read<bool>("enabled"), "boolean");
    check(root.read_or("iterations", 2u) == 17, "present integer");
    check(root.read_or("missing", 3u) == 3 && !root.find("missing"), "default");
    enum class Method { Linear, Tvd };
    const auto method = root.get("method").choice<Method>({{"linear", Method::Linear}, {"tvd", Method::Tvd}});
    check(method == Method::Linear, "enum");
    check(root.get("points").at(0).array<float, 3>() == std::array{1.f, 2.5f, 3.f}, "vector");
    check(root.get("empty").size() == 0, "empty array");
    root.require_all_read();
    check(doc.root().read<bool>("enabled"), "repeated root");
    auto limits = Document::parse("a=127\nb=255\nc=-128\nd=0").root();
    check(limits.read<std::int8_t>("a") == 127 && limits.read<std::uint8_t>("b") == 255 &&
          limits.read<std::int8_t>("c") == -128 && limits.read<std::size_t>("d") == 0, "integer bounds");
}

/// @brief Verifies error handling without invoking MPI or terminating the process.
void errors() {
    auto table = Document::parse("[[patch]]\nu = [0, false]\n", "case.toml").root().get("patch").at(0).section();
    const auto u = table.get("u");
    const auto error = rejected([&] { (void)u.array<float, 2>(); }, "patch[0].u[1]", "expected a number, got boolean");
    check(error.line == 2 && error.column == 9 && error.source == "case.toml", "position");
    rejected([&] { (void)u.array<float, 3>(); }, "patch[0].u", "length");
    rejected([&] { (void)u.at(2); }, "patch[0].u[2]", "index");
    rejected([&] { (void)table.get("missing"); }, "patch[0].missing", "missing required");
    rejected([&] { (void)table.section("u"); }, "patch[0].u", "table");
    rejected([&] { table.fail("invalid combination"); }, "patch[0]", "invalid combination");

    auto root = Document::parse("a=-1\nb=256\nc=1.0\nd=inf\ne=nan\nf=1e100\ng=1e-100\nh='bad'\n").root();
    rejected([&] { (void)root.read<unsigned>("a"); }, "a", "range");
    rejected([&] { (void)root.read<std::uint8_t>("b"); }, "b", "range");
    rejected([&] { (void)root.read_or("c", 8); }, "c", "integer");
    for (const auto key : {"d", "e", "f"})
        rejected([&] { (void)root.read<float>(key); }, key, "finite");
    rejected([&] { (void)root.read<float>("g"); }, "g", "underflow");
    rejected([&] { (void)root.get("h").choice<int>({{"ok", 1}}); }, "h", "choice");
    rejected([&] { (void)root.read_or("h", false); }, "h", "boolean");
    rejected([&] { (void)root.read<std::string>("a"); }, "a", "string");
    const auto syntax = rejected([] { (void)Document::parse("[bad", "broken.toml"); }, "", "broken.toml");
    check(syntax.line == 1 && syntax.column != 0, "syntax position");
}

/// @brief Checks local file access and custom validation on a solver section.
void files() {
    auto options = Document::read("input.toml").root().section("flow").section("numerics").section("reconstruction");
    check(options.read<std::string>("method") == "muscl_kappa", "method");
    const auto kappa = options.get("kappa");
    check(kappa.as<double>() == 0.25, "kappa");
    options.require_all_read();
    rejected([&] { kappa.fail("custom constraint"); }, "flow.numerics.reconstruction.kappa", "input.toml");
    rejected([] { (void)Document::read("missing-configuration-file.toml"); }, "", "cannot open");
}
} // namespace

/// @brief Runs one local configuration test.
/// @param argc,argv Test name from CTest.
/// @return Failure on a rejected assertion or unknown test.
int main(int argc, char** argv) {
    try {
        check(argc == 2, "expected one test name");
        const std::string_view name{argv[1]};
        if (name == "sections") sections();
        else if (name == "values") values();
        else if (name == "errors") errors();
        else if (name == "files") files();
        else throw std::runtime_error("unknown test");
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
