#include "solver_cli.hpp"

#include <krona/linalg/runtime.hpp>
#include <krona/mpi/collectives.hpp>
#include <krona/toml_config/file.hpp>

#include <algorithm>
#include <cstdlib>
#include <string_view>

namespace krona::apps::solver_cli {
namespace {

/// @brief Action selected by the rank-zero parser.
enum class CliAction : int { run, help, error };

/// @brief Parsed arguments or a diagnostic ready to print on rank zero.
struct ParseResult {
    Options options;                     ///< Arguments for the solver.
    CliAction action = CliAction::run;   ///< Collective action.
    std::string error;                   ///< Description of the first parse error.
    std::string argument;                ///< Offending argument, if any.
};

/// @brief Collects paths and options, returning expected CLI errors as data.
/// @param argc Argument count including the executable name.
/// @param argv Original command-line arguments.
/// @param allow_field Enables the scalar field selector.
/// @return Solver arguments, a help request or the first invalid argument.
[[nodiscard]] ParseResult parse_arguments(int argc, char* const* argv, bool allow_field) {
    ParseResult result;

    auto is_optional = [](std::string_view token) { return token.size() > 1 && token.front() == '-'; };

    auto fail = [&](std::string_view error, std::string_view argument = {}) {
        result.action = CliAction::error;
        result.error = error;
        result.argument = argument;
    };

    if (argc <= 1) {
        result.action = CliAction::help;
        return result;
    }

    // Separate positional paths from options until an explicit -- delimiter.
    int positional_count = 0;
    bool positional_only = false;
    bool field_seen = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view token{argv[i]};

        if (!positional_only && token == "--") {
            positional_only = true;
            continue;
        }

        if (!positional_only && (token == "-h" || token == "--help")) {
            result.action = CliAction::help;
            return result;
        }

        if (!positional_only && (token == "-v" || token == "--verbose")) {
            result.options.verbosity = Verbosity::summary;
            continue;
        }

        if (!positional_only && token == "-vv") {
            result.options.verbosity = Verbosity::detailed;
            continue;
        }

        if (!positional_only && is_optional(token)) {
            // Named options accept both --option value and --option=value.
            const auto equal = token.find('=');
            const auto name = token.substr(0, equal);

            if (name != "--outdir" && !(allow_field && name == "--field")) {
                fail("Unknown option", token);
                return result;
            }

            if ((name == "--field" && field_seen) ||
                (name == "--outdir" && !result.options.output_directory.empty())) {
                fail("Duplicate option", name);
                return result;
            }

            std::string_view value;
            if (equal != std::string_view::npos) {
                value = token.substr(equal + 1);
            } else {
                if (i + 1 >= argc || is_optional(argv[i + 1])) {
                    fail("Missing value for option", name);
                    return result;
                }
                value = argv[++i];
            }

            if (value.empty()) {
                fail("Empty value for option", name);
                return result;
            }

            if (name == "--field") {
                field_seen = true;
                result.options.field = value;
            } else {
                result.options.output_directory = value;
            }
            continue;
        }

        if (token.empty()) {
            fail("Paths must not be empty");
            return result;
        }
        if (positional_count == 0)
            result.options.mesh = token;
        else if (positional_count == 1)
            result.options.config = token;
        else if (positional_count == 2)
            result.options.boundary = token;
        else {
            fail("Unexpected positional argument", token);
            return result;
        }
        ++positional_count;
    }
    if (positional_count != 3) {
        fail("Expected solver mesh, solver configuration and boundary configuration paths");
    }
    return result;
}

/// @brief Limits diagnostic lengths before writing rank-zero error output.
/// @param app Label and help for the current application.
/// @param result Failed parse with the offending argument.
/// @param stream Destination for the diagnostic and usage text.
void print_error(const Program& app, const ParseResult& result, std::FILE* stream) noexcept {
    constexpr std::size_t limit = 512;
    std::fprintf(stream, "%s: %.*s", app.name, static_cast<int>(std::min(result.error.size(), limit)),
                 result.error.data());
    if (!result.argument.empty())
        std::fprintf(stream, ": '%.*s'%s", static_cast<int>(std::min(result.argument.size(), limit)),
                     result.argument.data(), result.argument.size() > limit ? " [truncated]" : "");
    std::fputs("\n\n", stream);
    app.usage(stream);
}

/// @brief Distributes the parsed options in the same order on every rank.
/// @param options Parsed rank-zero values or storage receiving those values.
/// @param comm Communicator of the solver application.
/// @param allow_field Includes the scalar field name in the broadcast.
void broadcast_options(Options& options, mpi::CommView comm, bool allow_field) {
    auto verbosity = static_cast<int>(options.verbosity);
    mpi::broadcast(comm, verbosity);
    toml_config::broadcast(options.mesh, comm);
    toml_config::broadcast(options.config, comm);
    toml_config::broadcast(options.boundary, comm);
    toml_config::broadcast(options.output_directory, comm);
    if (allow_field) toml_config::broadcast(options.field, comm);
    options.verbosity = static_cast<Verbosity>(verbosity);
}

} // namespace

int run(int argc, char* const* argv, mpi::CommView comm, const Program& app, Solve solve) noexcept {
    return mpi::guarded([&] {
        mpi::require(!comm.is_null(), "Solver application requires a live communicator");
        ParseResult parsed;
        if (comm.rank() == 0) parsed = parse_arguments(argc, argv, app.allow_field);
        int action = static_cast<int>(parsed.action);
        mpi::broadcast(comm, action);
        if (action == static_cast<int>(CliAction::help)) {
            if (comm.rank() == 0) app.usage(stdout);
            return EXIT_SUCCESS;
        }
        if (action == static_cast<int>(CliAction::error)) {
            if (comm.rank() == 0) print_error(app, parsed, stderr);
            return EXIT_FAILURE;
        }
        broadcast_options(parsed.options, comm, app.allow_field);

        const linalg::Runtime runtime(comm);
        return mpi::guarded([&] { return solve(parsed.options, comm); });
    });
}

} // namespace krona::apps::solver_cli
