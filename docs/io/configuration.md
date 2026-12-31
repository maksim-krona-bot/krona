# Configuration documents

`krona::configuration` parses TOML input into a small, typed C++20 API with range checks, unread-key checking, and source-located errors. It uses `toml++` internally, while its public headers expose only standard C++20 types with no MPI or Kokkos dependency.

- **Local parsing:** link `krona::configuration` and include `<krona/configuration/document.hpp>`.
- **Collective MPI file input:** link `krona::configuration_mpi` and include `<krona/configuration/file.hpp>`.

## Main objects

| Object | Responsibility |
| --- | --- |
| `configuration::Document` | Parses TOML text or reads a local file into an immutable tree and opens its root table via `root()`. |
| `configuration::Section` | Reads keys from one TOML table (required, optional, or defaulted), tracks which immediate keys were consumed, and can reject unexpected keys with `require_all_read()`. |
| `configuration::Value` | Represents a single TOML node (scalar, array, or table). Reports its `Kind`, converts scalars with type and range checks, indexes arrays, and opens nested tables as a `Section`. |
| `configuration::Error` | Exception derived from `std::runtime_error` holding `source`, `line`, `column`, and `path`, formatted into a readable diagnostic message. |
| `configuration::read_file` | Collective MPI helper that reads a file on one rank (default `0`), broadcasts the raw bytes, and parses an independent `Document` on every rank. |

## Ownership and lifetime

- When `Document::parse()` or `Document::read()` succeeds, the whole TOML input is parsed once into a single immutable `toml::table` owned via `std::shared_ptr`.
- Every `Value` and `Section` holds a `std::shared_ptr` to an internal node that shares ownership of that same `toml::table`. Reading a child table or array element does not copy the subtree.
- Because ownership is shared, **a `Value` or `Section` stays valid even if the original `Document` (or its parent `Section`) goes out of scope**. The parsed tree is freed only when the last handle referencing it is destroyed.
- `Document::parse(text, source)` only reads `text` and `source` during the call; the caller does not need to keep the input buffer alive afterward.
- Copying a `Value` or `Section` shares the same read-only tree. However, **read tracking is stored per `Section`**: copying a `Section` copies its set of consumed keys, and later reads on one copy do not affect the other. Opening the same table again through `Document::root()` or `Value::section()` starts with an empty read record.

## Complete parsing example

### Input file (`case.toml`)

This example covers the typical patterns used in KRONA inputs: typed scalars, an optional defaulted flag, a fixed-size vector, an enum-mapped string, a nested table with strict key checking, an array of tables, a mixed array that holds either numbers or file paths, and a shared subtable containing a quoted dotted key (`"dye.red"`).

```toml
[solver]
name = "channel"
max_iterations = 200
tolerance = 1e-8
transient = false
body_force = [0.0, 0.0, 0.0]

[solver.reconstruction]
method = "muscl_kappa"
kappa = 0.25

[[boundary]]
name = "inlet"
velocity = ["inlet_ux.csv", 0.0, 0.0]

[boundary.scalar."dye.red"]
value = "dye_inlet.csv"

[boundary.scalar.heat]
value = 300.0

[[boundary]]
name = "walls"
velocity = [0.0, 0.0, 0.0]

[boundary.scalar."dye.red"]
value = 0.0
```

### Parsing the file

```cpp
#include <krona/configuration/document.hpp>

#include <array>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace cfg = krona::configuration;

enum class ReconstructionMethod { Linear, MusclKappa, Tvd };

struct ReconstructionConfig {
    ReconstructionMethod method = ReconstructionMethod::Linear;
    double kappa = 1.0 / 3.0;
};

using ScalarInput = std::variant<double, std::filesystem::path>;

struct BoundaryConfig {
    std::string name;
    std::array<ScalarInput, 3> velocity{};
    std::optional<ScalarInput> dye;
};

struct CaseConfig {
    std::string name;
    std::size_t max_iterations = 0;
    double tolerance = 0.0;
    bool transient = false;
    std::array<double, 3> body_force{};
    ReconstructionConfig reconstruction;
    std::vector<BoundaryConfig> boundaries;
};

// The library never opens referenced file paths; the caller decides what a string means.
ScalarInput read_scalar_or_path(const cfg::Value& value) {
    if (value.kind() == cfg::Kind::String) {
        const auto text = value.as<std::string>();
        if (text.empty() || text.find('\0') != std::string::npos) {
            value.fail("expected a non-empty file path without NUL characters");
        }
        return std::filesystem::path{text};
    }
    return value.as<double>();
}

ReconstructionConfig read_reconstruction(cfg::Section rec) {
    ReconstructionConfig out;
    out.method = rec.get("method").choice<ReconstructionMethod>({
        {"linear", ReconstructionMethod::Linear},
        {"muscl_kappa", ReconstructionMethod::MusclKappa},
        {"tvd", ReconstructionMethod::Tvd},
    });

    if (out.method == ReconstructionMethod::MusclKappa) {
        if (const auto kappa = rec.find("kappa")) {
            out.kappa = kappa->as<double>();
            if (out.kappa < -1.0 || out.kappa > 1.0) {
                kappa->fail("expected kappa in [-1, 1]");
            }
        }
    }

    // Rejects unknown keys, including "kappa" when method is not "muscl_kappa".
    rec.require_all_read();
    return out;
}

BoundaryConfig read_boundary(cfg::Section patch) {
    BoundaryConfig out;
    out.name = patch.read<std::string>("name");

    const auto velocity = patch.get("velocity");
    if (velocity.size() != 3) {
        velocity.fail("expected 3 velocity components");
    }
    for (std::size_t i = 0; i < 3; ++i) {
        out.velocity[i] = read_scalar_or_path(velocity.at(i));
    }

    if (const auto scalar_node = patch.find("scalar")) {
        auto scalars = scalar_node->section();
        if (scalars.contains("dye.red")) {
            auto dye = scalars.section("dye.red");
            out.dye = read_scalar_or_path(dye.get("value"));
            dye.require_all_read();
        }
        // Leave scalars unchecked so sibling tables like [boundary.scalar.heat]
        // can be decoded by another component using its own schema.
    }

    patch.require_all_read();
    return out;
}

CaseConfig load_case(const cfg::Document& doc) {
    auto root = doc.root();
    CaseConfig out;

    auto solver = root.section("solver");
    out.name = solver.read<std::string>("name");
    out.max_iterations = solver.read<std::size_t>("max_iterations");
    out.tolerance = solver.read<double>("tolerance");
    out.transient = solver.read_or("transient", false);
    out.body_force = solver.get("body_force").array<double, 3>();
    out.reconstruction = read_reconstruction(solver.section("reconstruction"));
    solver.require_all_read();

    const auto boundaries = root.get("boundary");
    out.boundaries.reserve(boundaries.size());
    for (std::size_t i = 0; i < boundaries.size(); ++i) {
        out.boundaries.push_back(read_boundary(boundaries.at(i).section()));
    }

    root.require_all_read();
    return out;
}
```

### Local vs. MPI loading

Locally, open the file with `Document::read()` (or parse an in-memory string with `Document::parse(text, "case.toml")`):

```cpp
const auto doc = cfg::Document::read("case.toml");
const auto config = load_case(doc);
```

In an MPI program, call `read_file()` collectively on every rank with the same arguments. Only `root` (default `0`) touches the filesystem; the raw bytes are broadcast and parsed locally on each rank. `read_file()` is `noexcept` and terminates the MPI job on I/O or syntax errors. Wrap `load_case()` in `mpi::guarded()` so validation errors on any rank also stop the job cleanly instead of hanging other ranks:

```cpp
#include <krona/configuration/file.hpp>
#include <krona/mpi/error.hpp>

CaseConfig load_case_mpi(const std::filesystem::path& path, krona::mpi::CommView comm) {
    const auto doc = krona::configuration::read_file(path, comm);
    return krona::mpi::guarded([&] { return load_case(doc); });
}
```

## Section operations

| Operation | Behavior |
| --- | --- |
| `keys()`, `contains(key)` | Inspect immediate keys without marking them as read. |
| `find(key)` | Marks `key` as read when present and returns `std::optional<Value>`. Returns `std::nullopt` only if absent. |
| `get(key)`, `section(key)` | Marks `key` as read and returns a required `Value` or child `Section`. Throws `Error` if missing. |
| `read<T>(key)` | Reads a required scalar via `get(key).as<T>()`. |
| `read_or(key, fallback)` | Returns `fallback` only when `key` is absent. A present key with an invalid type or value still throws `Error`. |
| `require_all_read()` | Throws `Error` for any unread immediate key in this `Section`. It does not inspect parent or child tables. |
| `fail(message)` | Throws `Error` at this table's source position and path for custom cross-key checks. |

- Keys are matched literally. Quoted TOML keys with dots (such as `"dye.red"`) are looked up as `"dye.red"`, not as nested tables.
- Reading the same key more than once is allowed.
- When several functions decode different keys of the same strict table, pass `Section&` to each helper and call `require_all_read()` once at the end. When a reader only owns a subset of keys in a shared table (like `[boundary.scalar]` above), omit `require_all_read()` on that table.

## Value conversions and diagnostics

- `kind()` returns `Kind`: `Table`, `Array`, `String`, `Integer`, `FloatingPoint`, `Boolean`, `Date`, `Time`, or `DateTime`. Date and time values can be inspected by kind, but are not converted to arithmetic types.
- `as<T>()` accepts `std::string`, `bool`, any unqualified integer type, or any floating-point type.
  - Strings and booleans are never coerced from other types.
  - Integers reject out-of-range values (for example, negative numbers for unsigned types).
  - Floating-point targets also accept TOML integers, and reject `inf`, `nan`, overflow, and nonzero values that underflow to zero.
- `choice<T>({{"name", value}, ...})` matches a TOML string by exact spelling and returns the paired value of type `T`.
- `array<T, N>()` requires an array of exact length `N` whose elements convert with `as<T>()`. For mixed, variable-length, or nested arrays, use `size()` and `at(i)`.
- `section()` checks that the node is a table and returns a fresh `Section` with an empty read record.
- `fail(message)` throws `Error` at this value's source position and logical path.

A `configuration::Error` carries `source`, `line`, `column`, and `path`. Line and column numbers are one-based (`0` when unavailable), array indices are zero-based, and missing keys report the parent table's position with the requested key appended to `path`. For example, putting `false` in the second slot of `velocity` on line 14 of `case.toml` produces:

```text
case.toml:14:29: boundary[0].velocity[1]: expected a number, got boolean
```
