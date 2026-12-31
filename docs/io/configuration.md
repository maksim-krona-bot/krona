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

- `Document::parse()` and `Document::read()` parse the whole TOML input once into a single immutable `toml::table` owned via `std::shared_ptr`.
- Every `Value` and `Section` holds a `std::shared_ptr` to an internal node that shares ownership of that same `toml::table`. Selecting a child table or array element does not copy the subtree.
- Because ownership is shared, **a `Value` or `Section` stays valid even after the original `Document` (or its parent `Section`) goes out of scope**. The parsed tree is freed only when the last handle referencing it is destroyed.
- `Document::parse(text, source)` reads `text` and `source` only during the call; the caller does not need to keep the input buffer alive afterward.
- Copying a `Value` or `Section` shares the same read-only tree. However, **read tracking is stored per `Section`**: copying a `Section` copies its set of consumed keys, and later reads on one copy do not affect the other. Opening the same table again through `Document::root()` or `Value::section()` starts with an empty read record.

## Test input file (`config.toml`)

The snippets below all read from this file:

```toml
name = "channel"
iterations = 200
tolerance = 1e-8
enabled = true
method = "linear"
offset = [1.0, 2.5, 3.0]
mixed = ["profile.csv", 0.0, 2]

[solver]
scheme = "muscl"
kappa = 0.25

[[patch]]
name = "inlet"

[patch.fields."dye.red"]
value = 1.0

[patch.fields.heat]
value = 300.0

[[patch]]
name = "outlet"
```

## Parsing examples

### Open a document (local and MPI)

```cpp
#include <krona/configuration/document.hpp>

namespace cfg = krona::configuration;

const auto doc = cfg::Document::read("config.toml");
// Or parse an in-memory string:
// const auto doc = cfg::Document::parse(text, "config.toml");
auto root = doc.root();
```

In an MPI application, call `read_file()` on every rank with the same arguments. Only `root` (default `0`) opens the file; the bytes are broadcast and parsed locally on each rank. `read_file()` is `noexcept` and aborts the MPI job on I/O or syntax errors. Wrap your own decoding in `mpi::guarded()` so validation errors on any rank stop the job cleanly instead of hanging other ranks:

```cpp
#include <krona/configuration/file.hpp>
#include <krona/mpi/error.hpp>

const auto doc = krona::configuration::read_file("config.toml", comm);
krona::mpi::guarded([&] {
    auto root = doc.root();
    // Parse with the same Section and Value calls shown below.
});
```

### Scalars, defaults, and enums

```cpp
const auto name = root.read<std::string>("name");          // "channel"
const auto iters = root.read<std::size_t>("iterations");   // 200
const auto enabled = root.read_or("enabled", false);       // true
const auto retries = root.read_or("retries", 3);           // 3 (key is absent)

// Keep the Value handle when you need to report a custom check at its position.
const auto tol_val = root.get("tolerance");
const auto tol = tol_val.as<double>();                     // 1e-8
if (tol <= 0.0) tol_val.fail("tolerance must be positive");

enum class Method { Linear, Tvd };
const auto method = root.get("method").choice<Method>({
    {"linear", Method::Linear},
    {"tvd", Method::Tvd},
});
```

### Fixed-size and mixed arrays

```cpp
// Fixed-size array of one scalar type (TOML integers are accepted for floats).
const auto offset = root.get("offset").array<double, 3>(); // {1.0, 2.5, 3.0}

// Mixed or variable-length array: inspect each element's Kind.
const auto mixed = root.get("mixed");
for (std::size_t i = 0; i < mixed.size(); ++i) {
    const auto item = mixed.at(i);
    if (item.kind() == cfg::Kind::String) {
        const auto path = item.as<std::string>();          // "profile.csv"
    } else {
        const auto value = item.as<double>();              // 0.0, then 2.0
    }
}
```

### Nested tables and optional keys

```cpp
auto solver = root.section("solver");
const auto scheme = solver.read<std::string>("scheme");    // "muscl"
if (const auto kappa = solver.find("kappa")) {
    const auto value = kappa->as<double>();                // 0.25
    if (value < -1.0 || value > 1.0) kappa->fail("kappa must be in [-1, 1]");
}
solver.require_all_read(); // Checks only immediate keys of [solver].
```

### Arrays of tables and dotted keys

```cpp
const auto patches = root.get("patch");
for (std::size_t i = 0; i < patches.size(); ++i) {
    auto patch = patches.at(i).section();
    const auto patch_name = patch.read<std::string>("name");

    if (const auto fields_node = patch.find("fields")) {
        auto fields = fields_node->section();
        // Quoted TOML keys with dots are matched literally.
        if (fields.contains("dye.red")) {
            auto dye = fields.section("dye.red");
            const auto value = dye.read<double>("value");  // 1.0
            dye.require_all_read();
        }
        // Leave fields unchecked so sibling tables like [patch.fields.heat] stay allowed.
    }
    patch.require_all_read();
}

root.require_all_read(); // Checks only top-level keys of config.toml.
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

- Reading the same key more than once is allowed.
- When several functions decode different keys of the same strict table, pass `Section&` to each helper and call `require_all_read()` once at the end. When a reader only owns part of a shared table (like `[patch.fields]` above), omit `require_all_read()` on that table.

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

A `configuration::Error` carries `source`, `line`, `column`, and `path`. Line and column numbers are one-based (`0` when unavailable), array indices are zero-based, and missing keys report the parent table's position with the requested key appended to `path`. For example, changing `offset` on line 6 of `config.toml` to `[1.0, false, 3.0]` produces:

```text
config.toml:6:16: offset[1]: expected a number, got boolean
```
