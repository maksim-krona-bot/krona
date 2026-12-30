# TOML Configuration Helpers

`krona::toml_config` provides two header-only utilities for reading TOML configuration files in MPI programs: reading/broadcasting raw file text from one rank (`file.hpp`) and decoding/validating TOML tables with consistent error messages (`toml.hpp`).

Link `krona::toml_config` (header-only interface target depending on `krona::tomlplusplus`; consumers also link `krona::mpi` for MPI calls and `mpi::fatal()`).

## Contents

- [1. Quick start](#1-quick-start)
- [2. Reading and broadcasting files](#2-reading-and-broadcasting-files)
- [3. Parsing TOML with TomlReader](#3-parsing-toml-with-tomlreader)
- [4. Keys, aliases, tables, and arrays](#4-keys-aliases-tables-and-arrays)
- [5. Value readers and validation rules](#5-value-readers-and-validation-rules)
- [6. Error handling](#6-error-handling)

## 1. Quick start

Read the file on rank 0, broadcast the text to every rank, parse locally, and decode inside `mpi::guarded()`:

```cpp
#include <krona/mpi/error.hpp>
#include <krona/toml_config/file.hpp>
#include <krona/toml_config/toml.hpp>

#include <array>
#include <cstdint>

enum class Scheme { Upwind, Central };

struct Config {
    std::string name;
    int steps = 0;
    double cfl = 0.0;
    std::array<double, 3> velocity{};
    Scheme scheme = Scheme::Upwind;
};

Config load_config(const std::filesystem::path& path, krona::mpi::CommView comm) {
    const std::string text = krona::toml_config::read_broadcast(path, comm);
    const krona::toml_config::TomlReader reader{"Solver configuration"};

    return krona::mpi::guarded([&] {
        const toml::table root = reader.parse_text(text, path.string());
        reader.check_keys(root, {"name", "steps", "cfl", "velocity", "scheme"});

        Config cfg;
        cfg.name = reader.nonempty_string(root, "name");
        cfg.steps = reader.positive_integer(root, "steps", 10);
        cfg.cfl = reader.number(root, "cfl");
        cfg.velocity = reader.vector(root, "velocity", {1.0, 0.0, 0.0});
        cfg.scheme = reader.choice(
            root, "scheme", cfg.scheme,
            {{"upwind", Scheme::Upwind}, {"central", Scheme::Central}});
        return cfg;
    });
}
```

## 2. Reading and broadcasting files

Header: `<krona/toml_config/file.hpp>`.

Only `master` touches the filesystem, which avoids parallel metadata storms on large runs.

| Function | Collective? | What it does |
| --- | --- | --- |
| `read_master(file, comm, master = 0)` | No (local) | Reads `file` in binary mode using 8192-byte chunks (works on non-seekable inputs). Returns raw bytes on `master`, empty string on other ranks. |
| `broadcast(text, comm, master = 0)` | Yes | Broadcasts `text.size()` as `std::uint64_t`, resizes non-master strings, and sends bytes in `INT_MAX`-sized `mpi::broadcast()` chunks. |
| `read_broadcast(file, comm, master = 0)` | Yes | Calls `read_master()` followed by `broadcast()`, returning identical bytes on every rank. |

All three functions are `noexcept` (wrapped in `mpi::guarded()`) and abort via `mpi::fatal()` if:

- `comm` is empty or `master` is outside `[0, comm.size())`.
- `master` cannot open or read `file`.
- The text size exceeds `std::uint64_t` or `std::string::max_size()`.

## 3. Parsing TOML with TomlReader

Header: `<krona/toml_config/toml.hpp>`.

`TomlReader` owns only a diagnostic prefix string (default `"Configuration"`). It stores no communicator and performs no MPI communication.

- `parse_text(text, source = {})` parses raw TOML text locally (`source` is shown in error messages).
- `parse_file(file)` reads and parses a file on the calling rank only. Prefer `read_broadcast()` + `parse_text()` when all ranks need the same config.

Both `parse_*` methods are `noexcept` and work whether `toml++` is compiled with `TOML_EXCEPTIONS` enabled or disabled.

## 4. Keys, aliases, tables, and arrays

| Method | Missing key behavior | Notes |
| --- | --- | --- |
| `check_keys(t, allowed, where = {}, ignored = {})` | — | Aborts on any key in `t` not in `allowed` or `ignored`. `where` prefixes the error message. |
| `alias(t, canonical, alternate)` | Returns `canonical` | Returns `alternate` if only it is present. Aborts if both spellings exist in `t`. |
| `table(t, key, required = false)` | Empty table (or abort if `required`) | Defaults to **optional**. Borrows a reference valid while `t` lives. |
| `array(t, key, required = true)` | Abort (or empty array if `!required`) | Defaults to **required**. Borrows a reference valid while `t` lives. |

Notice the opposite default for `required`: `table()` defaults to `false`, while `array()` defaults to `true`.

## 5. Value readers and validation rules

Every overload with a `fallback` uses it **only when the key is absent**. If the key is present with the wrong type or an invalid value, the reader aborts.

| Method | Accepts | Rejects |
| --- | --- | --- |
| `string(t, key[, fallback])` | Any TOML string (preserves empty strings and embedded `\0`) | Non-strings |
| `nonempty_string(t, key[, fallback])` | Non-empty strings with no `\0` | Empty strings, embedded `\0`, non-strings; also checks `fallback` |
| `number(t, key[, fallback])` | Finite TOML floats and integers (converted to `double`) | `NaN`, `Inf`, strings, booleans |
| `number(t, canonical, alternate)` | Finite number under either key spelling | Both present, neither present, invalid value |
| `boolean(t, key[, fallback])` | TOML booleans (`true` / `false`) | Numbers, strings |
| `integer<T = std::int64_t>(t, key[, fallback])` | TOML integers fitting in `T` (excludes `bool`) | Floats, out-of-range values |
| `positive_integer<T>(t, key, fallback)` | Integers `> 0` fitting in `T` | `<= 0` (including `fallback`), floats, out-of-range |
| `vector<N = 3>(t, key[, fallback])` | Array of exact length `N` of finite numbers (integers accepted) | Wrong length, non-finite or non-numeric element |
| `choice<E>(t, key[, fallback], choices)` | Exact string match against `{name, value}` list. A missing key returns the supplied value of type `E` | Unknown string |

When using `integer(t, key, fallback)` or `positive_integer(t, key, fallback)`, `T` is deduced from `fallback` (for example, `10` gives `int`, `std::size_t{10}` gives `std::size_t`).

## 6. Error handling

- `reader.error(message)` aborts via `mpi::fatal("<context>: <message>")` (`[[noreturn]]`).
- All reader methods call `error()` on schema mismatches, missing required keys, duplicate aliases, or unsupported choices.
- Field readers are **not** `noexcept` because string/container allocations inside them can throw. Wrap your full decode function in `mpi::guarded()` so allocation failures abort `MPI_COMM_WORLD` cleanly instead of hanging other ranks.
- `read_master()`, `broadcast()`, and `read_broadcast()` abort the whole job via `mpi::fatal()` whenever MPI is active (or exit locally if MPI is inactive).
