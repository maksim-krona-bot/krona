# Configuration documents

Link `krona::configuration` and include `<krona/configuration/document.hpp>` for local input.
The library uses toml++ internally. Its public API exposes standard C++20 types and has no MPI or Kokkos dependency.
Link `krona::configuration_mpi` and include `<krona/configuration/file.hpp>` for collective file input.

## Main objects

| Object | Responsibility |
| --- | --- |
| `configuration::Document` | Parse text, read a local file and open the root table. |
| `configuration::Section` | Look up keys and reject unused settings in a selected table. |
| `configuration::Value` | Convert scalars, index arrays and open nested tables. |
| `configuration::Error` | Format a diagnostic with the file, line, column and key path. |
| `configuration::read_file` | Read a file on one MPI rank, broadcast its bytes and parse on every rank. |

### Follow one read

```cpp
const auto doc = krona::configuration::Document::parse("[solver]\niterations = 25", "flow.toml");
auto solver = doc.root().section("solver");
const auto count = solver.read<std::size_t>("iterations");
solver.require_all_read();
```

1. `Document::parse` builds the tree. `Document::root` opens a reader for its top-level table.
2. `Section::section("solver")` looks up the key with `get` and asks `Value::section` to check that it holds a table.
3. `Section::read` calls `get("iterations")`. The lookup in `find` records the key in this section. A missing key fails in `get`.
4. `Value::as<std::size_t>` selects `checked_integer`. The `integer` method checks the TOML type. The template checks the destination range. For example, `-1` fails before conversion to an unsigned size.
5. `require_all_read` checks the remaining keys in `solver`. It leaves other root tables alone.

## Open a document

```cpp
namespace cfg = krona::configuration;
const auto local = cfg::Document::read("flow.toml");
const auto memory = cfg::Document::parse("iterations = 25", "example");
auto settings = memory.root();
auto iterations = settings.read<std::size_t>("iterations");
settings.require_all_read();
```

`read` opens a file in the calling process. `parse` only needs the input bytes for the duration of the call. Each call parses the whole input once. The root table is immutable. A `Value` or `Section` keeps the tree alive even if the original `Document` goes out of scope. Copying a handle shares the input tree. Copying a section also copies its current record of reads. Further reads on one copy do not affect another copy.

In an MPI application every rank calls `read_file` with the same arguments. Only the selected root opens the file. It broadcasts the bytes and each rank parses locally. The default root is rank zero. I/O and syntax failures terminate the MPI job. Wrap application decoding in `mpi::guarded` when an invalid setting on one rank must stop the job.

```cpp
#include <krona/configuration/file.hpp>
#include <krona/mpi/error.hpp>

auto read_iterations(krona::mpi::CommView comm) {
    const auto doc = krona::configuration::read_file("flow.toml", comm);
    return krona::mpi::guarded([&] {
        auto solver = doc.root().section("solver");
        auto count = solver.read_or("iterations", std::size_t{25});
        if (count == 0) solver.get("iterations").fail("expected a positive count");
        solver.require_all_read();
        return count;
    });
}
```

## Decode only the sections you own

A shared file can describe many fields. A decoder selects a field by its literal name. Names that contain dots are single keys when quoted in TOML.

```toml
[[boundary]]
name = "inlet"

[boundary.scalar."dye.red"]
type = "FIXED_VALUE"
value = "dye.csv"

[boundary.scalar.heat]
type = "FIXED_VALUE"
value = 300
```

Here is a complete decoder for the two forms of a prescribed value in this example. The application decides whether a string means a profile path. The configuration library never opens that path.

```cpp
#include <krona/configuration/document.hpp>
#include <variant>

namespace cfg = krona::configuration;
using Input = std::variant<std::double_t, std::filesystem::path>;

Input read_fixed_value(cfg::Section patch, std::string_view field) {
    auto scalar = patch.section("scalar").section(field);
    const auto type = scalar.get("type");
    if (type.as<std::string>() != "FIXED_VALUE") type.fail("expected FIXED_VALUE");
    const auto value = scalar.get("value");
    scalar.require_all_read();
    if (value.kind() == cfg::Kind::String) {
        const auto file = value.as<std::string>();
        if (file.empty() || file.find('\0') != std::string::npos)
            value.fail("expected a nonempty profile path without embedded NULs");
        return std::filesystem::path{file};
    }
    return value.as<std::double_t>();
}

auto read_dye(const cfg::Document& doc) {
    const auto patches = doc.root().get("boundary");
    std::vector<Input> inputs;
    inputs.reserve(patches.size());
    for (std::size_t i = 0; i < patches.size(); ++i)
        inputs.push_back(read_fixed_value(patches.at(i).section(), "dye.red"));
    return inputs;
}
```

Only the selected field calls `require_all_read()`. An extra key inside that field raises an error. Other fields may use different schemas. Their TOML syntax still has to be valid. The same rule works for a solver that owns a reconstruction section but shares its parent with other solvers.

## Reading and checking keys

| Operation | Behavior |
| --- | --- |
| `keys()`, `contains(key)` | Inspect immediate keys without consuming them. |
| `get(key)`, `section(key)` | Consume a required value or child table. A missing key raises an error. |
| `find(key)` | Consume a present value. Return an empty optional for an absent key. |
| `read<T>(key)`, `read_or(key, fallback)` | Consume and convert a scalar. Only an absent key can use the typed fallback. |
| `require_all_read()` | Reject unread direct keys in this reader. Each child checks its own keys separately. |
| `fail(message)` | Throw a diagnostic for a consumer-specific rule at the selected value or section. |

Open the same section again for another independent consumer. If several functions decode parts of one strict table, pass the same `Section&` to those functions and check it once at the end. Repeated reads of a key are allowed. A decoder that owns only part of a table can omit the final check.

## Value conversions and diagnostics

- `as<T>()` reads an owning string, a boolean, an integer in the destination range or a finite floating-point value. Floating-point targets accept TOML integers. A value that overflows the target or rounds to zero from a nonzero input is rejected.
- `choice<T>({{"linear", Method::Linear}, {"tvd", Method::Tvd}})` matches a string exactly. Supply the enum type in place of `T`.
- `array<T, N>()` requires exactly `N` scalar elements. For mixed or nested arrays use `size()`, `at(i)` and `kind()`. Date and time nodes can be identified by kind. This API does not convert them to arithmetic types.
- A local `configuration::Error` carries `source`, `line`, `column` and `path`. Positions are one-based, with zero for unavailable coordinates. Array indices are zero-based. Missing keys use the parent position and include the requested key in the path.

For example, passing a boolean as a numeric component can produce `bc.toml:4:15: boundary[0].velocity[1]: expected a number, got boolean`.
