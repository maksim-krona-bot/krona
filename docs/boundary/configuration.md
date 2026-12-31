# Read boundary settings

Link `krona::boundary_configuration` to read patch settings from a [configuration document](../io/configuration.md).
For collective file input, also link `krona::configuration_mpi`.

## Input

Give each labelled patch its mesh ID and exact name. Put each model's settings in its own table.

```toml
[[boundary]]
patch_id = 0
name = "inlet"

[boundary.physical]
type = "VELOCITY_INLET"
velocity = ["ux.csv", 0.0, 0.0]

[boundary.scalar.dye]
type = "FIXED_VALUE"
value = 0.25

[boundary.turbulence]
nu_tilde = "nu.csv"

[unlabelled.scalar.dye]
type = "FIXED_VALUE"
value = "dye.csv"
```

Use `[unlabelled]` for faces without a patch label. Omit its ID and name. If the mesh has no labels, this group can stand alone. For a mesh without boundary faces, use `boundary = []`.

## Read one field

This example reads only the dye settings. It accepts a number or a CSV path on each patch.

```cpp
#include <krona/boundary/configuration.hpp>
#include <krona/boundary/parameter.hpp>
#include <map>

namespace bc = krona::boundary;
namespace cfg = krona::configuration;
using Real = krona::ComputeReal;

auto read_dye(const bc::Configuration& input, const bc::PatchCatalog& catalog) {
    std::map<krona::mesh::PatchId, bc::Parameter<Real>> values;
    input.for_each_patch(catalog, [&](bc::PatchRange range, cfg::Section patch) {
        auto dye = patch.section("scalar").section("dye");
        const auto type = dye.get("type");
        if (type.as<std::string>() != "FIXED_VALUE") type.fail("expected FIXED_VALUE");
        values.emplace(range.patch_id, bc::read_parameter<Real>(dye.get("value")));
        dye.require_all_read();
    });
    return values;
}
```

Create the input once. Use the same object for other fields.

```cpp
const bc::Configuration input{cfg::Document::read("bc.toml")};
const auto dye = read_dye(input, layout.catalog());
```

For MPI, include `<krona/configuration/file.hpp>` and construct the input with `cfg::read_file("bc.toml", comm)`.
Run the decoder inside `krona::mpi::guarded`.

## What gets checked

- The constructor checks IDs and names. It keeps all other settings available for each model.
- `for_each_patch` checks the entire catalog before the first call. Every mesh label needs exactly one entry. You can run the same check separately with `input.validate(catalog)`.
- Each rank visits patches in file order, including those with no local faces. Use `range.patch_id` for mesh indexing. Unlabelled faces come last with ID `-1` if the mesh needs them.
- `dye.require_all_read()` reports extra keys in the dye table. Other tables only need valid TOML syntax.

## Read before loading a mesh

`input.patches()` lists labelled entries in file order. `input.unlabelled()` returns an optional reader.

```cpp
const auto& inlet = input.patches().front();
auto flow = inlet.section("physical");
const auto velocity = bc::read_parameters<Real, 3>(flow.get("velocity"));
```

Each component holds a `Real` or a `std::filesystem::path`. The reader keeps paths as written.
The code that binds a profile to mesh faces opens the CSV.
