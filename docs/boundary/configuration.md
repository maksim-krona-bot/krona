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

[unlabelled.physical]
type = "SYMMETRY"

[unlabelled.scalar.dye]
type = "FIXED_VALUE"
value = "dye.csv"
```

Use `[unlabelled]` for faces without a patch label. Omit its ID and name. If the mesh has no labels, this group can stand alone. For a mesh without boundary faces, use `boundary = []`.

## Use the built-in decoders

Link `krona::boundary_physical` for flow and `krona::boundary_scalar` for scalars.
Read the file once. Decode only the fields used in the calculation.

```cpp
#include <krona/boundary/physical/config.hpp>
#include <krona/boundary/scalar/config.hpp>
#include <krona/boundary/validate_combination.hpp>
#include <krona/configuration/file.hpp>

namespace bc = krona::boundary;
const bc::Configuration input{krona::configuration::read_file("bc.toml", comm)};
input.validate(layout.catalog());

const auto flow = bc::physical::decode_config(input);
const auto dye = bc::scalar::decode_config(input, "dye");
bc::validate_combination<Model>(flow, dye);
```

`Model` is the physical manager's model type. Call `validate_combination` for each scalar used alongside the flow.
A thermal model already sets temperature, so it cannot share that field with an active scalar named `temperature`.
Both tables can stay in the file. For a scalar-only run, call just `scalar::decode_config`.

The decoders store constants and paths. They open no CSV files.
Use [physical](boundary-physical.md#10-configuration) or [scalar](boundary-scalar.md#9-toml-and-csv-configuration)
`configure_tabulated` to sample profiles when the mesh is ready.

## Add a model

Use `decode_conditions` when each patch needs one condition. Supply two functions.
The first selects a table. The second reads the parameters for that model.

For example, this decoder reads `nu_tilde` from the example above before loading a mesh.

```cpp
#include <krona/boundary/decode_conditions.hpp>
#include <krona/boundary/parameter.hpp>
#include <optional>

namespace bc = krona::boundary;
namespace cfg = krona::configuration;
using Real = krona::ComputeReal;

auto read_nu_tilde(const bc::Configuration& input) {
    const auto select = [](cfg::Section patch) -> std::optional<cfg::Section> {
        if (!patch.contains("turbulence")) return std::nullopt;
        return patch.section("turbulence");
    };
    const auto decode = [](cfg::Section settings) {
        auto value = bc::read_parameter<Real>(settings.get("nu_tilde"));
        settings.require_all_read();
        return value;
    };
    return bc::decode_conditions<bc::Parameter<Real>>(input, select, decode, "missing turbulence table");
}
```

The result holds one `{patch_id, name, condition}` entry per label in file order.
A missing table on a labelled patch is an error. The unlabelled condition is optional until the manager checks the mesh.
For a model with several parameters, return a struct from `decode` and use that struct as the template argument.

For local input, use `cfg::Document::read("bc.toml")`. For MPI, use `cfg::read_file("bc.toml", comm)`
and run the decoder inside `krona::mpi::guarded`.

## What gets checked

- The constructor checks IDs and names. It keeps all other settings available for each model.
- `for_each_patch` checks the entire catalog before the first call. Every mesh label needs exactly one entry. You can run the same check separately with `input.validate(catalog)`.
- Each rank visits patches in file order, including those with no local faces. Use `range.patch_id` for mesh indexing. Unlabelled faces come last with ID `-1` if the mesh needs them.
- `settings.require_all_read()` reports extra keys in the selected table. Other tables only need valid TOML syntax.

## Inspect a single patch

`input.patches()` lists labelled entries in file order. `input.unlabelled()` returns an optional reader.

```cpp
const auto& inlet = input.patches().front();
auto flow = inlet.section("physical");
const auto velocity = bc::read_parameters<Real, 3>(flow.get("velocity"));
```

Each component holds a `Real` or a `std::filesystem::path`. The reader keeps paths as written.
The code that binds a profile to mesh faces opens the CSV.
