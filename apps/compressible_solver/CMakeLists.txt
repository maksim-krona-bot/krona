add_executable(krona_compressible_solver ../compressible_solver.cpp cli.cpp driver.cpp)
target_link_libraries(krona_compressible_solver PRIVATE
    krona::solver_compressible krona::mesh_io krona::solver_fields krona::toml_config krona::warnings)
