add_executable(krona_compressible_solver ../compressible_solver.cpp cli.cpp driver.cpp)
target_link_libraries(krona_compressible_solver PRIVATE
    krona::transport_compressible_config krona::boundary_physical
    krona::solver_compressible krona::mesh_io krona::solver_fields krona_solver_cli krona::warnings)
