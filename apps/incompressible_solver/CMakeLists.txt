add_executable(krona_incompressible_solver ../incompressible_solver.cpp cli.cpp driver.cpp turbulence.cpp)
target_link_libraries(krona_incompressible_solver PRIVATE
    krona::transport_incompressible_config krona::boundary_physical
    krona::solver_incompressible krona::solver_turbulence krona::mesh_io krona::solver_fields krona_solver_cli krona::warnings)
