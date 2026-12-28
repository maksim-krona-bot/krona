add_executable(krona_incompressible_solver ../incompressible_solver.cpp cli.cpp driver.cpp)
target_link_libraries(krona_incompressible_solver PRIVATE
    krona::solver_incompressible krona::mesh_io krona::solver_fields krona_solver_cli krona::warnings)
