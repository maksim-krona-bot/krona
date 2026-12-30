add_executable(krona_scalar_transport ../scalar_transport.cpp cli.cpp driver.cpp)
target_link_libraries(krona_scalar_transport PRIVATE
    krona::transport_scalar_config krona::boundary_scalar
    krona::solver_scalar krona::mesh_io krona::solver_fields
    krona_solver_cli krona::warnings)
