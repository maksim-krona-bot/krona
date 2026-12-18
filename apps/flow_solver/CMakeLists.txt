add_executable(krona_flow_solver ../flow_solver.cpp cli.cpp driver.cpp)
target_link_libraries(krona_flow_solver PRIVATE
    krona::solver_flow krona::mesh_io krona::solver_fields krona::toml_config krona::warnings)
