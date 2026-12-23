add_executable(krona_test_face_quadrature test_face_quadrature.cpp)
target_link_libraries(krona_test_face_quadrature PRIVATE krona_test_harness krona::face_quadrature)

foreach(case IN ITEMS triangle quad warped prepared)
    krona_add_test(
        NAME "numerics.face_quadrature.${case}"
        TARGET krona_test_face_quadrature
        CASE "${case}"
        LABELS "numerics;face_quadrature"
        TIMEOUT 120
        SERIAL
        ENV "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
endforeach()
