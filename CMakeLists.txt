cmake_minimum_required(VERSION 3.10)
project(earth LANGUAGES C Fortran)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_Fortran_FORMAT_FIXED ON)

file(GLOB FORTRAN_SOURCES "fortran/*.f")
add_library(linpack STATIC ${FORTRAN_SOURCES})

find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)

add_library(earth SHARED src/earth.c)
target_compile_definitions(earth PRIVATE STANDALONE)
target_include_directories(earth PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(earth PRIVATE linpack ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES} m)
set_target_properties(earth PROPERTIES OUTPUT_NAME "earth")

