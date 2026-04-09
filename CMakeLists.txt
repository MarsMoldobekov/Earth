cmake_minimum_required(VERSION 3.10)
project(earth_standalone C Fortran)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)

set(LINPACK_SOURCES
	linpack/dqrdc2.f
	linpack/dqrsl.f
	linpack/dtrsl.f
)

add_executable(earth earth.c ${LINPACK_SOURCES})

target_compile_definitions(earth PRIVATE
	STANDALONE
	MAIN
)

target_link_libraries(earth
	${OPENBLAS_LIBRARIES}
	${LAPACK_LIBRARIES}
	m
)

