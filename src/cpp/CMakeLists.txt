cmake_minimum_required(VERSION 3.16)
project(mkhe_ckks_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenFHE CONFIG REQUIRED)

set(OFHE_INC "${OpenFHE_INCLUDE}")
if(NOT OFHE_INC)
    set(OFHE_INC "${OPENFHE_INCLUDE}")
endif()
set(OFHE_LIB "${OpenFHE_LIBDIR}")
if(NOT OFHE_LIB)
    set(OFHE_LIB "${OPENFHE_LIBDIR}")
endif()
set(OFHE_LIBS "${OpenFHE_LIBRARIES}")
if(NOT OFHE_LIBS)
    set(OFHE_LIBS "${OPENFHE_LIBRARIES}")
endif()

include_directories(${OFHE_INC})
include_directories(${OFHE_INC}/third-party/include)
include_directories(${OFHE_INC}/core)
include_directories(${OFHE_INC}/pke)
include_directories(${OFHE_INC}/binfhe)
link_directories(${OFHE_LIB})

add_executable(mkhe_ckks_engine mkhe_ckks_engine.cpp)
target_link_libraries(mkhe_ckks_engine ${OFHE_LIBS})
set_target_properties(mkhe_ckks_engine PROPERTIES
    BUILD_RPATH "${OFHE_LIB}"
    INSTALL_RPATH "${OFHE_LIB}"
)
