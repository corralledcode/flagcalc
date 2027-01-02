cmake_minimum_required(VERSION 3.31)
project(flagcalc LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)


option(ENABLE_CUDA "Enable CUDA acceleration" OFF) # handled in CMake under settings
option(ENABLE_PYTHON "Enable Python" ON) # handled in CMake under settings
option(FLAGCALC_SANDBOX "Barebones setup for testing pointer handling, etc" OFF)

find_package(scs REQUIRED)
find_package(BLAS REQUIRED)
if(USE_LAPACK)
find_package(LAPACK REQUIRED)
endif ()

include(FetchContent)
FetchContent_Declare(
        json
        URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
)
FetchContent_MakeAvailable(json)

if (ENABLE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -allow-unsupported-compiler")

    set(CMAKE_CUDA_STANDARD 20)
    add_compile_definitions(FLAGCALC_CUDA)
    include_directories(${CUDA_INCLUDE_DIRS})

#    add_library(
#            cuda.cu
#            ../fcCUDAlib/cuda.cuh
#            ../fcCUDAlib/cudafn.cu
#            ../fcCUDAlib/cudaengine.cu
#            ../fcCUDAlib/cudaengine.cuh
#            ../fcCUDAlib/cudagraph.cu
#            ../fcCUDAlib/cudameas.cu
#            ../fcCUDAlib/cuda.cuh
#    )


endif ()



# Choose to set OFF for non-CUDA compiled code (though nvcc is still required to compile this code)
# set (INTERNALFLAGCALC_CUDA ON)
set (ENABLE_PYTHON ON)

# if (INTERNALFLAGCALC_CUDA)
#    project(flagcalc LANGUAGES CXX CUDA)
# else()
#    project(flagcalc LANGUAGES CXX CUDA)
#    set(CMAKE_CXX_STANDARD 20)
# endif ()

find_package(Boost CONFIG REQUIRED COMPONENTS regex exception)

# 1. Compile shared logic (.cpp) into a static library


set (CORE_LIBRARY_SOURCES
        types/types.h
        types/types.cpp
        setitr/setitr.h
        mathfn.cpp
        evaluate/eval_formulaclass.cpp
        meas.cpp
        types/graphs.cpp
        measures/sdp.h
        measures/builtinFactory.cpp
        measures/PluginAPI.h
        centralFactory.cpp
        config.cpp
        config.h
        types/types.cpp
        types/valms.cpp
        types/valms.h
)






set(CORE_SOURCES
        main.cpp
        setitr/setitr_derived0.h
        setitr/setitr_derived1.h
        setitr/setitr_fast.cpp
        setitr/setitr_fast.h
        setitr/setitr_fast.cpp
        measures/builtinFactory.h
        measures/meas.h
        measures/meas_nonsets.h
        measures/meas_sentential.h
        evaluate/eval_formulaclass.h
        evaluate/eval_records.h

        graphio.h
        prob.cpp
        prob.h
        verboseio.cpp
        verboseio.h
        asymp.h
        features/feature.h
        workspace.cpp
        workspace.h
        thread_pool.cpp
        thread_safe_queue.cpp
        graphoutcome.h
        mantel.h
        mathfn.h
        probsub.cpp
        probsub.h
        evaluate/eval_quantifiers_factory.cpp
        evaluate/eval_quantifiers_factory.h
        evaluate/eval_quantifiers0.cpp
        features/feature_h.h
        features/feature_+.h
        features/feature_P.h
        features/feature_c.h
        features/feature_j.h
        features/feature_Lr.h
        features/feature_v.h
        features/feature_g.h
        features/feature_d.h
        features/feature_w.h
        features/feature_f.h
        features/feature_i.h
        features/feature_a.h
        features/feature_p.h
        features/feature_u.h
        features/feature_R.h
        features/feature_C.h
        setitr/setitr.cpp
        setitr/setitr.cpp
        evaluate/eval_quantifiers4.cpp
        # ... other essential core files
)

# 3. Conditionally append the extension files
if(NOT FLAGCALC_SANDBOX)
    list(APPEND CORE_SOURCES
            measures/meas_nonsets.h
            setitr/setitr_derived2.h
            measures/meas_sets1.h
            measures/meas_sets2.h
            measures/meas_graphs.h
            evaluate/eval_quantifiers1.cpp
            evaluate/eval_quantifiers2.cpp
            evaluate/eval_quantifiers3.cpp
            #        cuda.cu
            #        cuda.cuh
            #        cudafn.cu
            #        cudaengine.cu
            #        cudaengine.cuh
            #        cudagraph.cu
            #        cudagraph.cuh
            #        cudameas.cu
            # ... your extension .cpp files here
    )
endif()

add_library(flagcalc_core STATIC ${CORE_LIBRARY_SOURCES})

# 4. Forward the CMake option to C++ as a compiler #define so #ifdef works in code
if(FLAGCALC_SANDBOX)
    target_compile_definitions(flagcalc_core PUBLIC FLAGCALC_SANDBOX)
endif()

target_link_libraries(flagcalc_core PUBLIC nlohmann_json::nlohmann_json)

# 2. Expose the directory containing mathfn.h to anything that links flagcalc_core
target_include_directories(flagcalc_core PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

# 3. Command-line executable


# Force Windows to link against the release Python library in Debug mode
if(MSVC AND WIN32)
    add_compile_definitions(Py_NO_LINK_LIB)
    # Alternatively, you can trick pyconfig.h by bypassing the _DEBUG check for Python:
    # add_compile_definitions(MS_NO_COREDLL)
endif()

# Force CMake to map the debug configuration to the release library
if(WIN32)
    set(Python3_FIND_ABI "OFF" "ANY" "ANY")
    # If using older CMake FindPython syntax:
    # target_link_libraries(your_target_name optimized ${Python3_LIBRARIES})
endif()

set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON) # Or mark functions with __declspec(dllexport)

add_executable(flagcalc ${CORE_SOURCES})

set_target_properties(flagcalc PROPERTIES ENABLE_EXPORTS ON)

target_link_libraries(flagcalc PRIVATE
        $<LINK_LIBRARY:WHOLE_ARCHIVE,flagcalc_core>
        # ... your existing libraries (Python, SCS, Boost, CUDA, etc.)
)

target_link_libraries(flagcalc PRIVATE nlohmann_json::nlohmann_json)



if (MSVC)
    target_compile_options(flagcalc PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/bigobj>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>
    )
    add_compile_definitions(MSVC)
    target_compile_options(flagcalc PRIVATE /EHsc)
endif ()


if(MSVC)
    target_compile_options(flagcalc PRIVATE /bigobj)
    add_compile_definitions(MSVC)
endif()


if (ENABLE_CUDA)
    set_source_files_properties(

        PROPERTIES LANGUAGE CUDA
)
endif ()

if (ENABLE_PYTHON)
    find_package(Python3 COMPONENTS Interpreter Development)
    find_package(Python COMPONENTS Interpreter Development)
    include_directories(${Python3_INCLUDE_DIRS})
    target_link_libraries(flagcalc PRIVATE ${Python3_LIBRARIES})
    target_compile_definitions(flagcalc PRIVATE FLAGCALC_CMAKE_PYTHON)
    add_compile_definitions(FLAGCALCWITHPYTHON)
endif ()

# to find SCS semi-definite programming headers
target_include_directories(flagcalc PRIVATE "/usr/local/lib")
target_include_directories(flagcalc PRIVATE "/usr/local/include")
target_link_libraries(flagcalc_core PUBLIC scs::scsdir)

add_compile_definitions("LONGINT=long long int")

target_link_libraries(flagcalc PRIVATE ${CMAKE_DL_LIBS})

target_link_libraries(flagcalc PRIVATE ${Boost_LIBRARIES})

if(APPLE)
    target_link_options(flagcalc PRIVATE "-Wl,-export_dynamic")
endif()

find_package(CUDAToolkit REQUIRED)
#if (INTERNALFLAGCALC_CUDA)
#    set_target_properties(flagcalc PROPERTIES
#            CUDA_SEPARABLE_COMPILATION ON)
#    target_compile_definitions(flagcalc PRIVATE FLAGCALC_CMAKE_CUDA)
# endif ()

set_property(TARGET flagcalc PROPERTY CXX_STANDARD 20)

if (ENABLE_CUDA)
    set_target_properties(flagcalc PROPERTIES
            CUDA_SEPARABLE_COMPILATION ON)
    target_compile_definitions(flagcalc PRIVATE FLAGCALC_CMAKE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(flagcalc_core PUBLIC
            CUDA::cudart
            # include any other libraries flagcalc_core uses (e.g., Boost::regex, scs, BLAS)
    )

endif ()

target_link_libraries(flagcalc PRIVATE flagcalc_core)

find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Embed)
find_package(pybind11 REQUIRED)

# Use PUBLIC so both flagcalc and explore inherit include paths AND linker flags
target_link_libraries(flagcalc_core PUBLIC
        Python3::Python
        pybind11::embed
        # include any other libraries flagcalc_core uses (e.g., Boost::regex, scs, BLAS)
)

# Passes APP_NAME="flagcalc" to the compiler
target_compile_definitions(flagcalc PRIVATE
        APP_NAME="${CMAKE_PROJECT_NAME}"
)

target_compile_definitions(flagcalc PRIVATE
        UMBRELLA_NAME="flagcalc"
)

# In debug mode find the .json config file in the CLionProjects project folder
#target_compile_definitions(flagcalc_core PUBLIC
#        $<$<CONFIG:Debug>:DEV_CONFIG_DIR="${CMAKE_SOURCE_DIR}/config">
#)

if(WIN32)
    set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

set_target_properties(flagcalc PROPERTIES
        ENABLE_EXPORTS ON
        WINDOWS_EXPORT_ALL_SYMBOLS ON
)
#target_compile_options(flagcalc PRIVATE -fsanitize=address -fno-omit-frame-pointer -g)
#target_link_options(flagcalc PRIVATE -fsanitize=address)

#add_compile_options(-fsanitize=address -g)
#add_link_options(-fsanitize=address)
