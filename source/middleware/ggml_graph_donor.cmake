# Optional, pinned source projection. Keep the GGML checkout immutable.
function(ed_attach_ggml_graph_donor base donor output_include)
    if(NOT TARGET ggml-base)
        message(FATAL_ERROR "GGML graph donor requires the ggml-base target")
    endif()
    set(paths
        "${base}/include/ggml.h"
        "${base}/src/ggml-impl.h"
        "${base}/src/ggml-backend-impl.h"
        "${donor}/src/ggml-graph.cpp"
        "${donor}/include/ggml-graph.h")
    set(hashes
        115de251eb57d796ae73dd7f7bb1ab6551b8002dafc40a74bad1eab33c4f56fc
        7848bb1c7061994cf44ca7f87132f10ed0c0b8e060ce06c70e082ee11f215d4e
        559808cf0ebe3a29ad5e08c9dac6ea458d90261cc4bb9f02294fa7071c61648f
        365e9dd4cd06b4b1bec0d592de113cc23919d73e11027729b0b96418d1cd8ffd
        91f845e90d0cd4f83f8e86cdc76baf46730e29c0ba40c3cc21a0cea07bd275e1)
    foreach(i RANGE 0 4)
        list(GET paths ${i} path)
        list(GET hashes ${i} expected)
        if(NOT EXISTS "${path}")
            message(FATAL_ERROR "GGML graph donor missing pinned input: ${path}")
        endif()
        file(SHA256 "${path}" actual)
        if(NOT actual STREQUAL expected)
            message(FATAL_ERROR "GGML graph donor input changed; revalidate before including: ${path}")
        endif()
    endforeach()
    set(dir "${CMAKE_CURRENT_BINARY_DIR}/ggml-graph-donor")
    file(MAKE_DIRECTORY "${dir}")
    foreach(rel src/ggml-graph.cpp include/ggml-graph.h)
        get_filename_component(name "${rel}" NAME)
        file(CREATE_LINK "${donor}/${rel}" "${dir}/${name}" SYMBOLIC RESULT result)
        if(NOT result STREQUAL "0")
            message(FATAL_ERROR "Could not reference GGML graph donor source: ${result}")
        endif()
    endforeach()
    target_sources(ggml-base PRIVATE "${dir}/ggml-graph.cpp")
    set(${output_include} "${dir}" PARENT_SCOPE)
endfunction()
