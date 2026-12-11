add_library(ed-native-extensions STATIC resource_registry.cpp)
set_target_properties(ed-native-extensions PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(ed-native-extensions PUBLIC cxx_std_11)
target_include_directories(ed-native-extensions PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
