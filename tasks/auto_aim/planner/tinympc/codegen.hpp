// =============================================================================
// tinympc/codegen.hpp —— 【第三方代码（CMU TinyMPC）】
//
// 把求解器导出成纯 C 代码（给没有 C++/Eigen 的单片机用）。
// ⚠️ 本项目**从未启用**：CMakeLists 里的 if(USING_CODEGEN) 分支所依赖的宏
//    在全项目中没有任何地方定义。属于"留了接口但没走这条路"的死代码。
// =============================================================================

#pragma once

#include "types.hpp"

#ifdef __cplusplus
extern "C" {
#endif

    int tiny_codegen(TinySolver* solver, const char* output_dir, int verbose);

    int tiny_codegen_with_sensitivity(TinySolver* solver, const char* output_dir,
                                     tinyMatrix* dK, tinyMatrix* dP,
                                     tinyMatrix* dC1, tinyMatrix* dC2, int verbose);
                                     
    int codegen_create_directories(const char* output_dir, int verbose);
    int codegen_data_header(const char* output_dir, int verbose);
    int codegen_data_source(TinySolver* solver, const char* output_dir, int verbose);
    int codegen_example(const char* output_dir, int verbose);
    

#ifdef __cplusplus
}
#endif