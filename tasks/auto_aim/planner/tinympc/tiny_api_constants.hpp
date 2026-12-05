// =============================================================================
// tinympc/tiny_api_constants.hpp —— 【第三方代码（CMU TinyMPC）】
//
// 求解器默认参数：最大迭代次数、收敛容差、rho 初值等。
// planner.cpp 没有覆盖这些值，也就是说 MPC 用的是默认设置。
// 想让它更快可以降 max_iter（代价是轨迹精度略降）。
// =============================================================================

#pragma once


// Default settings
#define TINY_DEFAULT_ABS_PRI_TOL        (1e-03)
#define TINY_DEFAULT_ABS_DUA_TOL        (1e-03)
#define TINY_DEFAULT_MAX_ITER           (1000)
#define TINY_DEFAULT_CHECK_TERMINATION  (1)
#define TINY_DEFAULT_EN_STATE_BOUND     (1)
#define TINY_DEFAULT_EN_INPUT_BOUND     (1)
#define TINY_DEFAULT_EN_STATE_SOC       (0)
#define TINY_DEFAULT_EN_INPUT_SOC       (0)
#define TINY_DEFAULT_EN_STATE_LINEAR    (0)
#define TINY_DEFAULT_EN_INPUT_LINEAR    (0)
