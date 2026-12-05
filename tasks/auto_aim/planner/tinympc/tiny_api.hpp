// =============================================================================
// tinympc/tiny_api.hpp —— 【第三方代码（CMU TinyMPC）】
//
// 对外接口层。本项目只用到 5 个函数（见 planner.cpp）：
//   tiny_setup            : 一次性分配并编译问题（A/B/Q/R/N/xmin/xmax/umin/umax）
//   tiny_set_x0           : 设置初值 x0
//   tiny_set_x_ref        : 设置参考轨迹
//   tiny_set_bound_constraints : 设置状态/控制上下界
//   tiny_solve            : 求解，结果在 solver->solution 里
//
// ⚠️ tiny_setup 返回的是**裸指针 TinySolver***，没有配套的 destroy 函数被调用，
//    所以每次构造 Planner 都会泄漏两块求解器（自瞄的 yaw / pitch 各一块）。
//    求解器只在启动时构造一次，泄漏量固定，不会累积——但严格说是资源泄漏。
// =============================================================================

#pragma once

#include <iostream>
#include "admm.hpp"

#ifdef __cplusplus
extern "C" {
#endif

int tiny_setup(TinySolver** solverp,
                tinyMatrix Adyn, tinyMatrix Bdyn, tinyMatrix fdyn, tinyMatrix Q, tinyMatrix R, 
                tinytype rho, int nx, int nu, int N, int verbose);
int tiny_set_bound_constraints(TinySolver* solver,
                    tinyMatrix x_min, tinyMatrix x_max,
                    tinyMatrix u_min, tinyMatrix u_max);
int tiny_set_cone_constraints(TinySolver* solver,
                              VectorXi Acu, VectorXi qcu, tinyVector cu,
                              VectorXi Acx, VectorXi qcx, tinyVector cx);
int tiny_set_linear_constraints(TinySolver* solver,
                               tinyMatrix Alin_x, tinyVector blin_x,
                               tinyMatrix Alin_u, tinyVector blin_u);
int tiny_precompute_and_set_cache(TinyCache *cache, 
                                    tinyMatrix Adyn, tinyMatrix Bdyn, tinyMatrix fdyn, tinyMatrix Q, tinyMatrix R,
                                    int nx, int nu, tinytype rho, int verbose);

void compute_sensitivity_matrices(TinyCache *cache,
                                 tinyMatrix Adyn, tinyMatrix Bdyn, tinyMatrix Q, tinyMatrix R,
                                 int nx, int nu, tinytype rho, int verbose);

int tiny_update_matrices_with_derivatives(TinyCache *cache, tinytype delta_rho);
int tiny_solve(TinySolver *solver);

int tiny_update_settings(TinySettings* settings,
                            tinytype abs_pri_tol, tinytype abs_dua_tol, 
                            int max_iter, int check_termination, 
                            int en_state_bound, int en_input_bound,
                            int en_state_soc, int en_input_soc,
                            int en_state_linear, int en_input_linear);
int tiny_set_default_settings(TinySettings* settings);

int tiny_set_x0(TinySolver* solver, tinyVector x0);
int tiny_set_x_ref(TinySolver* solver, tinyMatrix x_ref);
int tiny_set_u_ref(TinySolver* solver, tinyMatrix u_ref);

/**
 * Initialize sensitivity matrices for adaptive rho
 * 
 * @param solver Pointer to solver
 */
void tiny_initialize_sensitivity_matrices(TinySolver *solver);

int tiny_setup_state_soc_constraints(TinySolver *solver, 
                                    tinyVector Acx, tinyVector qcx, tinyVector cx, 
                                    int numStateCones);
                                    
int tiny_setup_input_soc_constraints(TinySolver *solver, 
                                    tinyVector Acu, tinyVector qcu, tinyVector cu, 
                                    int numInputCones);

#ifdef __cplusplus
}
#endif