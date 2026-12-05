// =============================================================================
// tinympc/admm.hpp —— 【第三方代码（CMU TinyMPC）】
//
// ADMM（交替方向乘子法）求解器的声明。核心循环在 admm.cpp：
//   每次迭代做三件事：更新状态轨迹 x、更新控制 u、更新对偶变量
//   迭代次数固定（不判断收敛），所以求解时间是**确定**的——这对实时控制很重要。
// =============================================================================

#pragma once

#include "types.hpp"

#ifdef __cplusplus
extern "C" {
#endif

int solve(TinySolver *solver);

void update_primal(TinySolver *solver);
void backward_pass_grad(TinySolver *solver);
void forward_pass(TinySolver *solver);
void update_slack(TinySolver *solver);
void update_dual(TinySolver *solver);
void update_linear_cost(TinySolver *solver);
bool termination_condition(TinySolver *solver);

/**
 * Project a vector s onto the second order cone defined by mu
 * @param s, mu
 * @return projection onto cone if s is outside cone. Return s if s is inside cone.
*/
tinyVector project_soc(tinyVector s, float mu);

/**
 * Project a vector z onto a hyperplane defined by a^T z = b
 * Implements equation (21): ΠH(z) = z - (⟨z, a⟩ − b)/||a||² * a
 * @param z Vector to project
 * @param a Normal vector of the hyperplane
 * @param b Offset of the hyperplane
 * @return Projection of z onto the hyperplane
 */
tinyVector project_hyperplane(const tinyVector& z, const tinyVector& a, tinytype b);
#ifdef __cplusplus
}
#endif