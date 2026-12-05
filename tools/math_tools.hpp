// =============================================================================
// math_tools.hpp —— 全项目共用的数学小工具（被 Solver / Target / Tracker 反复调用）
//
// 【两类东西混在一起】
//   1. 角度与坐标变换：limit_rad / eulers / rotation_matrix / xyz2ypd / ypd2xyz
//   2. 雅可比矩阵：xyz2ypd_jacobian / ypd2xyz_jacobian
//      这两个是 EKF 观测方程的关键——Target 的 h_jacobian 就是用它们拼出来的，
//      因为"整车状态 → 装甲板世界坐标 → 球坐标观测"这条链的最后一步正是 xyz2ypd。
//
// 【坐标约定】（全项目统一，改之前务必确认）
//   yaw   : 绕 z 轴，右手系，从 +x 转向 +y 为正
//   pitch : 抬头为正（与云台实际"抬头/低头"的符号相反，Aimer 里会取负）
//   distance : 欧氏距离，不是水平距离
// =============================================================================

#ifndef TOOLS__MATH_TOOLS_HPP
#define TOOLS__MATH_TOOLS_HPP

#include <Eigen/Geometry>
#include <chrono>

namespace tools
{
// 将弧度值限制在(-pi, pi]
double limit_rad(double angle);

// 四元数转欧拉角
// x = 0, y = 1, z = 2
// e.g. 先绕z轴旋转，再绕y轴旋转，最后绕x轴旋转：axis0=2, axis1=1, axis2=0
// 参考：https://github.com/evbernardes/quaternion_to_euler
// 注意：axis 的顺序是"施加顺序"，extrinsic=true 表示绕固定轴（世界系）旋转
Eigen::Vector3d eulers(
  Eigen::Quaterniond q, int axis0, int axis1, int axis2, bool extrinsic = false);

// 旋转矩阵转欧拉角
// x = 0, y = 1, z = 2
// e.g. 先绕z轴旋转，再绕y轴旋转，最后绕x轴旋转：axis0=2, axis1=1, axis2=0
Eigen::Vector3d eulers(Eigen::Matrix3d R, int axis0, int axis1, int axis2, bool extrinsic = false);

// 欧拉角转旋转矩阵
// zyx:先绕z轴旋转，再绕y轴旋转，最后绕x轴旋转
Eigen::Matrix3d rotation_matrix(const Eigen::Vector3d & ypr);

// 直角坐标系转球坐标系
// ypd为yaw、pitch、distance的缩写
//   yaw   = atan2(y, x)
//   pitch = atan2(z, sqrt(x²+y²))   注意：这里是"仰角"，抬头为正
//   distance = norm(xyz)
Eigen::Vector3d xyz2ypd(const Eigen::Vector3d & xyz);

// 直角坐标系转球坐标系转换函数对xyz的雅可比矩阵
// 3×3，EKF 观测方程里 H = J_xyz2ypd · J_状态→xyz 的后半部分
Eigen::MatrixXd xyz2ypd_jacobian(const Eigen::Vector3d & xyz);

// 球坐标系转直角坐标系（xyz2ypd 的逆）
Eigen::Vector3d ypd2xyz(const Eigen::Vector3d & ypd);

// 球坐标系转直角坐标系转换函数对xyz的雅可比矩阵
// 注意：函数名说"对 xyz"，实际是**对 ypd 求导**（3×3），命名有误导
Eigen::MatrixXd ypd2xyz_jacobian(const Eigen::Vector3d & ypd);

// 计算时间差a - b，单位：s
double delta_time(
  const std::chrono::steady_clock::time_point & a, const std::chrono::steady_clock::time_point & b);

// 向量夹角 总是返回 0 ~ pi 来自SJTU
// 用法：判断两块装甲板是否"朝向接近"（Tracker 匹配用）
double get_abs_angle(const Eigen::Vector2d & vec1, const Eigen::Vector2d & vec2);

// 返回输入值的平方
template <typename T>
T square(T const & a)
{
  return a * a;
};

// 把 input 钳制到 [min, max]；若 min > max 行为未定义（当前实现先比 min 再比 max）
double limit_min_max(double input, double min, double max);
}  // namespace tools

#endif  // TOOLS__MATH_TOOLS_HPP
