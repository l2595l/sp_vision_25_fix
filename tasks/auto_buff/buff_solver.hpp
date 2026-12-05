// ============================================================================
// buff_solver.hpp —— 能量机关解算
//
// ★ 理解这个文件的关键，是先弄清它定义的「buff 坐标系」：
//
//   x 轴  = 圆盘法向（垂直于圆盘，朝外）
//   yz 平面 = 圆盘所在平面
//   原点   = 圆盘中心
//
// 而 OBJECT_POINTS 描述的是**单个扇叶**的 7 个关键点，不是 5 个扇叶。
// 因为 target 扇叶被「约定」放在固定的 (0, 0, 0.7) 位置——
// 也就是说这个坐标系**跟着 target 扇叶一起转**。
//
// 好处是：解出 target 的位姿就是解出整个圆盘的朝向，不需要先知道圆盘转到哪了。
// 代价是：每换一个 target，坐标系就跳一次（旋转 θ 的整数倍）。
//
// 尺寸（单位：米，来自 RM 场地规格）：
//   圆盘半径       0.7
//   扇叶高度       0.254（0.827 - 0.573）
//   扇叶半宽       0.127
//   扇叶内侧参考点 0.22（用来指明「圆心方向」）
// ============================================================================

#ifndef AUTO_BUFF__SOLVER_HPP
#define AUTO_BUFF__SOLVER_HPP

#include <yaml-cpp/yaml.h>

#include <Eigen/Dense>  // 必须在opencv2/core/eigen.hpp上面
#include <opencv2/core/eigen.hpp>
#include <optional>

#include "buff_type.hpp"
#include "tools/math_tools.hpp"
namespace auto_buff
{
// 旋转角度
// 5 个扇叶均匀分布，所以相邻扇叶差 72°。这个常量用于「从 target 推算其余扇叶位置」。
const double THETA = 2.0 * CV_PI / 5.0;  // 2/5π

class Solver
{
public:
  explicit Solver(const std::string & config_path);

  Eigen::Matrix3d R_gimbal2world() const;

  // 和 auto_aim::Solver 的同名函数**逻辑完全一样**（用同一套手眼标定矩阵），
  // 但两个类各自持有一份配置，互不共享。所以打符和自瞄的 R_gimbal2imubody
  // 如果配得不一样，会得到不同的世界坐标系。
  void set_R_gimbal2world(const Eigen::Quaterniond & q);

  // 解算：输入检测/组装好的 PowerRune，原地填充 xyz_in_world / ypr_in_world / blade_*。
  // 注意参数是 optional 引用，如果为空直接返回——所以调用方不用先判空。
  void solve(std::optional<PowerRune> & ps) const;

  // 调试用：把 buff 坐标系的点投影回像素，用来检查解算准不准。
  cv::Point2f point_buff2pixel(cv::Point3f x);

  // 调试用：给定世界坐标 + yaw + roll，重投影出 7 个关键点的像素位置。
  // 注意参数名 row 其实是 roll（滚转角），不是「行」。
  std::vector<cv::Point2f> reproject_buff(
    const Eigen::Vector3d & xyz_in_world, double yaw, double row) const;

private:
  cv::Mat camera_matrix_;
  cv::Mat distort_coeffs_;
  Eigen::Matrix3d R_gimbal2imubody_;
  Eigen::Matrix3d R_camera2gimbal_;
  Eigen::Vector3d t_camera2gimbal_;
  Eigen::Matrix3d R_gimbal2world_;

  // 最近一次 solvePnP 的结果，缓存在成员里供 point_buff2pixel 复用。
  // 也就是说这些函数**不线程安全**，且依赖调用顺序（必须先 solve 再投影）。
  cv::Vec3d rvec_, tvec_;

  // 旧设计的残留：为 5 个扇叶各生成一份 3D 点（用 compute_rotated_points 旋转得到）。
  // 现在改成「只描述 target 扇叶 + 坐标系跟随 target 旋转」，所以这段被注释掉了。
  // std::vector<std::vector<cv::Point3f>> OBJECT_POINTS = {
  //   {cv::Point3f(0, 160e-3, 858.5e-3), cv::Point3f(0, -160e-3, 858.5e-3),
  //    cv::Point3f(0, -186e-3, 541.5e-3), cv::Point3f(0, 186e-3, 541.5e-3),
  //    cv::Point3f(0, 0, 700e-3)},
  //   {},
  //   {},
  //   {},
  //   {}};  // 单位：米

  // ★ 当前使用的 3D 点表：**一个扇叶的 7 个点**，加上圆心。
  // 索引对应的语义（和 FanBlade.points 一一对应）：
  //   0  (0,0,0.827)      扇叶顶端
  //   1  (0,0.127,0.700)  右上
  //   2  (0,0,0.573)      底端
  //   3  (0,-0.127,0.700) 左下
  //   4  (0,0,0.700)      扇叶中心
  //   5  (0,0,0.220)      内侧参考点（用来指明圆心方向）
  //   6  (0,0,0)          圆盘中心
  //
  // 注意 0~3 的排列是「上→右→下→左」，**顺时针**，且第一个点是顶端而不是左上角。
  // 这和装甲板的「左上→右上→右下→左下」完全不同，直接照搬装甲板代码会解错。
  //
  // 旁边的 TODO 说明作者也知道这些尺寸是手填的（不同赛季装置尺寸可能变）。
  const std::vector<cv::Point3f> OBJECT_POINTS = {
    cv::Point3f(0, 0, 827e-3), cv::Point3f(0, 127e-3, 700e-3),
    cv::Point3f(0, 0, 573e-3), cv::Point3f(0, -127e-3, 700e-3),
    cv::Point3f(0, 0, 700e-3), cv::Point3f(0, 0, 220e-3),
    cv::Point3f(0, 0, 0)};  // 单位：米

  // 函数：生成绕x轴旋转的旋转矩阵
  // 注意是绕 **x 轴**，因为 x 是圆盘法向，扇叶在 yz 平面内转。
  cv::Matx33f rotation_matrix(double angle) const;

  // 函数：旋转点并填充到 OBJECT_POINTS 中
  // 只服务于旧设计（5 份点表），当前调用点被注释掉了。
  void compute_rotated_points(std::vector<std::vector<cv::Point3f>> & object_points);
};
}  // namespace auto_buff
#endif  // AUTO_AIM__SOLVER_HPP
