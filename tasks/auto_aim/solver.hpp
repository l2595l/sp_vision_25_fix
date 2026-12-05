#ifndef AUTO_AIM__SOLVER_HPP
#define AUTO_AIM__SOLVER_HPP

#include <Eigen/Dense>  // 必须在opencv2/core/eigen.hpp上面
#include <Eigen/Geometry>
#include <opencv2/core/eigen.hpp>

#include "armor.hpp"

// =============================================================================
// solver.hpp —— 从"像素"到"世界坐标"的坐标变换层
//
// 【三条坐标链】（每次 solve 都走一遍）
//   像素 (u,v)
//     → 相机系 (Xc,Yc,Zc)          cv::solvePnP + 内参 + 畸变
//     → 云台系                     乘 R_camera2gimbal_ 并加 t_camera2gimbal_（手眼标定）
//     → 世界系                     乘 R_gimbal2world_（由 IMU 四元数实时给出）
//
// 【为什么用 solvePnP 而不是深度估计】
//   装甲板是已知尺寸的平面刚体（小装甲板 133×55mm，大的 220×55mm），四个角点已知，
//   单目 PnP 就能解出完整 6DoF 位姿。这也是"必须用关键点检测"的原因：
//   有 4 个精确角点才能解 PnP，只有框的中心点是不够的。
//
// 【单目的固有歧义】
//   平面目标在单目下有"翻转歧义"（IPPE 会给出两个解），且 yaw 对重投影误差影响很弱
//   → PnP 解出的 yaw 抖动很大。所以 optimize_yaw 会固定其它自由度、只扫描 yaw，
//     取重投影误差最小的那个。这是这份代码最关键的一个工程技巧。
// =============================================================================

namespace auto_aim
{
class Solver
{
public:
  explicit Solver(const std::string & config_path);

  // 取当前"云台系 → 世界系"的旋转（Aimer 计算 pitch/yaw 时要用）
  Eigen::Matrix3d R_gimbal2world() const;

  // 由 IMU 四元数更新 R_gimbal2world_。每帧调用一次（standard.cpp 里在 solve 之前）
  void set_R_gimbal2world(const Eigen::Quaterniond & q);

  // 核心：给一块装甲板的 4 个像素角点，解出它在世界系的位置与朝向。
  // 结果写回 armor.xyz_in_world / armor.ypr_in_world（原地修改，所以参数非 const）
  void solve(Armor & armor) const;

  // 把"已知世界坐标 + yaw"的装甲板重新投影回像素，用于：
  //   ① optimize_yaw 里评估候选 yaw 的好坏 ② 可视化时画预测框
  std::vector<cv::Point2f> reproject_armor(
    const Eigen::Vector3d & xyz_in_world, double yaw, ArmorType type, ArmorName name) const;

  // 前哨站专用：前哨站是三层结构，pitch 也需要搜索（普通装甲板不需要）
  double oupost_reprojection_error(Armor armor, const double & picth);

  // 世界坐标 → 像素（可视化用，不带畸变模型的反向）
  std::vector<cv::Point2f> world2pixel(const std::vector<cv::Point3f> & worldPoints);

private:
  cv::Mat camera_matrix_;            // 3×3 内参（calibration/calibrate_camera 产出）
  cv::Mat distort_coeffs_;           // 畸变系数（k1,k2,p1,p2,k3）
  Eigen::Matrix3d R_gimbal2imubody_; // IMU 安装姿态（手眼标定）
  Eigen::Matrix3d R_camera2gimbal_;  // 相机 → 云台（手眼标定）
  Eigen::Vector3d t_camera2gimbal_;  // 相机光心在云台系的位置（平移，单位米）
  Eigen::Matrix3d R_gimbal2world_;   // 实时更新的云台绝对姿态

  // 见文件头说明：固定其它自由度、只扫 yaw，取重投影误差最小者
  void optimize_yaw(Armor & armor) const;

  // 给定 yaw 时的重投影误差（像素平方和）。
  // inclined = 候选 yaw 相对搜索中心的偏移，SJTU_cost 用它做加权
  double armor_reprojection_error(const Armor & armor, double yaw, const double & inclined) const;
  double SJTU_cost(
    const std::vector<cv::Point2f> & cv_refs, const std::vector<cv::Point2f> & cv_pts,
    const double & inclined) const;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__SOLVER_HPP