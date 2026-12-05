// =============================================================================
// calibrate_handeye.cpp —— 手眼标定（相机相对云台的位置与姿态）
//
// 【为什么需要它】
//   solvePnP 解出来的是"目标在相机坐标系"下的位置。要变成世界坐标，中间要过两级：
//     相机 → 云台（静态，就是这里标出来的 R_camera2gimbal / t_camera2gimbal）
//     云台 → 世界（动态，由 IMU 每帧提供）
//   第一级是机械安装误差：相机装在云台上，偏 0.5° → 10 米外偏 9cm。
//
// 【输入的约定（很容易搞错）】
//   assets/img_with_q/ 里每张图要有两个文件：
//     1.jpg  —— 云台转到某个姿态时拍的标定板照片
//     1.txt  —— **同一时刻**的 IMU 四元数，格式 "w x y z"（空格分隔）
//   图和张必须严格配对，哪怕差一帧都会让标定结果偏。
//
// 【算法的前提】
//   标定板固定在世界里不动，云台转一圈拍 N 张。对每一对 (云台位姿, 板位姿)
//   都能列一个 AX = XB 方程，cv::calibrateHandEye 用 Tsai-Lenz 等方法解出 X。
//   注意传参顺序是 (R_gripper2base, t_gripper2base, R_target2cam, t_target2cam)。
//   这里"gripper"=云台，"target"=标定板。
//
// 【R_gimbal2imubody 是什么】
//   IMU 芯片装在云台上的姿态。q 是 IMU 在世界系下的姿态，要换成云台姿态得多绕一层：
//     R_gimbal2world = R_gimbal2imubodyᵀ · R_imubody2imuabs · R_gimbal2imubody
//   这个矩阵本身是用另一个标定工具（calibrate_robotworld_handeye）标出来的，
//   已经写在 calibration.yaml 里，这里只是**读出来用**。
//
// 【最后算的"偏角"是什么意思】
//   R_gimbal2ideal = [0 -1 0; 0 0 -1; 1 0 0] 是"相机理想安装朝向"（光轴朝前、x 朝右）。
//   与实测 R_camera2gimbal 一比，得到 yaw/pitch/roll 三个安装偏差角。
//   这三个数只是给人看的参考，不参与解算——真正的补偿在 Solver 里做。
// =============================================================================

#include <fmt/core.h>
#include <yaml-cpp/yaml.h>

#include <Eigen/Dense>  // 必须在opencv2/core/eigen.hpp上面
#include <fstream>
#include <opencv2/core/eigen.hpp>
#include <opencv2/opencv.hpp>

#include "tools/img_tools.hpp"
#include "tools/math_tools.hpp"

const std::string keys =
  "{help h usage ? |                          | 输出命令行参数说明}"
  "{config-path c  | configs/calibration.yaml | yaml配置文件路径 }"
  "{@input-folder  | assets/img_with_q        | 输入文件夹路径   }";

// 标定板圆心的 3D 坐标（mm）
std::vector<cv::Point3f> centers_3d(const cv::Size & pattern_size, const float center_distance)
{
  std::vector<cv::Point3f> centers_3d;

  for (int i = 0; i < pattern_size.height; i++)
    for (int j = 0; j < pattern_size.width; j++)
      centers_3d.push_back({j * center_distance, i * center_distance, 0});

  return centers_3d;
}

// 读同名的 .txt：一行四个数 "w x y z"
// ⚠️ 没有错误处理：文件不存在/格式不对时 q 是未初始化的（w/x/y/z 未赋初值）
Eigen::Quaterniond read_q(const std::string & q_path)
{
  std::ifstream q_file(q_path);
  double w, x, y, z;
  q_file >> w >> x >> y >> z;
  return {w, x, y, z};
}

// 逐张读图：解出板在相机系下的位姿，同时算出该时刻云台在世界系下的位姿
void load(
  const std::string & input_folder, const std::string & config_path,
  std::vector<double> & R_gimbal2imubody_data, std::vector<cv::Mat> & R_gimbal2world_list,
  std::vector<cv::Mat> & t_gimbal2world_list, std::vector<cv::Mat> & rvecs,
  std::vector<cv::Mat> & tvecs)
{
  // 读取yaml参数
  auto yaml = YAML::LoadFile(config_path);
  auto pattern_cols = yaml["pattern_cols"].as<int>();
  auto pattern_rows = yaml["pattern_rows"].as<int>();
  auto center_distance_mm = yaml["center_distance_mm"].as<double>();
  R_gimbal2imubody_data = yaml["R_gimbal2imubody"].as<std::vector<double>>();
  auto camera_matrix_data = yaml["camera_matrix"].as<std::vector<double>>();
  auto distort_coeffs_data = yaml["distort_coeffs"].as<std::vector<double>>();

  cv::Size pattern_size(pattern_cols, pattern_rows);
  // 手眼标定的前提是内参已经标过——这里直接复用 calibration.yaml 里的结果
  Eigen::Matrix<double, 3, 3, Eigen::RowMajor> R_gimbal2imubody(R_gimbal2imubody_data.data());
  cv::Matx33d camera_matrix(camera_matrix_data.data());
  cv::Mat distort_coeffs(distort_coeffs_data);

  for (int i = 1; true; i++) {
    // 读取图片和对应四元数
    auto img_path = fmt::format("{}/{}.jpg", input_folder, i);
    auto q_path = fmt::format("{}/{}.txt", input_folder, i);
    auto img = cv::imread(img_path);
    Eigen::Quaterniond q = read_q(q_path);
    if (img.empty()) break;

    // 计算云台的欧拉角：把 IMU 的姿态转到云台系
    Eigen::Matrix3d R_imubody2imuabs = q.toRotationMatrix();
    Eigen::Matrix3d R_gimbal2world =
      R_gimbal2imubody.transpose() * R_imubody2imuabs * R_gimbal2imubody;
    Eigen::Vector3d ypr = tools::eulers(R_gimbal2world, 2, 1, 0) * 57.3;  // degree

    // 在图片上显示云台的欧拉角，用来检验R_gimbal2imubody是否正确
    // 肉眼验证：手动转云台时这三个角应该跟着连续变化，且量级合理（不是乱跳）
    auto drawing = img.clone();
    tools::draw_text(drawing, fmt::format("yaw   {:.2f}", ypr[0]), {40, 40}, {0, 0, 255});
    tools::draw_text(drawing, fmt::format("pitch {:.2f}", ypr[1]), {40, 80}, {0, 0, 255});
    tools::draw_text(drawing, fmt::format("roll  {:.2f}", ypr[2]), {40, 120}, {0, 0, 255});

    // 识别标定板
    std::vector<cv::Point2f> centers_2d;
    auto success = cv::findCirclesGrid(img, pattern_size, centers_2d);  // 默认是对称圆点图案

    // 显示识别结果
    cv::drawChessboardCorners(drawing, pattern_size, centers_2d, success);
    cv::resize(drawing, drawing, {}, 0.5, 0.5);  // 显示时缩小图片尺寸
    cv::imshow("Press any to continue", drawing);
    cv::waitKey(0);

    // 输出识别结果
    fmt::print("[{}] {}\n", success ? "success" : "failure", img_path);
    if (!success) continue;

    // 计算所需的数据
    // 云台在世界系的平移设为 0：手眼标定只关心相对旋转（云台是转动的，不平移）
    // 这也是为什么最终只能标出 R，t 主要靠 PnP 的绝对尺度——实际上 t 也能标出来，
    // 因为 AX=XB 的 A 里包含云的平移（这里恒为 0，所以 t 的估计主要来自转动支点）
    cv::Mat t_gimbal2world = (cv::Mat_<double>(3, 1) << 0, 0, 0);
    cv::Mat R_gimbal2world_cv;
    cv::eigen2cv(R_gimbal2world, R_gimbal2world_cv);
    cv::Mat rvec, tvec;
    auto centers_3d_ = centers_3d(pattern_size, center_distance_mm);
    // 板在相机系下的位姿（单位 mm，后面 t_camera2gimbal 会 /1e3 转成 m）
    cv::solvePnP(
      centers_3d_, centers_2d, camera_matrix, distort_coeffs, rvec, tvec, false, cv::SOLVEPNP_IPPE);

    // 记录所需的数据
    R_gimbal2world_list.emplace_back(R_gimbal2world_cv);
    t_gimbal2world_list.emplace_back(t_gimbal2world);
    rvecs.emplace_back(rvec);
    tvecs.emplace_back(tvec);
  }
}

// 输出 R_gimbal2imubody（原样回写）+ R_camera2gimbal + t_camera2gimbal
void print_yaml(
  const std::vector<double> & R_gimbal2imubody_data, const cv::Mat & R_camera2gimbal,
  const cv::Mat & t_camera2gimbal, const Eigen::Vector3d & ypr)
{
  YAML::Emitter result;
  std::vector<double> R_camera2gimbal_data(
    R_camera2gimbal.begin<double>(), R_camera2gimbal.end<double>());
  std::vector<double> t_camera2gimbal_data(
    t_camera2gimbal.begin<double>(), t_camera2gimbal.end<double>());

  result << YAML::BeginMap;
  result << YAML::Key << "R_gimbal2imubody";
  result << YAML::Value << YAML::Flow << R_gimbal2imubody_data;
  result << YAML::Newline;
  result << YAML::Newline;
  result << YAML::Comment(fmt::format(
    "相机同理想情况的偏角: yaw{:.2f} pitch{:.2f} roll{:.2f} degree", ypr[0], ypr[1], ypr[2]));
  result << YAML::Key << "R_camera2gimbal";
  result << YAML::Value << YAML::Flow << R_camera2gimbal_data;
  result << YAML::Key << "t_camera2gimbal";
  result << YAML::Value << YAML::Flow << t_camera2gimbal_data;
  result << YAML::Newline;
  result << YAML::EndMap;

  fmt::print("\n{}\n", result.c_str());
}

int main(int argc, char * argv[])
{
  // 读取命令行参数
  cv::CommandLineParser cli(argc, argv, keys);
  if (cli.has("help")) {
    cli.printMessage();
    return 0;
  }
  auto input_folder = cli.get<std::string>(0);
  auto config_path = cli.get<std::string>("config-path");

  // 从输入文件夹中加载标定所需的数据
  std::vector<double> R_gimbal2imubody_data;
  std::vector<cv::Mat> R_gimbal2world_list, t_gimbal2world_list;
  std::vector<cv::Mat> rvecs, tvecs;
  load(
    input_folder, config_path, R_gimbal2imubody_data, R_gimbal2world_list, t_gimbal2world_list,
    rvecs, tvecs);

  // 手眼标定
  // 参数顺序：(云台旋转, 云台平移, 板在相机系的旋转, 板在相机系的平移)
  // 默认方法 TSAI；样本需要"绕至少两个轴转动"，只转 yaw 会退化
  cv::Mat R_camera2gimbal, t_camera2gimbal;
  cv::calibrateHandEye(
    R_gimbal2world_list, t_gimbal2world_list, rvecs, tvecs, R_camera2gimbal, t_camera2gimbal);
  t_camera2gimbal /= 1e3;  // mm to m

  // 计算相机同理想情况的偏角
  // R_gimbal2ideal 是"相机光轴正对前方、x 轴朝右"的理想朝向
  Eigen::Matrix3d R_camera2gimbal_eigen;
  cv::cv2eigen(R_camera2gimbal, R_camera2gimbal_eigen);
  Eigen::Matrix3d R_gimbal2ideal{{0, -1, 0}, {0, 0, -1}, {1, 0, 0}};
  Eigen::Matrix3d R_camera2ideal = R_gimbal2ideal * R_camera2gimbal_eigen;
  Eigen::Vector3d ypr = tools::eulers(R_camera2ideal, 1, 0, 2) * 57.3;  // degree

  // 输出yaml
  print_yaml(R_gimbal2imubody_data, R_camera2gimbal, t_camera2gimbal, ypr);
}
