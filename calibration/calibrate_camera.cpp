// =============================================================================
// calibrate_camera.cpp —— 相机内参 + 畸变标定
//
// 【产出】要粘进 configs/*.yaml 的两段：
//   camera_matrix : 3×3 内参 [fx 0 cx; 0 fy cy; 0 0 1]
//   distort_coeffs: [k1 k2 p1 p2 k3]
// 这两个数决定了 solvePnP 的精度，**不要手改**，只能重标。
//
// 【流程】
//   1. 从 assets/img_with_q/ 里按 1.jpg, 2.jpg ... 顺序读图（读到空为止）
//   2. 每张图用 findCirclesGrid 找圆心（对称圆点标定板，不是棋盘格！）
//   3. 逐张人工确认（弹窗 + 等按键），失败的跳过
//   4. cv::calibrateCamera 统一求解，打平均重投影误差
//   5. 打印可直接粘贴的 yaml
//
// 【两个关键选择】
//   CALIB_FIX_K3：视场角小、画面边缘畸变轻微，估计 k3 会引入不稳定，所以固定不估。
//   TermCriteria 迭代次数设 100（默认 30）：作者实测 30 次时结果会发散。
//
// ⚠️ center_distance_mm 必须与标定板实物一致（圆心间距，不是格边长）。
//    标定板上印的是 6×9 或 11×9 之类，注意 pattern_cols/pattern_rows 要按
//    "圆心个数"填，不是格子数（差 1）。
// =============================================================================

#include <fmt/core.h>
#include <yaml-cpp/yaml.h>

#include <fstream>
#include <opencv2/opencv.hpp>

#include "tools/img_tools.hpp"

const std::string keys =
  "{help h usage ? |                          | 输出命令行参数说明}"
  "{config-path c  | configs/calibration.yaml | yaml配置文件路径 }"
  "{@input-folder  | assets/img_with_q        | 输入文件夹路径   }";

// 生成标定板圆心的三维坐标（标定板平面 z=0，单位 mm）
// 行优先：i 是行（height），j 是列（width）
std::vector<cv::Point3f> centers_3d(const cv::Size & pattern_size, const float center_distance)
{
  std::vector<cv::Point3f> centers_3d;

  for (int i = 0; i < pattern_size.height; i++)
    for (int j = 0; j < pattern_size.width; j++)
      centers_3d.push_back({j * center_distance, i * center_distance, 0});

  return centers_3d;
}

// 遍历文件夹读图 + 找圆心。文件名必须是从 1 开始连号的 .jpg（读到第一张空的就停）
void load(
  const std::string & input_folder, const std::string & config_path, cv::Size & img_size,
  std::vector<std::vector<cv::Point3f>> & obj_points,
  std::vector<std::vector<cv::Point2f>> & img_points)
{
  // 读取yaml参数
  auto yaml = YAML::LoadFile(config_path);
  auto pattern_cols = yaml["pattern_cols"].as<int>();
  auto pattern_rows = yaml["pattern_rows"].as<int>();
  auto center_distance_mm = yaml["center_distance_mm"].as<double>();
  cv::Size pattern_size(pattern_cols, pattern_rows);

  for (int i = 1; true; i++) {
    // 读取图片
    auto img_path = fmt::format("{}/{}.jpg", input_folder, i);
    auto img = cv::imread(img_path);
    if (img.empty()) break;   // 空图 = 没有下一张，结束

    // 设置图片尺寸（所有图必须同一分辨率，否则 calibrateCamera 会报错）
    img_size = img.size();

    // 识别标定板（对称圆点网格）
    std::vector<cv::Point2f> centers_2d;
    auto success = cv::findCirclesGrid(img, pattern_size, centers_2d, cv::CALIB_CB_SYMMETRIC_GRID);

    // 显示识别结果
    // 这一步是人工守门：弹窗里能看出哪张图找错了（比如反光、模糊、只找到一半）
    auto drawing = img.clone();
    cv::drawChessboardCorners(drawing, pattern_size, centers_2d, success);
    cv::resize(drawing, drawing, {}, 0.5, 0.5);  // 缩小图片尺寸便于显示完全
    cv::imshow("Press any to continue", drawing);
    cv::waitKey(0);

    // 输出识别结果
    fmt::print("[{}] {}\n", success ? "success" : "failure", img_path);
    if (!success) continue;   // 失败的图跳过（但序号仍算一张，不会错位）

    // 记录所需的数据：2D 像素点 + 对应的 3D 世界点
    img_points.emplace_back(centers_2d);
    obj_points.emplace_back(centers_3d(pattern_size, center_distance_mm));
  }
}

// 打印可直接粘贴进 yaml 的结果，注释里带重投影误差
void print_yaml(const cv::Mat & camera_matrix, const cv::Mat & distort_coeffs, double error)
{
  YAML::Emitter result;
  std::vector<double> camera_matrix_data(
    camera_matrix.begin<double>(), camera_matrix.end<double>());
  std::vector<double> distort_coeffs_data(
    distort_coeffs.begin<double>(), distort_coeffs.end<double>());

  result << YAML::BeginMap;
  result << YAML::Comment(fmt::format("重投影误差: {:.4f}px", error));
  result << YAML::Key << "camera_matrix";
  result << YAML::Value << YAML::Flow << camera_matrix_data;
  result << YAML::Key << "distort_coeffs";
  result << YAML::Value << YAML::Flow << distort_coeffs_data;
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
  cv::Size img_size;
  std::vector<std::vector<cv::Point3f>> obj_points;
  std::vector<std::vector<cv::Point2f>> img_points;
  load(input_folder, config_path, img_size, obj_points, img_points);

  // 相机标定
  cv::Mat camera_matrix, distort_coeffs;
  std::vector<cv::Mat> rvecs, tvecs;
  auto criteria = cv::TermCriteria(
    cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 100,
    DBL_EPSILON);  // 默认迭代次数(30)有时会导致结果发散，故设为100
  cv::calibrateCamera(
    obj_points, img_points, img_size, camera_matrix, distort_coeffs, rvecs, tvecs, cv::CALIB_FIX_K3,
    criteria);  // 由于视场角较小，不需要考虑k3

  // 重投影误差（平均每点的像素误差）
  // 经验值：< 0.3px 优秀；0.3~0.5 可用；> 1.0 说明有坏图或标定板尺寸填错了
  double error_sum = 0;
  size_t total_points = 0;
  for (size_t i = 0; i < obj_points.size(); i++) {
    std::vector<cv::Point2f> reprojected_points;
    cv::projectPoints(
      obj_points[i], rvecs[i], tvecs[i], camera_matrix, distort_coeffs, reprojected_points);

    total_points += reprojected_points.size();
    for (size_t j = 0; j < reprojected_points.size(); j++)
      error_sum += cv::norm(img_points[i][j] - reprojected_points[j]);
  }
  auto error = error_sum / total_points;

  // 输出yaml
  print_yaml(camera_matrix, distort_coeffs, error);
}
