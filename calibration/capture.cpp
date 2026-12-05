// =============================================================================
// capture.cpp —— 标定数据采集工具（相机取图 + 同步记 IMU 四元数）
//
// 【为什么标定必须用它，而不是用手机拍照】
//   手眼标定要求"图像"和"该时刻的云台姿态"严格配对。手动拍照再手工抄 IMU 数值
//   必然错位；这个工具在同一个循环里 camera.read + cboard.imu_at 取同一时刻，
//   按键保存时把 jpg 和 txt 成对写盘，文件名从 1 开始连号。
//
// 【输出的两个文件】
//   {n}.jpg : 原始图（不画任何标记，画了会影响 findCirclesGrid 的精确度）
//   {n}.txt : "w x y z"（注意顺序是 w 在前，与 Eigen::coeffs() 的 x y z w 相反）
//
// 【使用流程】
//   1. 标定板竖直固定在墙上（对应 calibrate_robotworld_handeye.cpp）
//      或平放在桌面（对应 calibrate_handeye.cpp）
//   2. 手持云台绕**至少两个轴**转动，每个姿态按一次 s（只转 yaw 会让手眼标定退化）
//   3. 至少 15~20 张，覆盖不同角度、不同位置（画面中心 + 四角）
//   4. 按 q 退出，然后跑 calibrate_robotworld_handeye
//
// ⚠️ 两个硬编码：
//   - 标定板尺寸写死 cv::Size(10, 7)（10 列 7 行圆心），与 verbal 日志一致，
//     但**没有读 calibration.yaml**——换板子必须改代码。
//   - CAN 接口写死 "can0"（capture_loop 的 can 参数传了但没用上）。
// =============================================================================

#include <fmt/core.h>

#include <filesystem>
#include <fstream>
#include <opencv2/opencv.hpp>

#include "io/camera.hpp"
#include "io/cboard.hpp"
#include "tools/img_tools.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

const std::string keys =
  "{help h usage ?  |                          | 输出命令行参数说明}"
  "{@config-path c  | configs/calibration.yaml | yaml配置文件路径 }"
  "{output-folder o |      assets/img_with_q   | 输出文件夹路径   }";

// 写四元数：Eigen 的 coeffs() 是 (x,y,z,w)，这里重排成 (w,x,y,z)
// 下游 read_q() 必须按同样顺序读，否则会解出一个完全错误的姿态（而且不会报错）
void write_q(const std::string q_path, const Eigen::Quaterniond & q)
{
  std::ofstream q_file(q_path);
  Eigen::Vector4d xyzw = q.coeffs();
  // 输出顺序为wxyz
  q_file << fmt::format("{} {} {} {}", xyzw[3], xyzw[0], xyzw[1], xyzw[2]);
  q_file.close();
}

void capture_loop(
  const std::string & config_path, const std::string & can, const std::string & output_folder)
{
  io::CBoard cboard(config_path);
  io::Camera camera(config_path);
  cv::Mat img;
  std::chrono::steady_clock::time_point timestamp;

  int count = 0;
  while (true) {
    camera.read(img, timestamp);
    // imu_at(timestamp)：插值到这一帧图像的时刻（不是"最新一帧 IMU"）
    Eigen::Quaterniond q = cboard.imu_at(timestamp);

    // 在图像上显示欧拉角，用来判断imuabs系的xyz正方向，同时判断imu是否存在零漂
    // 这一步很实用：静止放 30 秒，如果三个角一直在缓慢增长 → IMU 有零漂，标定白做
    auto img_with_ypr = img.clone();
    Eigen::Vector3d zyx = tools::eulers(q, 2, 1, 0) * 57.3;  // degree
    tools::draw_text(img_with_ypr, fmt::format("Z {:.2f}", zyx[0]), {40, 40}, {0, 0, 255});
    tools::draw_text(img_with_ypr, fmt::format("Y {:.2f}", zyx[1]), {40, 80}, {0, 0, 255});
    tools::draw_text(img_with_ypr, fmt::format("X {:.2f}", zyx[2]), {40, 120}, {0, 0, 255});

    // 识别结果只用于显示（帮助判断这一帧能不能用），不参与保存
    std::vector<cv::Point2f> centers_2d;
    auto success = cv::findCirclesGrid(img, cv::Size(10, 7), centers_2d);  // 默认是对称圆点图案
    cv::drawChessboardCorners(img_with_ypr, cv::Size(10, 7), centers_2d, success);  // 显示识别结果
    cv::resize(img_with_ypr, img_with_ypr, {}, 0.5, 0.5);  // 显示时缩小图片尺寸

    // 按“s”保存图片和对应四元数，按“q”退出程序
    cv::imshow("Press s to save, q to quit", img_with_ypr);
    auto key = cv::waitKey(1);
    if (key == 'q')
      break;
    else if (key != 's')
      continue;

    // 保存图片和四元数（存的是**原图** img，不是带标记的 img_with_ypr）
    count++;
    auto img_path = fmt::format("{}/{}.jpg", output_folder, count);
    auto q_path = fmt::format("{}/{}.txt", output_folder, count);
    cv::imwrite(img_path, img);
    write_q(q_path, q);
    tools::logger()->info("[{}] Saved in {}", count, output_folder);
  }

  // 离开该作用域时，camera和cboard会自动关闭
}

int main(int argc, char * argv[])
{
  // 读取命令行参数
  cv::CommandLineParser cli(argc, argv, keys);
  if (cli.has("help")) {
    cli.printMessage();
    return 0;
  }
  auto config_path = cli.get<std::string>(0);
  auto output_folder = cli.get<std::string>("output-folder");

  // 新建输出文件夹
  // ⚠️ 不检查是否已存在：如果 assets/img_with_q 里还有上次的图，
  //    新文件会从 1 开始覆盖，但多余的旧图（比如上次存了 20 张、这次只存 10 张）会残留，
  //    导致标定用上"这次的四元数 + 上次的图"的错配数据。采集前务必清空目录。
  std::filesystem::create_directory(output_folder);

  tools::logger()->info("默认标定板尺寸为10列7行");
  // 主循环，保存图片和对应四元数
  capture_loop(config_path, "can0", output_folder);

  tools::logger()->warn("注意四元数输出顺序为wxyz");

  return 0;
}
