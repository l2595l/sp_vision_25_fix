// =============================================================================
// multi_usbcamera_test.cpp —— 同时打开多路 USB 相机（哨兵四路后视的接线检查）
//
// 【用途】确认 /dev/video0/2/4/6 都能开、都不串流、帧率正常。
//   哨兵四路相机最常见的故障是"USB 带宽不够"——四路 1080p MJPG 同时开，
//   集线器撑不住时表现为某一路直接打不开或频繁掉线。
//
// 【用法】./build/multi_usbcamera_test configs/sentry.yaml [-d]
// =============================================================================

#include <opencv2/opencv.hpp>
#include <thread>

#include "io/camera.hpp"
#include "io/usbcamera/usbcamera.hpp"
#include "tools/exiter.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

using namespace std::chrono_literals;

const std::string keys =
  "{help h usage ? |                        | 输出命令行参数说明}"
  "{@config-path   | configs/sentry.yaml    | 位置参数，yaml配置文件路径 }"
  "{d display      |                        | 显示视频流       }";

int main(int argc, char * argv[])
{
  cv::CommandLineParser cli(argc, argv, keys);
  if (cli.has("help")) {
    cli.printMessage();
    return 0;
  }
  tools::Exiter exiter;

  auto config_path = cli.get<std::string>(0);
  auto display = cli.has("display");

  io::USBCamera usbcam1("video0", config_path);
  io::USBCamera usbcam2("video2", config_path);
  io::Camera camera("configs/camera.yaml");

  cv::Mat img1, img2, img3;
  std::chrono::steady_clock::time_point timestamp;
  auto last_stamp = std::chrono::steady_clock::now();
  while (!exiter.exit()) {
    usbcam1.read(img1, timestamp);
    usbcam2.read(img2, timestamp);
    camera.read(img3, timestamp);

    auto dt = tools::delta_time(timestamp, last_stamp);
    last_stamp = timestamp;

    tools::logger()->info("{:.2f} fps", 1 / dt);

    if (!display) continue;
    cv::imshow("img1", img1);
    cv::imshow("img2", img2);
    cv::imshow("img3", img3);

    if (cv::waitKey(1) == 'q') break;
  }
}