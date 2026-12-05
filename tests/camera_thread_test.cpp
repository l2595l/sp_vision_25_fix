// =============================================================================
// camera_thread_test.cpp —— 双线程流水线的最小验证（采图与推理/后处理分离）
//
// 【它做什么】
//   两个线程：
//     采集线程   : camera.read → 交给线程池跑 YOLO → 结果按**帧号顺序**入 OrderedQueue
//     处理线程   : 从 OrderedQueue 取出（保证顺序）→ 做目标选择 → Plotter 出曲线
//   这就是 mt_standard 的骨架，只是把"Aimer/Tracker"换成了简化版。
//
// 【为什么要 OrderedQueue 而不是普通队列】
//   多个推理线程并行时，后提交的帧可能先算完。如果直接按完成顺序消费，
//   时间轴就乱了（Tracker 会看到时间倒流的观测）。OrderedQueue 用帧号做排序，
//   保证"按拍摄顺序交付"。
//   ⚠️ 代价：只要有一帧永远算不完（异常/丢帧），后续所有帧都会卡在 buffer_ 里，
//      而且没有超时跳过机制——这是 thread_pool.hpp 里标注过的隐患。
//
// 【用法】./build/camera_thread_test configs/ascento.yaml
// =============================================================================

#include <fmt/core.h>
#include <unistd.h>

#include <chrono>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>
#include <thread>

#include "io/camera.hpp"
#include "io/cboard.hpp"
#include "tasks/auto_aim/aimer.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tools/exiter.hpp"
#include "tools/img_tools.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"
#include "tools/recorder.hpp"
#include "tools/thread_pool.hpp"

const std::string keys =
  "{help h usage ? |                        | 输出命令行参数说明}"
  "{@config-path   | configs/ascento.yaml | 位置参数，yaml配置文件路径 }";

tools::OrderedQueue frame_queue;

// 处理detect任务的线程函数
void detect_frame(tools::Frame && frame, auto_aim::YOLO & yolo)
{
  frame.armors = yolo.detect(frame.img);
  frame_queue.enqueue(frame);
}

int main(int argc, char * argv[])
{
  tools::Exiter exiter;
  tools::Plotter plotter;
  // tools::Recorder recorder(100);

  cv::CommandLineParser cli(argc, argv, keys);
  auto config_path = cli.get<std::string>(0);
  if (cli.has("help") || config_path.empty()) {
    cli.printMessage();
    return 0;
  }

  // 处理线程函数
  auto process_thread = std::thread([&]() {
    tools::Frame process_frame;
    while (!exiter.exit()) {
      process_frame = frame_queue.dequeue();
      auto img = process_frame.img;
      auto armors = process_frame.armors;
      auto t = process_frame.t;

      nlohmann::json data;
      data["armor_num"] = armors.size();

      plotter.plot(data);
      // cv::resize(img, img, {}, 0.5, 0.5);
      // cv::imshow("reprojection", img);
    }
  });

  io::Camera camera(config_path);
  int num_yolo_thread = 8;
  auto yolos = tools::create_yolov8s(config_path, num_yolo_thread, true);
  // auto yolos = tools::create_yolo11s(config_path, num_yolo_thread, true);
  std::vector<bool> yolo_used(num_yolo_thread, false);
  tools::ThreadPool thread_pool(num_yolo_thread);

  cv::Mat img;
  Eigen::Quaterniond q;
  std::chrono::steady_clock::time_point t;
  std::chrono::steady_clock::time_point last_t = std::chrono::steady_clock::now();

  int frame_id = 0;

  while (!exiter.exit()) {
    camera.read(img, t);
    auto dt = tools::delta_time(t, last_t);
    last_t = t;

    // tools::logger()->info("{:.2f} fps", 1 / dt);
    // tools::draw_text(img, fmt::format("{:.2f} fps", 1/dt), {10, 60}, {255, 255, 255});
    nlohmann::json data;
    data["fps"] = 1 / dt;

    frame_id++;

    // 将处理任务提交到线程池
    std::mutex yolo_mutex;
    thread_pool.enqueue([&, frame_id, t] {
      auto_aim::YOLO * yolo = nullptr;
      int yolo_id = -1;
      for (int i = 0; i < num_yolo_thread; i++) {
        if (!yolo_used[i]) {
          yolo_used[i] = true;
          yolo = &yolos[i];
          yolo_id = i;
          break;
        }
      }
      if (yolo) {
        tools::Frame frame{frame_id, img.clone(), t};
        detect_frame(std::move(frame), *yolo);

        yolo_used[yolo_id] = false;
      }
    });
    plotter.plot(data);

    auto key = cv::waitKey(1);
    if (key == 'q') break;
  }

  return 0;
}
