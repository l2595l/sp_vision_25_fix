// ============================================================================
// perceptron.cpp —— 四路并行感知的实现
//
// ★★★ 这个文件有一个**必须修的内存错误**，在构造函数里 ★★★
//
//   threads_.emplace_back([&] { parallel_infer(usbcam1, yolo_parallel1_); });
//
//   `[&]` 按**引用**捕获。而 usbcam1 是构造函数的**参数**（自动变量），
//   它的生命周期到构造函数返回就结束了。
//   lambda 在构造返回之后才真正开始执行（线程调度），此时它引用的是一个
//   已经销毁的栈变量 → **悬垂引用（use-after-free）**。
//
//   症状：线程里读到的相机指针可能是废旧值或别的数据，
//   `parallel_infer` 一开始的 `if (!cam)` 检查也可能通过（读到非 null 的垃圾），
//   然后在 `cam->read()` 里崩溃，或者更糟——**偶尔不崩但读错相机**。
//
//   这种 bug 很难复现：构造函数返回后的栈内容取决于后续调用，有时那个地址
//   恰好还没被覆盖，程序「看起来正常」。
//
//   修法：按值捕获 —— `[=]`、或者显式 `[usbcam1, this]`。
//   其中一个是指针、另一个是 this，值捕获两个都安全。
//
//   补充：yolo_parallel1_ 是成员，[&] 对它其实是隐式 this，所以那个参数没问题；
//   真正悬垂的只有四个 usbcam 指针。
// ============================================================================

#include "perceptron.hpp"

#include <chrono>
#include <memory>
#include <thread>

#include "tasks/auto_aim/yolo.hpp"
#include "tools/exiter.hpp"
#include "tools/logger.hpp"

namespace omniperception
{
Perceptron::Perceptron(
  io::USBCamera * usbcam1, io::USBCamera * usbcam2, io::USBCamera * usbcam3,
  io::USBCamera * usbcam4, const std::string & config_path)
: detection_queue_(10), decider_(config_path), stop_flag_(false)
{
  // 初始化 YOLO 模型
  // 四份独立的模型，每份都完整编译一遍。构造这四行的耗时可能是 2~4 秒，
  // 后面那个 sleep(2s) 大概就是想等它们「稳定下来」（其实构造返回就已编译完，
  // 这个 sleep 是多余的，或者说是在等相机出图）。
  yolo_parallel1_ = std::make_shared<auto_aim::YOLO>(config_path, false);
  yolo_parallel2_ = std::make_shared<auto_aim::YOLO>(config_path, false);
  yolo_parallel3_ = std::make_shared<auto_aim::YOLO>(config_path, false);
  yolo_parallel4_ = std::make_shared<auto_aim::YOLO>(config_path, false);

  // 硬编码等 2 秒。没有注释说明为什么。
  // 推测是为了等 USB 相机枚举完成 / 相机队列里有第一帧。
  // 代价是启动固定多 2 秒——对比赛来说「上场前 2 秒不能动」是可以接受的，
  // 但这是个应该改成「等待相机就绪」的忙等。
  std::this_thread::sleep_for(std::chrono::seconds(2));
  // 创建四个线程进行并行推理
  // 【已修复】原来这里是 `[&]`，按引用捕获**构造函数的形参**（usbcam1..4 是自动变量）。
  // 构造返回后栈帧销毁，线程真正开始执行时读到的是悬垂引用——
  // 表现是偶发崩溃、或安静地读错相机，极难复现。
  // 改成 `[=]`：四个裸指针按值拷贝，安全；yolo_parallelN_ 是成员，
  // 隐式捕获的是 this 指针（与原来语义一致）。
  threads_.emplace_back([=] { parallel_infer(usbcam1, yolo_parallel1_); });
  threads_.emplace_back([=] { parallel_infer(usbcam2, yolo_parallel2_); });
  threads_.emplace_back([=] { parallel_infer(usbcam3, yolo_parallel3_); });
  threads_.emplace_back([=] { parallel_infer(usbcam4, yolo_parallel4_); });

  tools::logger()->info("Perceptron initialized.");
}

Perceptron::~Perceptron()
{
  {
    std::unique_lock<std::mutex> lock(mutex_);
    stop_flag_ = true;  // 设置退出标志
  }
  // 唤醒所有等待的线程。
  // ⚠️ 但没有线程在等这个条件变量（parallel_infer 里没有 wait），
  //    所以这个 notify_all 是无效的。线程只会在下一轮循环开头
  //    检查 stop_flag_ 时退出——而它们此刻多半阻塞在 cam->read() 里。
  //    结论：析构可能卡到下一帧到来才返回。
  condition_.notify_all();  // 唤醒所有等待的线程

  // 等待线程结束
  for (auto & t : threads_) {
    if (t.joinable()) {
      t.join();
    }
  }
  tools::logger()->info("Perceptron destructed.");
}

// ---------------------------------------------------------------------------
// get_detection_queue：把队列清空成一个 vector
//
// ⚠️⚠️ 注释是错的，而且写法有竞态：
//
//   // 注意：这里的 pop 不阻塞（假设队列为空时会报错或忽略）
//   while (!detection_queue_.empty()) { detection_queue_.pop(temp); ... }
//
//   tools::ThreadSafeQueue::pop() 的实现是
//     `condition.wait(lock, [] { return !queue_.empty(); })`
//   ——队列空时它会**一直阻塞**，不会「报错或忽略」。注释与实现不符。
//
//   现在的写法能工作，是因为「empty() 检查和 pop()」之间的空窗里
//   不会有别人取数据（只有一个消费者）。但这是典型的 TOCTOU：
//   如果将来加了第二个消费者，就会在 pop 里永久阻塞。
//
//   正确写法：提供一个 try_pop()（队列里已有这个接口，见 thread_safe_queue.hpp
//   的 try_dequeue / 或者 ThreadSafeQueue 应该加一个 try_pop），
//   或者用 while (queue_.try_pop(temp)) 的循环。
//
// 另外注意队列深度 10 + PopWhenFull=false：主线程取走得慢时，
// 新的检测结果会被丢弃。所以这里是「尽量看最新几帧」，而不是「不漏一帧」。
// ---------------------------------------------------------------------------
std::vector<DetectionResult> Perceptron::get_detection_queue()
{
  std::vector<DetectionResult> result;
  DetectionResult temp;

  // 注意：这里的 pop 不阻塞（假设队列为空时会报错或忽略）
  while (!detection_queue_.empty()) {
    detection_queue_.pop(temp);
    result.push_back(std::move(temp));
  }

  return result;
}

// 将并行推理逻辑移动到类成员函数
// ---------------------------------------------------------------------------
// parallel_infer：单路相机的无限循环
//
// 每个相机线程做的事：
//   1) 检查退出标志
//   2) 阻塞读一帧
//   3) 推理
//   4) 有目标 → 算 delta 角 → 塞队列
//
// 注意三个细节：
//   - 检测为空时**不入队**（所以队列里只有「看到目标」的结论，
//     主线程拿到空 vector 就代表「这一轮四路都没看到东西」）
//   - 入队是**非阻塞**的（满了丢新帧），所以不会因为这个线程慢而拖整体
//   - 异常被 catch 后线程就退出了（不重启）。四个线程少一个，
//     哨兵就少一路视野，但主循环不会知道——没有任何「某路线程已死」的状态上报。
//
// 参数名 yolov8_parallel 有误导性：它可能是 YOLOv5/YOLOv8/YOLO11 中的任何一个，
// 由配置里的 yolo_name 决定。叫 yolo_parallel 更准确。
// ---------------------------------------------------------------------------
void Perceptron::parallel_infer(
  io::USBCamera * cam, std::shared_ptr<auto_aim::YOLO> & yolov8_parallel)
{
  if (!cam) {
    tools::logger()->error("Camera pointer is null!");
    return;
  }
  try {
    while (true) {
      cv::Mat usb_img;
      std::chrono::steady_clock::time_point ts;

      {
        // 锁只包住「读标志」，不包住后续的读图和推理。
        // 这是对的——否则四路线程会串行化，并行就没意义了。
        std::unique_lock<std::mutex> lock(mutex_);
        if (stop_flag_) break;  // 检查是否需要退出
      }

      // 阻塞调用：相机队列深度 1，所以这里拿到的是最新帧
      cam->read(usb_img, ts);
      if (usb_img.empty()) {
        // 空图（相机掉线/断流）时睡 30ms 再试，避免空转烧 CPU
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        continue;
      }

      auto armors = yolov8_parallel->detect(usb_img);
      if (!armors.empty()) {
        // 把「像素偏移」换成「云台还需转多少度」。
        // 注意 decider_.delta_angle 返回的是**角度制**，所以下面除以 57.3 转弧度。
        // 这个函数内部按 device_name 字符串选公式（"left"/"right"/其他=后相机），
        // 所以相机设备名必须包含这两个词，否则会按后相机的公式算——结果会是错的。
        auto delta_angle = decider_.delta_angle(armors, cam->device_name);

        DetectionResult dr;
        dr.armors = std::move(armors);
        // 时间戳用相机给的那个（不是 now()），保持和其他链路一致
        dr.timestamp = ts;
        dr.delta_yaw = delta_angle[0] / 57.3;
        dr.delta_pitch = delta_angle[1] / 57.3;
        detection_queue_.push(dr);  // 推入线程安全队列
        // 注意这里 push 的是 dr（拷贝），不是 std::move(dr)。
        // detection_queue_.push 的参数是 const T&，所以无论如何都会拷贝一次。
        // 对 list<Armor> 来说这是一次深拷贝（每个 Armor 有 vector<Point2f>）。
        // 量不大（通常 1~3 个 Armor），可以接受。
      }
    }
  } catch (const std::exception & e) {
    // 线程退出，且**不会自动重启**。四个线程之一挂了，这一路就永久失去视野。
    tools::logger()->error("Exception in parallel_infer: {}", e.what());
  }
}

}  // namespace omniperception
