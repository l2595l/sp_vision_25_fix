// ============================================================================
// perceptron.hpp —— 哨兵的四路并行感知
//
// 和 Decider 的关系：Decider 是「决策」，Perceptron 是「给决策喂数据」。
// 三路轮询版（sentry.cpp）是「一帧看一路」，这里是「四路同时看」，
// 后者只出现在 sentry_multithread.cpp。
//
// 结构：
//   四个相机线程，各自「读图 → 推理 → 算 delta 角 → 塞队列」
//   主线程调 get_detection_queue() 一次性取走所有结果
//   然后交给 Decider::sort() 排序、Decider::decide(queue) 出指令
//
// ★ 一个必须知道的代价：**四个 YOLO 实例 = 四份编译好的模型**。
//   OpenVINO 的 CompiledModel 不能跨线程共享 InferRequest，
//   所以每线程必须有自己的 YOLO（内含自己的 InferRequest）。
//   但 CompiledModel 本身其实是可以共享的——现在的写法是整份复制，
//   内存占用是单路的 4 倍（YOLOv5 一份约几十 MB）。
//   优化方向：让 4 个 YOLO 共享同一个 CompiledModel，只各自持有 InferRequest。
// ============================================================================

#ifndef OMNIPERCEPTION__PERCEPTRON_HPP
#define OMNIPERCEPTION__PERCEPTRON_HPP

#include <chrono>
#include <list>
#include <memory>

#include "decider.hpp"
#include "detection.hpp"
#include "io/usbcamera/usbcamera.hpp"
#include "tasks/auto_aim/armor.hpp"
#include "tools/thread_pool.hpp"
#include "tools/thread_safe_queue.hpp"

namespace omniperception
{

class Perceptron
{
public:
  // ⚠️ 注意四个参数都是**裸指针**，说明 Perceptron 不拥有相机——
  //    相机是 main 里的局部对象，只要 Perceptron 的生命周期在它们之内就安全。
  //    但这里没有 const 修饰，也没有 nullptr 检查（除了 .cpp 里运行时才查）。
  Perceptron(
    io::USBCamera * usbcma1, io::USBCamera * usbcam2, io::USBCamera * usbcam3,
    io::USBCamera * usbcam4, const std::string & config_path);

  ~Perceptron();

  // 一次性取走队列里**所有**结果（非阻塞式清空）。
  // 注意这是「拉」模型：主线程主动来取，取的时候可能一个都没有。
  std::vector<DetectionResult> get_detection_queue();

  // 单路相机的完整循环：读图 → 推理 → 算角 → 入队。
  // 它被设计成 public，但实际只由构造函数起的线程调用。
  void parallel_infer(io::USBCamera * cam, std::shared_ptr<auto_aim::YOLO> & yolo_parallel);

private:
  // 四个工作线程。注意**没有 ThreadPool**——这里是手动管理四个长期线程，
  // 而 tools/thread_pool.hpp 里的 ThreadPool 是给「短任务」用的。
  // 两者都存在但用途不同（ThreadPool 在这个文件里其实没被用到）。
  std::vector<std::thread> threads_;
  // 队列深度 10。注意是**默认的 PopWhenFull=false**，也就是满了丢新帧。
  // 对感知结果来说这是对的（旧结果没价值），但深度 10 意味着最多堆 10 个旧结论，
  // 主线程如果卡一下，会先吐出 10 个过期结果。更合适的是深度 2~3。
  tools::ThreadSafeQueue<DetectionResult> detection_queue_;

  // 四份独立的 YOLO（四份模型），用 shared_ptr 是为了能安全传给线程。
  // 注意构造时传的 debug = false，所以不会弹窗。
  std::shared_ptr<auto_aim::YOLO> yolo_parallel1_;
  std::shared_ptr<auto_aim::YOLO> yolo_parallel2_;
  std::shared_ptr<auto_aim::YOLO> yolo_parallel3_;
  std::shared_ptr<auto_aim::YOLO> yolo_parallel4_;

  // Perceptron 内部持有一个 Decider，只用来调 delta_angle（把像素偏移换成角度）。
  // 注意 Decider 的构造函数里还会加载一份 YOLO（它的 detector_ 成员），
  // 而那个成员**从未被使用**——所以这里又多了一份模型。
  // 也就是说整条哨兵多线程链路实际加载了 5 份模型。
  Decider decider_;

  // 退出标志。用 mutex 保护着读写，这比 CBoard 里那个裸 bool 规范。
  bool stop_flag_;
  mutable std::mutex mutex_;
  // ⚠️ 这个条件变量**从未被 wait**（只有析构里的 notify_all）。
  //    所以析构时的唤醒是无效的：线程可能正阻塞在 cam->read() 上，
  //    join 要等到相机出新帧（或相机队列被 push）才返回。
  //    相机正常工作时最多等一帧（~7ms），可以接受；
  //    但如果相机掉线、read 永久阻塞，析构就会卡死。
  std::condition_variable condition_;
};

}  // namespace omniperception
#endif
