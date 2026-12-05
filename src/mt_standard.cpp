// ============================================================================
// mt_standard.cpp —— 步兵/英雄的主程序（多线程版）
//
// ★ 这是**比赛实际运行的程序**。同目录下的 standard.cpp 是它的单线程前身，
//   两者长得几乎一样，但有两处关键差别（下面会标出来）。
//
// 三条流水线，跑在三个线程上：
//
//   线程 A（detect_thread）   camera.read → detector.push
//                             只做「取图 + 缩放 + 提交异步推理」，不做解析
//
//   线程 B（主线程）          detector.debug_pop → imu_at → solver → tracker
//                             → commandgener.push
//                             后处理 + 跟踪，是整条链路里最重的一段
//
//   线程 C（CommandGener 内部） aim → shoot → cboard.send，约 500Hz 轮询
//
// 拆成三段的理由：推理是最慢的一步（几毫秒），如果和跟踪串行，帧率就只有
// 推理速度那么多。拆开之后推理和跟踪可以重叠，实测能提升 30~50% 吞吐。
//
// 数据流（注意每一步的数据形态）：
//   cv::Mat ──push──> queue ──pop──> std::list<Armor> ──track──> std::list<Target>
//          ──aim──> io::Command ──send──> 8 字节 CAN 帧
// ============================================================================

#include <chrono>
#include <opencv2/opencv.hpp>
#include <thread>

#include "io/camera.hpp"
#include "io/dm_imu/dm_imu.hpp"
#include "tasks/auto_aim/aimer.hpp"
#include "tasks/auto_aim/multithread/commandgener.hpp"
#include "tasks/auto_aim/multithread/mt_detector.hpp"
#include "tasks/auto_aim/shooter.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/auto_buff/buff_aimer.hpp"
#include "tasks/auto_buff/buff_detector.hpp"
#include "tasks/auto_buff/buff_solver.hpp"
#include "tasks/auto_buff/buff_target.hpp"
#include "tasks/auto_buff/buff_type.hpp"
#include "tools/exiter.hpp"
#include "tools/img_tools.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"
#include "tools/recorder.hpp"

// 命令行参数：只有一个位置参数（配置路径）。
// 用法：./mt_standard configs/standard3.yaml
const std::string keys =
  "{help h usage ? | | 输出命令行参数说明}"
  "{@config-path   | | yaml配置文件路径 }";

using namespace std::chrono_literals;

int main(int argc, char * argv[])
{
  cv::CommandLineParser cli(argc, argv, keys);
  auto config_path = cli.get<std::string>("@config-path");
  // 没给配置路径就直接打印用法退出。
  // 为什么不给默认值（比如 configs/standard3.yaml）？因为不同兵种配置完全不同，
  // 用错配置（比如步兵程序读了哨兵配置）会安静地打不准，不如强制显式指定。
  if (cli.has("help") || !cli.has("@config-path")) {
    cli.printMessage();
    return 0;
  }

  // ---- 工具类 ----
  // Exiter：捕获 Ctrl+C，让循环优雅退出（而不是被信号直接杀掉，来不及释放相机）
  tools::Exiter exiter;
  // Plotter：往 127.0.0.1:9870 发 UDP，配合外部 Python 脚本画实时曲线
  tools::Plotter plotter;
  // Recorder：录制 img + q + t，用于离线回放调试。
  // ⚠️ 当前**没有被调用**（下面两处 record 都注释掉了），所以这个对象是空转的。
  tools::Recorder recorder;

  // ---- IO 层 ----
  // 顺序很重要：cboard 必须在 detector 之前——因为 CBoard 的构造函数会
  // 阻塞等待 IMU 数据（"Waiting for q..."），如果放在后面，会白白多等几秒。
  // 另外这两个都是「构造即开始工作」，没有显式 open()。
  io::Camera camera(config_path);
  io::CBoard cboard(config_path);

  // ---- 自瞄业务 ----
  // ⚠️ 这些构造全在 main 里，而且每个都会加载模型/读配置，启动耗时约 2~5 秒。
  //    其中 MultiThreadDetector 和（下面的）Buff_Detector 各编译一份 OpenVINO 模型。
  auto_aim::multithread::MultiThreadDetector detector(config_path);
  auto_aim::Solver solver(config_path);
  // Tracker 持有了 solver 的引用——因为 track 内部要对参与跟踪的装甲板调 solve()。
  // 注意 solve 不在检测阶段调（见代码导读里的说明）。
  auto_aim::Tracker tracker(config_path, solver);
  auto_aim::Aimer aimer(config_path);
  auto_aim::Shooter shooter(config_path);

  // ---- 打符业务（即使这一局不打符也会构造，无法按需加载）----
  // ★ 这四五个对象会额外加载打符用的 YOLO 模型（yolo11_buff_int8），
  //   在 Jetson 上是几百 MB 内存 + 1~2 秒启动时间。
  //   如果只打自瞄，这些纯粹是浪费。改成「切到 buff 模式才懒加载」能省下这部分。
  auto_buff::Buff_Detector buff_detector(config_path);
  auto_buff::Solver buff_solver(config_path);
  auto_buff::SmallTarget buff_small_target;
  auto_buff::BigTarget buff_big_target;
  auto_buff::Aimer buff_aimer(config_path);

  // ---- 指令生成线程 ----
  // 放在最后构造：它持有 shooter/aimer/cboard/plotter 的引用，
  // 而这些必须已经构造完成。析构时会自动 join，所以它也会最先析构。
  auto_aim::multithread::CommandGener commandgener(shooter, aimer, cboard, plotter);

  // mode 用 atomic：它被主线程写、被 detect_thread 读，必须原子。
  std::atomic<io::Mode> mode{io::Mode::idle};
  auto last_mode{io::Mode::idle};

  // ==========================================================================
  // 线程 A：采集 + 提交推理
  // ==========================================================================
  auto detect_thread = std::thread([&]() {
    cv::Mat img;
    std::chrono::steady_clock::time_point t;

    while (!exiter.exit()) {
      // 【已修复】原来只判断 auto_aim，outpost（前哨站）模式会落进 else 空转，
      // 表现为"切成前哨站模式后视觉完全不动"。
      // 现在把 outpost 一并纳入自瞄流水线（与 uav.cpp 的处理一致）。
      // 注意：detect_thread 里的判断必须同步改，否则主线程会在 pop() 上永久阻塞。
      if (mode.load() == io::Mode::auto_aim || mode.load() == io::Mode::outpost) {
        // camera.read 是阻塞的（队列深度 1，等到新帧才返回）。
        // 这里拿到的 img 是相机驱动 cvtColor 之后的新 Mat，可以安全地传下去。
        camera.read(img, t);
        // push 内部会：缩放 → 建 ov::Tensor → start_async → 入队。
        // 注意 img 会被 clone（因为主循环复用的是同一个 Mat）。
        detector.push(img, t);
      } else
        // 原来这里是 continue 死循环空转，非自瞄模式时白吃一个核（Jetson 上直接发热降频）
        // 【优化】改成睡 1ms。因为 mode 只在拨杆切换时变化，1ms 的响应延迟完全够。
        std::this_thread::sleep_for(1ms);
    }
  });

  // ==========================================================================
  // 线程 B：主线程（后处理 + 跟踪 + 推送）
  // ==========================================================================
  while (!exiter.exit()) {
    // 每轮都从下位机读一次模式。cboard.mode 是普通 double/enum 成员，
    // 被 CAN 回调线程写、这里读——严格说是数据竞争，但 enum 的读写不会撕裂，实践可行。
    mode = cboard.mode;

    if (last_mode != mode) {
      tools::logger()->info("Switch to {}", io::MODES[mode]);
      last_mode = mode.load();
    }

    /// 自瞄（含前哨站：outpost 与 auto_aim 共用同一条流水线）
    if (mode.load() == io::Mode::auto_aim || mode.load() == io::Mode::outpost) {
      // ★ debug_pop 而不是 pop：多返回一个 img。
      //   但下面只有被注释掉的 recorder.record 会用到 img——
      //   也就是说现在多拿了一个 cv::Mat（只是引用计数 +1，开销很小，但没意义）。
      //   改成 pop() 更干净。
      auto [img, armors, t] = detector.debug_pop();
      // ★★ 这里就是前面讨论过的「时间轴」问题：
      //   - t 是相机出队的时刻（不是曝光时刻）
      //   - 减 1ms 是为了避免 imu_at 里的阻塞等待（让插值窗口已经就绪）
      //   两个偏差叠加，导致「用 t 时刻的云台姿态解释 t' 时刻的画面」。
      Eigen::Quaterniond q = cboard.imu_at(t - 1ms);

      // recorder.record(img, q, t);
      // ↑ 录制的三个量正好是离线复现所需的全部输入。打开它就能攒回放数据。
      //   但要先确认 Recorder 的落盘速度能跟上 130fps × 2MB。

      // 把「云台 → 世界」的旋转矩阵喂给 solver。
      // 这一步之后，solve() 解出来的所有位置才是世界坐标，而不是相机坐标。
      solver.set_R_gimbal2world(q);

      // 从旋转矩阵反解欧拉角，得到「云台当前朝向」。
      // 注意 eulers 的参数 (2,1,0) = 先 z 后 y 再 x，即 yaw-pitch-roll 顺序，
      // 返回值是 [yaw, pitch, roll]。这个 ypr 会传给 Shooter 做开火判断。
      Eigen::Vector3d ypr = tools::eulers(solver.R_gimbal2world(), 2, 1, 0);

      // 跟踪：输入本帧装甲板 + 时间戳，输出整车目标列表（含 11 维 EKF 状态）。
      // 内部会做数据关联、状态机、以及「只对参与跟踪的板调 solve()」。
      auto targets = tracker.track(armors, t);

      // 推给指令线程。注意这里**不阻塞**（push 只加锁覆盖 latest_），
      // 所以主线程立刻回去取下一帧。真正的 aim/send 在线程 C 里做。
      commandgener.push(targets, t, cboard.bullet_speed, ypr);  // 发送给决策线程

    }

    /// 打符
    // ⚠️ 注意打符这条路径是**单线程**的：在这里直接读相机、直接解算、直接发送，
    //    完全不走上面那条流水线。
    //
    //    这带来一个真实的竞态：detect_thread 在 auto_aim 模式下阻塞在 camera.read，
    //    如果这时切到 buff 模式，主线程也会调 camera.read —— 两个线程同时从
    //    深度为 1 的相机队列取帧，帧会被随机分给两边，各拿一半。
    //    实际上因为 detect_thread 还卡在 read 里，切模式后它取走一帧就进入 else 睡了，
    //    所以只丢一帧；但如果 mode 在 auto_aim 和 buff 之间快速来回切，就会持续丢帧。
    else if (mode.load() == io::Mode::small_buff || mode.load() == io::Mode::big_buff) {
      cv::Mat img;
      Eigen::Quaterniond q;
      std::chrono::steady_clock::time_point t;

      camera.read(img, t);
      // 同样减 1ms，原因同上
      q = cboard.imu_at(t - 1ms);

      // recorder.record(img, q, t);

      buff_solver.set_R_gimbal2world(q);

      auto power_runes = buff_detector.detect(img);

      buff_solver.solve(power_runes);

      io::Command buff_command;
      // 注意 buff_command 在下面两个分支里可能**都没被赋值**（如果 mode 既不是
      // small_buff 也不是 big_buff）——但外层 else-if 已经保证了 mode 是两者之一，
      // 所以实际不会走到未初始化的情况。只是这个写法依赖了外层的判断，很脆弱。
      if (mode.load() == io::Mode::small_buff) {
        buff_small_target.get_target(power_runes, t);
        // ★ 为什么要拷贝一份？因为 Aimer::aim 会**修改**传入的 target
        //   （更新内部的时间/状态）。这里不想污染 buff_small_target（它要跨帧保持状态），
        //   所以复制一份给 aim。这是个防御性但代价明确的写法。
        auto target_copy = buff_small_target;
        buff_command = buff_aimer.aim(target_copy, t, cboard.bullet_speed, true);
      } else if (mode.load() == io::Mode::big_buff) {
        buff_big_target.get_target(power_runes, t);
        auto target_copy = buff_big_target;
        buff_command = buff_aimer.aim(target_copy, t, cboard.bullet_speed, true);
      }
      // 打符是主线程直接发，和自瞄走 CommandGener 不同。
      cboard.send(buff_command);

    } else {
      // 同上：空闲模式不要忙等，让出 CPU
      // 【优化】原来这里是 continue 空转。
      //
      // ⚠️ 注意这里漏了一个模式：枚举里有 outpost（打前哨站），
      //    但主循环没有对应分支，所以 outpost 模式会落到这个 else，
      //    表现为「待机」——视觉完全不动。如果比赛要用前哨站模式，
      //    这里必须补一个分支（或者把 auto_aim 的判断改成
      //    mode == auto_aim || mode == outpost）。
      std::this_thread::sleep_for(1ms);
      continue;
    }
  }

  // 主循环退出（Ctrl+C 触发 exiter）后，等采集线程也结束。
  // 注意 CommandGener 的线程由它自己的析构函数 join，不需要在这里管。
  detect_thread.join();

  return 0;
}
