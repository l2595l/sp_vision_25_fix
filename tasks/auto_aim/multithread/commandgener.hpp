// ============================================================================
// commandgener.hpp —— 指令生成线程
//
// 三条流水线里的最后一段：拿到最新的 Target 列表，反复以 ~500Hz 算瞄准点并下发。
//
// 设计要点：**用「最新覆盖」而不是队列**。过期的目标对当前的瞄准毫无价值，
// 所以 push() 直接覆盖 latest_，消费者永远拿最新的一份。
// ============================================================================

#ifndef AUTO_AIM_MULTITHREAD__HPP
#define AUTO_AIM_MULTITHREAD__HPP

#include <optional>

#include "io/cboard.hpp"
#include "tasks/auto_aim/shooter.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/omniperception/decider.hpp"
#include "tools/plotter.hpp"

namespace auto_aim
{
namespace multithread
{

class CommandGener
{
public:
  // 注意：四个成员全是**引用**，说明 CommandGener 不拥有它们，
  // 只是借用。所以这四个对象的生命周期必须比 CommandGener 长。
  // 在 mt_standard.cpp 里它们都是 main 的局部变量，CommandGener 也是，
  // 析构顺序是「后构造的先析构」，只要 CommandGener 声明在最后就安全。
  CommandGener(
    auto_aim::Shooter & shooter, auto_aim::Aimer & aimer, io::CBoard & cboard,
    tools::Plotter & plotter, bool debug = false);

  // 析构时会置 stop_ 并 join 线程。如果线程卡在 aim() 里，join 会阻塞——
  // 实际不会卡，因为 aim() 是纯计算。
  ~CommandGener();

  // 由「后处理+跟踪」线程调用，投递最新目标。整体覆盖，不排队。
  void push(
    const std::list<auto_aim::Target> & targets, const std::chrono::steady_clock::time_point & t,
    double bullet_speed, const Eigen::Vector3d & gimbal_pos);

private:
  struct Input
  {
    // 注意这是**值**不是引用：每次 push 都会深拷贝一份。
    // Target 内部有 Eigen 矩阵和 list<Armor>，所以拷贝不便宜。
    // 好处是消费者线程拿到的是一份独立快照，不会和生产者竞争。
    std::list<auto_aim::Target> targets_;
    // 时间戳：既是「数据产生时刻」，也被 aim() 用来做 EKF 外推的起点。
    // 所以它必须在 push 之前就确定好，不能在里面取 now()。
    std::chrono::steady_clock::time_point t;
    // std::function<void()> decide;
    //  ↑ 作者留的注释，说明原本设计里想让调用方传一个「决策回调」进来，
    //    后来改成了直接持有 Shooter 引用。这行是遗留。
    double bullet_speed;
    Eigen::Vector3d gimbal_pos;
  };

  io::CBoard & cboard_;
  auto_aim::Shooter & shooter_;
  auto_aim::Aimer & aimer_;
  tools::Plotter & plotter_;

  // latest_ 是「最新一份数据」，用 mutex 保护。
  // 用 optional 而不是裸 Input，是为了表达「还没有数据」这个状态——
  // 启动初期 push 还没被调用时，线程不能直接读未初始化的结构。
  std::optional<Input> latest_;
  std::mutex mtx_;
  // ★ 注意这个条件变量**声明了但从未被 wait**。
  // push() 里 notify_one() 了，但 generate_command() 里是 sleep_for 轮询，
  // 没有 cv_.wait()。所以它现在完全没起作用，是个冗余成员。
  // （推测：最初版本用 cv 唤醒，后来改成固定 2ms 轮询，这边忘了删）
  std::condition_variable cv_;
  std::thread thread_;
  // stop_ 用 bool 而不是 std::atomic<bool>，读写之间存在数据竞争。
  // 实践上 bool 的单字节读写不会撕裂，且只用于「退出」这种宽松场景，
  // 所以能正常工作。但严格说是 UB，改成 atomic 更规范。
  bool stop_, debug_;

  void generate_command();
};

}  // namespace multithread

}  // namespace auto_aim

#endif  // AUTO_AIM_MULTITHREAD__HPP
