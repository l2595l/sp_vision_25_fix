// ============================================================================
// thread_safe_queue.hpp —— 有界线程安全队列
//
// 全项目所有跨线程传数据的地方都用它：相机→主循环、采集线程→推理线程、
// 推理线程→跟踪线程、CAN 回调→imu_at。
//
// 关键设计：**push 永不阻塞**。队列满了就按策略处理，而不是让生产者等着。
// 这对实时系统是对的——生产者通常是相机或 CAN，让它们阻塞会直接丢硬件数据。
//
// 模板参数 PopWhenFull 决定了「满了怎么办」，这个开关非常重要：
//   false（默认）：丢掉**新来的**，保留队列里的旧帧
//   true         ：丢掉**最旧的**，腾位置给新帧
//
// 两者语义完全相反，选错会直接导致延迟堆积。详见 push() 里的说明。
// ============================================================================

#ifndef TOOLS__THREAD_SAFE_QUEUE_HPP
#define TOOLS__THREAD_SAFE_QUEUE_HPP

#include <condition_variable>
#include <functional>
#include <iostream>
#include <mutex>
#include <queue>

namespace tools
{
template <typename T, bool PopWhenFull = false>
class ThreadSafeQueue
{
public:
  // full_handler 只在「满且 PopWhenFull=false」时被调用，用于打日志。
  // 默认是空 lambda，所以不传就完全不产生开销。
  ThreadSafeQueue(
    size_t max_size, std::function<void(void)> full_handler = [] {})
  : max_size_(max_size), full_handler_(full_handler)
  {
  }

  // -------------------------------------------------------------------------
  // push：入队，永不阻塞
  //
  // ★ 队列满时的两种策略，含义完全相反：
  //
  //   PopWhenFull = false（默认）→ 丢弃**新帧**
  //     队列里保留的是「最早的 16 帧」。一旦消费者卡住，这 16 帧会一直躺着，
  //     消费者恢复后先吐出十几帧过期数据，延迟峰值 = 16 × 单帧时间。
  //     适合场景：**数据不能丢**的场合，比如 IMU（丢了就补不回来）。
  //
  //   PopWhenFull = true → 丢弃**最旧帧**
  //     队列永远是「最新的 N 帧」。延迟有上界，但会丢数据。
  //     适合场景：**实时性优先**的场合，比如视频帧（旧帧对新帧毫无价值）。
  //
  // 这份代码里两个用法都有：
  //   CBoard 的 IMU 队列    深度 5000，PopWhenFull=false  ← 正确，IMU 不能丢
  //   HikRobot 的图像队列   深度 1，   PopWhenFull=false  ← 也正确，深度 1 时两种策略等价
  //   MultiThreadDetector   深度 3，   PopWhenFull=true   ← 优化后改的，原来深度 16 + false
  //     原来的组合（16 + false）是最糟的：会堆 120ms 的延迟。这是之前发现的隐患之一。
  // -------------------------------------------------------------------------
  void push(const T & value)
  {
    std::unique_lock<std::mutex> lock(mutex_);

    if (queue_.size() >= max_size_) {
      if (PopWhenFull) {
        // 丢最旧，然后在下面 push 新的
        queue_.pop();
      } else {
        // 丢最新：什么都不做，直接返回
        full_handler_();
        return;
      }
    }

    queue_.push(value);
    // 注意这里用 notify_all 而不是 notify_one。
    // 通常只有一个消费者，notify_one 就够；notify_all 是保守写法（多消费者时安全）。
    // 代价是唤醒所有等待者的系统调用开销，在 130fps 下可以忽略。
    not_empty_condition_.notify_all();
  }

  // -------------------------------------------------------------------------
  // pop(T&)：阻塞等待，把结果写到 value 里
  //
  // 这个重载的价值是「复用调用方的对象」——比如 imu_at 里反复 pop 到
  // data_behind_，避免每次构造一个新的 IMUData（含 Eigen 四元数）。
  // -------------------------------------------------------------------------
  void pop(T & value)
  {
    std::unique_lock<std::mutex> lock(mutex_);

    // 带谓词的 wait：被唤醒后会重新检查条件，所以能正确处理虚假唤醒。
    // 这一行之后，队列**一定非空**。
    not_empty_condition_.wait(lock, [this] { return !queue_.empty(); });

    // ⚠️ 下面这个检查是**死代码**：上面的 wait 已经保证队列非空，
    // 而且持有锁期间没有别人能改它。永远不会执行。
    // （推测是从「不带谓词的 wait」版本遗留下来的防御性检查）
    if (queue_.empty()) {
      std::cerr << "Error: Attempt to pop from an empty queue." << std::endl;
      return;
    }

    value = queue_.front();
    queue_.pop();
  }

  // -------------------------------------------------------------------------
  // pop()：返回值版本，通过移动构造避免拷贝
  // -------------------------------------------------------------------------
  T pop()
  {
    std::unique_lock<std::mutex> lock(mutex_);

    not_empty_condition_.wait(lock, [this] { return !queue_.empty(); });

    T value = std::move(queue_.front());
    queue_.pop();
    // 【已修复】原来是 `return std::move(value);` —— 这是反模式：
    // 局部变量的 return 本来就会自动走移动（甚至 NRVO 直接构造在返回值位置），
    // 显式 std::move 反而**阻止 NRVO**，可能多一次移动。
    // C++20 起 [stmt.return]/[class.copy.elision] 明确规定这里是隐式移动，
    // 所以直接 return value; 既正确又可能被优化掉。
    return value;
  }

  // -------------------------------------------------------------------------
  // front / back：看一眼但不弹出
  //
  // 注意 front() 返回的是 **T 的拷贝**（不是引用），因为锁在函数返回时就释放了，
  // 返回引用会悬垂。对 cv::Mat 这类「拷贝=引用计数+1」的类型开销很小，
  // 但对大结构体就是一次完整拷贝。
  // -------------------------------------------------------------------------
  T front()
  {
    std::unique_lock<std::mutex> lock(mutex_);

    not_empty_condition_.wait(lock, [this] { return !queue_.empty(); });

    return queue_.front();
  }

  void back(T & value)
  {
    std::unique_lock<std::mutex> lock(mutex_);

    if (queue_.empty()) {
      std::cerr << "Error: Attempt to access the back of an empty queue." << std::endl;
      return;
    }

    value = queue_.back();
  }

  bool empty()
  {
    std::unique_lock<std::mutex> lock(mutex_);
    return queue_.empty();
  }

  // -------------------------------------------------------------------------
  // clear：清空队列
  //
  // 末尾的 notify_all 是**无意义**的：队列被清空后谓词 `!empty()` 更不成立，
  // 被唤醒的线程检查谓词失败后会继续睡。要唤醒消费者得改成「关闭队列」的语义
  // （加一个 closed_ 标志，谓词改成 `!queue_.empty() || closed_`）。
  // 这也解释了为什么这个类在析构时**无法唤醒阻塞的消费者**——
  // 比如 CBoard 构造时如果 IMU 一直不来，程序就永久卡在 pop 上，Ctrl+C 都退不出。
  // -------------------------------------------------------------------------
  void clear()
  {
    std::unique_lock<std::mutex> lock(mutex_);
    while (!queue_.empty()) {
      queue_.pop();
    }
    not_empty_condition_.notify_all();  // 如果其他线程正在等待队列不为空，这样可以唤醒它们
  }

private:
  std::queue<T> queue_;
  size_t max_size_;
  // mutable：让 const 成员函数（比如没有的，但 empty() 逻辑上该是 const）也能加锁
  mutable std::mutex mutex_;
  std::condition_variable not_empty_condition_;
  std::function<void(void)> full_handler_;
};

}  // namespace tools

#endif  // TOOLS__THREAD_SAFE_QUEUE_HPP
