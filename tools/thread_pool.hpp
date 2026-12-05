// ============================================================================
// thread_pool.hpp —— 线程池 + 帧序恢复队列（哨兵多相机并行推理的基础件）
//
// 这两个东西是为同一个目的服务的：
//   多路相机（哨兵最多 4 路）并行推理能提高吞吐，
//   但并行完成顺序是乱的，而下游 Tracker 必须按**采集顺序**喂帧。
//
//   ThreadPool    —— 通用任务池，把「每路相机一次推理」当成一个任务丢进去
//   OrderedQueue  —— 按 id 重排：推入 id=3 的帧时，如果 id=2 还没到，
//                    就把它暂存 buffer_，等 2 到了再一起放行
//
// 类似 TCP 的「按序号交付」。思路是对的，但实现里有一个会导致无限阻塞的缺陷，
// 见 OrderedQueue::enqueue 里的说明。
// ============================================================================

#ifndef TOOLS__THREAD_POOL_HPP
#define TOOLS__THREAD_POOL_HPP

#include <condition_variable>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

#include "tasks/auto_aim/yolo.hpp"
#include "tools/logger.hpp"

namespace tools
{
// 一帧的完整数据包：id（用于排序）+ 图像 + 时间戳 + 姿态 + 检测结果
struct Frame
{
  int id;
  cv::Mat img;
  std::chrono::steady_clock::time_point t;
  Eigen::Quaterniond q;
  std::list<auto_aim::Armor> armors;
};

// ---------------------------------------------------------------------------
// create_yolo11s / create_yolov8s：批量创建 N 个检测器
//
// 为什么需要 N 个实例：OpenVINO 的 CompiledModel 是**线程安全**的，
// 但 InferRequest 不是。多线程并行推理必须每线程一个 InferRequest。
// 而 YOLO 内部持有一个 infer_request_（见 yolo11.hpp 的优化），
// 所以 N 路并行就得 N 个 YOLO 对象。
//
// ⚠️ 两个函数**功能完全一样**（都只是 new 一个 YOLO、按配置里的 yolo_name 决定实现），
//    名字却分成 yolo11s / yolov8s。实际调用 create_yolov8s 时如果配置写的是
//    yolo_name: yolov5，你拿到的是 YOLOv5——名字有误导性。
//    还有个小笔误：参数名 numebr 应该是 number。
// ---------------------------------------------------------------------------
inline std::vector<auto_aim::YOLO> create_yolo11s(
  const std::string & config_path, int numebr, bool debug)
{
  std::vector<auto_aim::YOLO> yolo11s;
  for (int i = 0; i < numebr; i++) {
    // push_back 能work 是因为 YOLO 只有一个 unique_ptr 成员，
    // 编译器会生成移动构造（拷贝构造被隐式删除）。所以这里其实是移动。
    yolo11s.push_back(auto_aim::YOLO(config_path, debug));
  }
  return yolo11s;
}

inline std::vector<auto_aim::YOLO> create_yolov8s(
  const std::string & config_path, int numebr, bool debug)
{
  std::vector<auto_aim::YOLO> yolov8s;
  for (int i = 0; i < numebr; i++) {
    yolov8s.push_back(auto_aim::YOLO(config_path, debug));
  }
  return yolov8s;
}

// ---------------------------------------------------------------------------
// OrderedQueue：按 id 升序交付的队列
//
// 工作方式（current_id_ 是「下一个该交付的 id」，从 1 开始）：
//   收到 id == current_id_  → 直接进 main_queue_，然后 current_id_++，
//                             并把 buffer_ 里连续能接上的都倒出来
//   收到 id > current_id_   → 暂存到 buffer_，等前面的到齐
//   收到 id < current_id_   → 丢弃（已经交付过了，重复帧）
//
// ★ 缺陷：如果某一帧**永远不到**（那路相机掉线、某次推理抛异常），
//   current_id_ 就永远卡在那个值上，之后所有帧都堆在 buffer_ 里，
//   交付彻底停止，而且 buffer_ 无上限增长 → 内存耗尽。
//   没有任何超时/跳过机制。
//
//   修法：给 buffer_ 里最老的帧记一个时间，超过 N 毫秒就把 current_id_ 直接
//   跳到 buffer_ 里最小的 id（丢帧但保命）。实时系统必须有这个「兜底丢帧」。
// ---------------------------------------------------------------------------
class OrderedQueue
{
public:
  OrderedQueue() : current_id_(1) {}
  ~OrderedQueue()
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);

      // 用「赋一个空队列」来清空，而不是 while+pop。简单但会释放底层存储。
      main_queue_ = std::queue<tools::Frame>();
      buffer_.clear();
      current_id_ = 0;
    }
    // ⚠️ 注意这里**没有 notify_all**。如果此时有线程阻塞在 dequeue() 的 wait 上，
    //    它会永久睡下去（谓词永远为假）。析构时如果还有消费者，就是挂死。
    //    正确做法是加一个 closed_ 标志进谓词，然后 notify_all。
    tools::logger()->info("OrderedQueue destroyed, queue and buffer cleared.");
  }

  void enqueue(const tools::Frame & item)
  {
    std::lock_guard<std::mutex> lock(mutex_);

    // 重复/过期帧，直接丢
    if (item.id < current_id_) {
      tools::logger()->warn("small id");
      return;
    }

    if (item.id == current_id_) {
      main_queue_.push(item);
      current_id_++;

      // 把 buffer_ 里「接得上」的帧连续倒出来。
      // 这个循环是 O(k)（k = 连续命中的个数），摊还下来每帧 O(1)。
      auto it = buffer_.find(current_id_);
      while (it != buffer_.end()) {
        main_queue_.push(it->second);
        buffer_.erase(it);
        current_id_++;
        it = buffer_.find(current_id_);
      }

      // 只要队列非空就唤醒一个消费者。
      // 注意这个 if 是恒真的（刚 push 过至少一帧），属于冗余判断。
      if (main_queue_.size() >= 1) {
        cond_var_.notify_one();
      }
    } else {
      // item.id > current_id_：暂存，等前面的到齐
      buffer_[item.id] = item;
    }
  }

  tools::Frame dequeue()
  {
    std::unique_lock<std::mutex> lock(mutex_);

    // 带谓词的 wait，能正确处理虚假唤醒
    cond_var_.wait(lock, [this]() { return !main_queue_.empty(); });

    tools::Frame item = main_queue_.front();
    main_queue_.pop();
    return item;
  }

  // 不会阻塞队列
  bool try_dequeue(tools::Frame & item)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (main_queue_.empty()) {
      return false;
    }
    item = main_queue_.front();
    main_queue_.pop();
    return true;
  }

  // ⚠️ 这个函数**没有加锁**。main_queue_ 和 buffer_ 都是普通容器，
  //    在另一个线程 push 的同时调用 size() 是数据竞争（可能读到撕裂的计数，
  //    极端情况下崩溃）。只用于调试打印，所以还没暴雷。
  size_t get_size() { return main_queue_.size() + buffer_.size(); }

private:
  std::queue<tools::Frame> main_queue_;
  // 用 unordered_map 而不是 map：只需要按 id 精确查找，不需要有序遍历。
  std::unordered_map<int, tools::Frame> buffer_;
  int current_id_;
  std::mutex mutex_;
  std::condition_variable cond_var_;
};

// ---------------------------------------------------------------------------
// ThreadPool：标准「固定线程数 + 任务队列」实现
//
// 这是教科书级写法，几个要点：
//   - worker 线程在 wait 上等任务，谓词是 (stop || !tasks.empty())
//   - 析构时置 stop，然后 notify_all，worker 会在「stop 且队列空」时返回
//   - enqueue 是模板，能接受任意可调用对象（lambda、函数对象、bind 结果）
//   - 注意 tasks 被清空（`tasks = std::queue<...>()`）在析构里，
//     这意味着**未执行的任务会被丢弃**，而不是「执行完再退」。
//     对实时视觉是合理选择（过期的推理任务没有价值）。
// ---------------------------------------------------------------------------
class ThreadPool
{
public:
  ThreadPool(size_t num_threads) : stop(false)
  {
    for (size_t i = 0; i < num_threads; ++i) {
      workers.emplace_back([this] {
        while (true) {
          std::function<void()> task;
          {
            // 注意这把锁的作用域只覆盖「取任务」，task() 在锁外执行。
            // 这是对的：否则任务会串行化，线程池就白搭了。
            std::unique_lock<std::mutex> lock(queue_mutex);
            condition.wait(lock, [this] { return stop || !tasks.empty(); });
            if (stop && tasks.empty()) {
              return;
            }
            task = std::move(tasks.front());
            tasks.pop();
          }
          task();
        }
      });
    }
  }

  ~ThreadPool()
  {
    {
      std::unique_lock<std::mutex> lock(queue_mutex);
      stop = true;
      // 直接丢弃剩余任务
      tasks = std::queue<std::function<void()>>();
    }
    condition.notify_all();
    for (std::thread & worker : workers) {
      if (worker.joinable()) {
        worker.join();
      }
    }
  }

  // 添加任务到任务队列
  // 用完美转发 std::forward<F>(f)，避免 lambda 被多拷贝一次。
  template <class F>
  void enqueue(F && f)
  {
    {
      std::unique_lock<std::mutex> lock(queue_mutex);
      if (stop) {
        throw std::runtime_error("enqueue on stopped ThreadPool");
      }
      tasks.emplace(std::forward<F>(f));
    }
    // notify 放在锁外（避免「唤醒后立刻又阻塞在锁上」的惊群）。
    // 只唤醒一个：一个任务只需要一个 worker。
    condition.notify_one();
  }

private:
  std::vector<std::thread> workers;         // 工作线程
  std::queue<std::function<void()>> tasks;  // 任务队列
  std::mutex queue_mutex;                   // 任务队列互斥锁
  std::condition_variable condition;        // 条件变量，用于等待任务
  bool stop;                                // 是否停止线程池
};
}  // namespace tools

#endif  // TOOLS__THREAD_POOL_HPP
