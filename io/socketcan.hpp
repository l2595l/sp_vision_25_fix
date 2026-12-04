// ============================================================================
// socketcan.hpp —— SocketCAN 封装（纯头文件实现，没有 .cpp）
//
// 直接操作 Linux 的 CAN 原始套接字，配合 epoll 监听可读事件。
// 整个类只有 150 行，但里面有三层机制叠在一起，读的时候容易看晕：
//
//   层 1：socket(PF_CAN) + bind，绑定到 can0 这类接口
//   层 2：epoll 监听这个 socket 的可读事件
//   层 3：一个 read_thread_ 循环 epoll_wait + recv，把帧交给回调
//         + 一个 daemon_thread_ 每 100ms 检查 ok_，断了就重连
//
// 和 hikrobot.hpp 是同一个套路：业务线程只负责收发，守护线程负责自愈。
// ============================================================================

#ifndef IO__SOCKETCAN_HPP
#define IO__SOCKETCAN_HPP

#include <linux/can.h>
#include <net/if.h>
#include <sys/epoll.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <chrono>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <thread>

#include "tools/logger.hpp"

using namespace std::chrono_literals;

constexpr int MAX_EVENTS = 10;

namespace io
{
class SocketCAN
{
public:
  // 构造即开始工作：尝试打开接口，然后起守护线程。
  // 注意 try_open() 失败只 warn 不抛异常——所以「构造成功」不代表「CAN 通了」。
  // 这在比赛现场很方便（CAN 还没起来也能先启动程序），但也意味着
  // 你必须看日志才知道 CAN 到底有没有连上。
  SocketCAN(const std::string & interface, std::function<void(const can_frame & frame)> rx_handler)
  : interface_(interface),
    socket_fd_(-1),
    epoll_fd_(-1),
    rx_handler_(rx_handler),
    quit_(false),
    ok_(false)
  {
    try_open();

    // 守护线程
    // 每 100ms 看一眼 ok_：如果 read 线程因为错误退出了（它会把 ok_ 置 false），
    // 就 join 掉旧线程、关掉 fd、重新打开。
    // 这是 CAN 掉线自愈的全部机制——不需要用户干预。
    daemon_thread_ = std::thread{[this] {
      while (!quit_) {
        std::this_thread::sleep_for(100ms);

        if (ok_) continue;

        // 注意 join 之前必须确认可 join，否则会抛 std::system_error
        if (read_thread_.joinable()) read_thread_.join();

        close();
        try_open();
      }
    }};
  }

  ~SocketCAN()
  {
    // 三步顺序不能乱：先让两个线程退出（join），再关 fd。
    // 如果先 close 再 join，read 线程可能正在 recv 一个已关闭的 fd，
    // 会拿到 EBADF 然后 throw —— 虽然被 catch 了，但日志会很脏。
    quit_ = true;
    if (daemon_thread_.joinable()) daemon_thread_.join();
    if (read_thread_.joinable()) read_thread_.join();
    close();
    tools::logger()->info("SocketCAN destructed.");
  }

  // -------------------------------------------------------------------------
  // write：发一帧
  //
  // ⚠️ 失败直接抛异常。调用方 CBoard::send() 会捕获并 warn。
  //    问题在于 CommandGener 是 500Hz 循环——CAN 没连上时（socket_fd_ == -1），
  //    ::write(-1, ...) 返回 -1，每次都抛，每次都被 catch 打一条 warn。
  //    也就是**每秒 500 条警告日志**，会把有用的日志全冲掉，还会因为 IO 阻塞拖慢循环。
  //    更合理的做法是「连续失败 N 次才打一条」或者直接检查 socket_fd_。
  // -------------------------------------------------------------------------
  void write(can_frame * frame) const
  {
    if (::write(socket_fd_, frame, sizeof(can_frame)) == -1)
      throw std::runtime_error("Unable to write!");
  }

private:
  std::string interface_;
  int socket_fd_;
  int epoll_fd_;
  // quit_ / ok_ 都是普通 bool，被多个线程读写，严格说是数据竞争。
  // 实践上单字节读写不会撕裂，而且这两个变量只用于「尽力而为」的状态判断，
  // 偶尔读到旧值也不影响正确性。改成 std::atomic<bool> 更规范。
  bool quit_;
  bool ok_;
  std::thread read_thread_;
  std::thread daemon_thread_;
  // ★ 单个 frame_ 被复用：recv 直接读进这个成员，然后立刻交给回调。
  //   这意味着回调**不能保存这个引用**（下一帧会覆盖它）。
  //   CBoard::callback 只是解析成四元数后 push 到队列，没有保存引用，所以安全。
  can_frame frame_;
  epoll_event events_[MAX_EVENTS];
  std::function<void(const can_frame & frame)> rx_handler_;

  // -------------------------------------------------------------------------
  // open：建 socket、绑接口、建 epoll、起 read 线程
  //
  // 任何一步失败都抛异常，由 try_open() 捕获。注意 bind 失败时会先 close(socket_fd_)，
  // 但**没有把 socket_fd_ 置回 -1**——如果之后 open 又失败，
  // 成员里留着的是一个已关闭的 fd 数值，下次 close() 会对它再 close 一次（EBADF，无害但脏）。
  // -------------------------------------------------------------------------
  void open()
  {
    socket_fd_ = socket(PF_CAN, SOCK_RAW, CAN_RAW);
    if (socket_fd_ < 0) throw std::runtime_error("Error opening socket!");

    // 把接口名（"can0"）转成接口索引（ifindex），bind 需要的是索引
    ifreq ifr;
    std::strncpy(ifr.ifr_name, interface_.c_str(), IFNAMSIZ - 1);
    if (ioctl(socket_fd_, SIOCGIFINDEX, &ifr) < 0)
      throw std::runtime_error("Error getting interface index!");

    sockaddr_can addr;
    std::memset(&addr, 0, sizeof(sockaddr_can));
    addr.can_family = AF_CAN;
    addr.can_ifindex = ifr.ifr_ifindex;
    if (bind(socket_fd_, (sockaddr *)&addr, sizeof(sockaddr_can)) < 0) {
      ::close(socket_fd_);
      throw std::runtime_error("Error binding socket to interface!");
    }

    epoll_event ev;
    epoll_fd_ = epoll_create1(0);
    if (epoll_fd_ == -1) throw std::runtime_error("Error creating epoll file descriptor!");

    // 只关心「可读」
    ev.events = EPOLLIN;
    ev.data.fd = socket_fd_;
    if (epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, ev.data.fd, &ev))
      throw std::runtime_error("Error adding socket to epoll file descriptor!");

    // 接收线程
    read_thread_ = std::thread([this]() {
      // ok_ = true 在**线程内部**而不是 open() 里设置，
      // 是为了保证「ok_ 为真时 read 线程确实在跑」。
      // 如果放在 open() 里，会有个时间窗：ok_ 已真但线程还没起来，
      // 此时守护线程不会重连，而实际没人收数据。
      ok_ = true;
      while (!quit_) {
        // ⚠️ 这个 10us 的 sleep 意义不大：下面的 epoll_wait 本身就会阻塞最多 2ms，
        //    所以它只是「有数据时不要连续跑满 CPU」的礼节性让步。
        //    10us 的精度在 Linux 用户态根本达不到（实际会睡几十微秒），
        //    而且每次循环都多一次系统调用。可以删掉。
        std::this_thread::sleep_for(10us);

        try {
          read();
        } catch (const std::exception & e) {
          tools::logger()->warn("SocketCAN::read() failed: {}", e.what());
          // 出错就退出线程，把重连交给守护线程。
          ok_ = false;
          break;
        }
      }
    });

    tools::logger()->info("SocketCAN opened.");
  }

  void try_open()
  {
    try {
      open();
    } catch (const std::exception & e) {
      tools::logger()->warn("SocketCAN::open() failed: {}", e.what());
    }
  }

  // -------------------------------------------------------------------------
  // read：epoll 等可读 → 读一帧 → 调回调
  //
  // epoll_wait 的超时是 2ms。所以即使没有数据，这个函数也会每 2ms 返回一次 0，
  // 循环再调一次。这个 2ms 决定了 CAN 收包的最小延迟颗粒度。
  //
  // 注意 num_events > 0 时，对**每个** event 都执行一次 recv(socket_fd_)——
  // 但这里只注册了一个 fd，epoll 对同一 fd 只报一次，所以 num_events 最多是 1。
  // 如果将来注册了多个 fd，这个写法就读错了（会从一个 fd 连读 N 帧，
  // 而且 MSG_DONTWAIT 会返回 EAGAIN → throw → 触发重连）。
  // 真要用多 fd，得改成用 events_[i].data.fd。
  // -------------------------------------------------------------------------
  void read()
  {
    int num_events = epoll_wait(epoll_fd_, events_, MAX_EVENTS, 2);
    if (num_events == -1) throw std::runtime_error("Error wating for events!");

    for (int i = 0; i < num_events; i++) {
      // ⚠️ 没有检查 num_bytes 是否等于 sizeof(can_frame)。
      //   正常情况下一帧 CAN 就是 16 字节（或 72 字节 for CAN FD），
      //   但如果读到部分数据，frame_ 里就是「新数据 + 上一帧残留」，会解析出错误的四元数。
      //   实际很少发生，但这是数据校验缺失的地方。
      ssize_t num_bytes = recv(socket_fd_, &frame_, sizeof(can_frame), MSG_DONTWAIT);
      if (num_bytes == -1) throw std::runtime_error("Error reading from SocketCAN!");

      // 回调在**接收线程**里执行，所以回调必须轻量。
      // CBoard::callback 只做「拆 int16 + 校验 + 入队」，符合要求。
      rx_handler_(frame_);
    }
  }

  void close()
  {
    if (socket_fd_ == -1) return;
    epoll_ctl(epoll_fd_, EPOLL_CTL_DEL, socket_fd_, NULL);
    ::close(epoll_fd_);
    ::close(socket_fd_);
    // ⚠️ 没有把 socket_fd_ / epoll_fd_ 置回 -1。
    //    所以第二次调 close() 会重复 close 同一个 fd 数值 —— 如果那个数值
    //    已经被系统分配给了别的 fd（比如相机），就会把相机关掉。
    //    当前调用路径下 close() 只在「守护线程重连」和「析构」时各调一次，
    //    且守护线程之后会 try_open 覆盖掉旧值，所以实际不会二次 close。
    //    但这种「不置空」的写法迟早会出问题，标准做法是置 -1 并让 close() 幂等。
  }
};

}  // namespace io

#endif  // IO__SOCKETCAN_HPP
