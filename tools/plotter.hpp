// ============================================================================
// plotter.hpp —— 实时曲线（UDP 发 JSON 到本机 9870 端口）
//
// 名字叫 Plotter，但它**自己不画任何东西**。它只做一件事：
// 把 nlohmann::json 序列化成文本，用 UDP 打到 127.0.0.1:9870。
// 真正的绘图在另一个 Python 脚本里（不在本仓库），那个脚本监听这个端口、
// 把 JSON 里的字段画成实时曲线。
//
// 为什么用 UDP 而不是写文件：
//   每帧都写文件会让磁盘成为瓶颈，而且想「边跑边看」；UDP 丢一点数据无所谓
//   （曲线少一个点看不出来），但不会阻塞调用方。这是调试工具的典型取舍。
//
// 调试程序里的典型用法（见 mt_auto_aim_debug.cpp）：
//   nlohmann::json data;
//   data["t"] = ...;  data["cmd_yaw"] = ...;
//   plotter_.plot(data);
// ============================================================================

#ifndef TOOLS__PLOTTER_HPP
#define TOOLS__PLOTTER_HPP

#include <netinet/in.h>  // sockaddr_in

#include <mutex>
#include <nlohmann/json.hpp>
#include <string>

namespace tools
{
class Plotter
{
public:
  // host/port 有默认值，所以绝大多数地方直接 `Plotter plotter;` 就行。
  // 注意默认端口 9870 是硬编码在 Python 脚本那边的，改这里要同步改那边。
  Plotter(std::string host = "127.0.0.1", uint16_t port = 9870);

  ~Plotter();

  // 序列化 + 发送。注意：
  //   - 数据量大时 JSON 序列化本身有开销（每帧几百字节，可以接受）
  //   - sendto 失败**不会抛异常也不会重试**（UDP 语义），
  //     所以接收端没开时，你会看到程序一切正常、就是没曲线
  void plot(const nlohmann::json & json);

private:
  int socket_;
  sockaddr_in destination_;
  // 加锁是因为 CommandGener 线程（500Hz）和主线程都可能调用。
  // 实际上通常只有一处调用，这个锁属于「保险」而非「必需」。
  std::mutex mutex_;
};

}  // namespace tools

#endif  // TOOLS__PLOTTER_HPP
