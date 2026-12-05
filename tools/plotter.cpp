// ============================================================================
// plotter.cpp —— UDP 发 JSON
//
// 20 行的实现，做三件事：建 socket、解析目标地址、sendto。
// 这里没有任何错误处理——建 socket 失败、地址非法、发送失败，全部静默。
//
// 这在「调试工具」的定位下是可以接受的：绘图挂了不影响视觉主链路。
// 但反过来也意味着，如果你发现「曲线一条都没有」，程序不会告诉你为什么：
//   - Python 端没启动         → sendto 成功但没人收（UDP 无连接，无报错）
//   - host 写错 / 端口被占     → 同上
//   - socket 创建失败（fd 耗尽）→ 每次 sendto(-1) 返回 -1，静默失败
// 排查时先确认 Python 那边在 listen，再用 `nc -ul 9870` 看有没有包。
// ============================================================================

#include "plotter.hpp"

#include <arpa/inet.h>   // htons, inet_addr
#include <sys/socket.h>  // socket, sendto
#include <unistd.h>      // close

namespace tools
{
Plotter::Plotter(std::string host, uint16_t port)
{
  // SOCK_DGRAM = UDP。选 UDP 的理由见 hpp：实时性优先，丢点无所谓。
  socket_ = ::socket(AF_INET, SOCK_DGRAM, 0);
  // ⚠️ 没有检查 socket_ < 0。fd 耗尽时会拿到 -1，
  //    后续 sendto(-1, ...) 每次都失败且不报错。

  destination_.sin_family = AF_INET;
  // htons：主机字节序 → 网络字节序。端口是 16 位，必须转。
  destination_.sin_port = ::htons(port);
  // inet_addr 只支持点分十进制 IPv4，失败返回 INADDR_NONE。
  // 也**没有检查**——host 写错就会往 255.255.255.255 发。
  destination_.sin_addr.s_addr = ::inet_addr(host.c_str());
}

// 析构关 socket。注意没有检查 socket_ 是否有效，
// 上面 socket() 失败时这里会 close(-1)（EBADF，无害）。
Plotter::~Plotter() { ::close(socket_); }

void Plotter::plot(const nlohmann::json & json)
{
  // 加锁：CommandGener 线程（500Hz）和主线程都可能调，JSON 序列化不是线程安全的。
  std::lock_guard<std::mutex> lock(mutex_);
  // dump() 每次都重新分配一个 std::string。每帧几百字节，
  // 130fps 下就是每秒几十 KB 的临时分配——可以接受，但不是零开销。
  // 想省的话可以用 dump(4, ' ', false) 之类的紧凑格式，或者复用缓冲区。
  auto data = json.dump();
  // 返回值（发送字节数）被丢弃。sendto 在 UDP 下几乎总是「成功」（写进内核缓冲），
  // 所以检查它意义也不大——真正丢包发生在网络栈之后。
  ::sendto(
    socket_, data.c_str(), data.length(), 0, reinterpret_cast<sockaddr *>(&destination_),
    sizeof(destination_));
}

}  // namespace tools
