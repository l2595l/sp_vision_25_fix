// ============================================================================
// exiter.cpp —— 捕获 SIGINT，把「被信号杀死」变成「循环正常退出」
//
// 实现只有两个全局变量 + 一个信号处理函数，但有两处不属于「现代 C++ 最佳实践」
// 的写法，值得知道为什么它们在实践中能用：
//
// 1) 全局变量 exit_ 是普通 bool，不是 volatile sig_atomic_t。
//    严格按标准，信号处理函数只能访问 sig_atomic_t 或 volatile sig_atomic_t。
//    但 x86/ARM 上对齐的 bool 读写是单指令，不会撕裂，所以实际安全。
// 2) 信号处理函数用无捕获 lambda，它会被转成普通函数指针，可以注册。
//    另外 C 的 signal() 在 Linux 上是 BSD 语义（处理函数不会被自动重置），
//    所以按一次 Ctrl+C 之后仍然有效，可以反复触发。
//    （System V 的老实现会自动重置处理函数，那样第二次 Ctrl+C 就会直接杀掉进程。）
// ============================================================================

#include "exiter.hpp"

#include <csignal>
#include <stdexcept>

namespace tools
{
// 两个全局变量，作用域是全进程。
// 这也是为什么「一个进程只能有一个 Exiter」——标志位是共享的。
bool exit_ = false;
bool exiter_inited_ = false;

Exiter::Exiter()
{
  // 第二个 Exiter 会抛异常。这个检查存在的原因：
  // 如果允许创建多个，用户会以为「每个 Exiter 管自己的循环」，
  // 但实际它们共享同一个标志——按一次 Ctrl+C 会让所有循环都退出。
  // 与其让人误解，不如直接禁止。
  if (exiter_inited_) throw std::runtime_error("Multiple Exiter instances!");
  std::signal(SIGINT, [](int) { exit_ = true; });
  exiter_inited_ = true;
}

// 注意这是个 const 成员函数却在读全局可变状态。
// 主循环每帧都会调它一次，所以不能加锁（信号处理函数里加锁会死锁）。
bool Exiter::exit() const { return exit_; }

}  // namespace tools
