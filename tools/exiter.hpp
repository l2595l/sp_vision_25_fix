// ============================================================================
// exiter.hpp —— 优雅退出开关
//
// 全项目每个 main 都有一行 `tools::Exiter exiter;`，主循环写 `while (!exiter.exit())`。
// 它的唯一作用是捕获 Ctrl+C，把「进程被信号直接杀死」变成「循环正常结束后退出」。
//
// 为什么需要它：按下 Ctrl+C 时如果进程被直接杀死，正在运行的
// Camera / CBoard / Gimbal 的析构函数不会执行——
// 串口不被释放、CAN socket 不被关闭、海康相机句柄可能留在「已占用」状态。
// 下一次启动就会报「设备被占用」，只能拔插或重启。
//
// 有了它，Ctrl+C 只是把标志置真，主循环退出后再正常析构每一个对象。
// ============================================================================

#ifndef TOOLS__EXITER_HPP
#define TOOLS__EXITER_HPP

namespace tools
{
class Exiter
{
public:
  // 构造时注册 SIGINT 处理函数。注意实现用了**全局变量 + 全局初始化标志**，
  // 所以同一个进程里只能有一个 Exiter 实例——第二个会抛
  // "Multiple Exiter instances!"。这也间接保证了「谁先构造谁负责」。
  Exiter();

  // 就是读那个全局标志。注意它是 const 方法但读的是可变的全局变量，
  // 所以严格说不是线程安全的（信号处理函数在另一个上下文里写它）。
  bool exit() const;
};

}  // namespace tools

#endif  // TOOLS__EXITER_HPP
