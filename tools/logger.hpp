// ============================================================================
// logger.hpp —— 全局日志器（spdlog 封装）
//
// 全项目都通过 `tools::logger()->info(...)` 打日志。这个头文件只暴露一个
// 返回 shared_ptr 的函数，把所有 spdlog 的细节挡在后面。
//
// 好处是将来换日志库只改 .cpp；坏处是**没有任何日志级别的开关**——
// 现在是硬编码 debug 级别，实机上会打很多调试信息（虽然多半被 flush 策略过滤）。
// ============================================================================

#ifndef TOOLS__LOGGER_HPP
#define TOOLS__LOGGER_HPP

#include <spdlog/spdlog.h>

namespace tools
{
// 返回全局唯一的 logger。第一次调用时才真正创建（懒初始化）。
//
// ⚠️ 注意这个懒初始化**不是线程安全的**：如果两个线程同时第一次调用，
//    可能各自创建一个 logger，其中一个泄漏。实际主程序里第一条日志
//    总在主线程、且早于其他线程启动，所以没暴露。
//    规范做法是用 `static` 局部变量（C++11 起保证线程安全）或者显式加锁。
std::shared_ptr<spdlog::logger> logger();

}  // namespace tools

#endif  // TOOLS__LOGGER_HPP
