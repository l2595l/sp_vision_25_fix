// ============================================================================
// logger.cpp —— 日志器实现
//
// 两个输出目标同时写：
//   文件：logs/YYYY-MM-DD_HH-MM-SS.log（每次运行一个新文件）
//   控制台：带颜色（stdout_color_sink）
//
// ★ 曾经的一个坑（现已修复）：**logs/ 目录不会自动创建**。
//   basic_file_sink 在目录不存在时会抛 spdlog_ex，而这个异常发生在
//   第一次打日志的时候——也就是程序刚启动就崩，报错还很难懂。
//   现在 set_logger() 开头会 `std::filesystem::create_directories("logs")`，
//   所以"换机器 clone 下来第一次运行必崩"这个问题不存在了。
// ============================================================================

#include "logger.hpp"

#include <fmt/chrono.h>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <chrono>
#include <filesystem>
#include <string>

namespace tools
{
// 全局实例。初始为 nullptr，表示「还没创建」。
// 注意它是**定义在 .cpp 里的全局变量**，不是单例类的静态成员——
// 效果一样，但更简单。
std::shared_ptr<spdlog::logger> logger_ = nullptr;

void set_logger()
{
  // 文件名带时间戳，精确到秒。同一秒内启动两次会**覆盖**前一个日志
  //（因为 basic_file_sink 的第二个参数 true = truncate）。
  auto file_name = fmt::format("logs/{:%Y-%m-%d_%H-%M-%S}.log", std::chrono::system_clock::now());
  // 【已修复】先确保 logs/ 存在。
  // 原来直接建 basic_file_sink：目录不存在时它抛 spdlog_ex，
  // 而这个异常发生在"第一次打日志"那一刻——程序刚启动就崩，报错还很难懂。
  // 仓库里能跑只是因为目录已经被建过；换机器 clone 下来第一次运行必崩。
  std::filesystem::create_directories("logs");
  // _mt 后缀表示 multi-threaded（内部加锁）。必须用 _mt 版本，
  // 因为日志会从检测线程、CAN 回调线程、主线程同时打。
  auto file_sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>(file_name, true);
  file_sink->set_level(spdlog::level::debug);

  auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
  console_sink->set_level(spdlog::level::debug);

  // 名字传空字符串 ""，所以这个 logger 不会注册到 spdlog 的全局注册表里，
  // 只能通过 tools::logger() 拿到。这是个避免重名冲突的取巧做法。
  logger_ = std::make_shared<spdlog::logger>("", spdlog::sinks_init_list{file_sink, console_sink});
  logger_->set_level(spdlog::level::debug);
  // ★ flush_on(info)：info 及以上（info/warn/error/critical）**立即刷盘**，
  //   debug 只在缓冲区满时刷。
  //   这个策略是对的：崩溃时最需要看的是 warn/error，而它们保证已经落盘。
  //   代价是 debug 日志在崩溃时可能丢最后几条——调试偶发问题时要注意这点。
  //   （想看全部 debug，把它改成 flush_on(debug)，但 IO 开销会明显上升）
  logger_->flush_on(spdlog::level::info);
}

std::shared_ptr<spdlog::logger> logger()
{
  if (!logger_) set_logger();
  return logger_;
}

}  // namespace tools
