// ============================================================================
// yaml.hpp —— 配置读取（纯头文件，模板 + inline）
// ============================================================================
//
// 两个函数，设计取向非常明确：**配置缺失时宁可崩，也不给默认值**。
//
// 为什么这是对的：视觉参数（相机内参、阈值、偏移角）如果静默用了错误的默认值，
// 程序会「正常运行但打不准」，现场排查极难。直接 exit 反而能立刻暴露。
//
// 代价：所有错误处理都是 `exit(1)`，不留栈、不抛异常、无法被上层捕获。
// 所以启动阶段必须从仓库根目录运行，且 yaml 要齐全——否则程序秒退，
// 只留下一行 error 日志（在 logs/ 里）。
// ============================================================================

#ifndef TOOLS__YAML_HPP
#define TOOLS__YAML_HPP

#include <yaml-cpp/yaml.h>

#include "tools/logger.hpp"

namespace tools
{
// 读文件。只捕获两种异常：文件打不开、语法错。
//
// 注意函数末尾**没有 return 语句**：两个 catch 都调 exit(1)，编译器知道
// exit 是 noreturn，所以不会报警告。如果哪天把 exit 改成别的处理，
// 这里会立刻变成「控制流到达末尾」的未定义行为。
//
// 另外：YAML::LoadFile 还可能抛其他异常（内存不足等），没被捕获，
// 会一路冒到 main 外面直接 terminate。对配置读取来说可以接受。
inline YAML::Node load(const std::string & path)
{
  try {
    return YAML::LoadFile(path);
  } catch (const YAML::BadFile & e) {
    logger()->error("[YAML] Failed to load file: {}", e.what());
    exit(1);
  } catch (const YAML::ParserException & e) {
    logger()->error("[YAML] Parser error: {}", e.what());
    exit(1);
  }
}

// 按 key 读值并转成 T。
//
// 三个使用要点：
//   1) 用 `if (yaml[key])` 判存在性。注意这个运算符在 yaml-cpp 里对
//      「定义了但值为 null」也返回 false，所以 `key:` 后面空着会走到 exit。
//   2) 类型转换失败（比如 yaml 里是字符串但 T 是 int）会抛 YAML::BadConversion，
//      **这里没有捕获**——所以会冒出去 terminate。报错信息只有一句
//      "bad conversion"，不告诉你是哪个 key，定位很费劲。
//   3) T 可以是 std::string / int / double / vector<double> 等，
//      靠 yaml-cpp 的 as<T>() 支持。传不支持的类型会在编译期报错。
template <typename T>
inline T read(const YAML::Node & yaml, const std::string & key)
{
  if (yaml[key]) return yaml[key].as<T>();
  logger()->error("[YAML] {} not found!", key);
  exit(1);
}

}  // namespace tools

#endif  // TOOLS__YAML_HPP
