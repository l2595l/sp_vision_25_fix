// ============================================================================
// detection.hpp —— 单路相机的检测结果包
//
// 这个结构体是「并行感知」的传递单位：每个相机线程检测完，把结果打成
// 一个 DetectionResult 塞进队列，主线程再统一排序、决策。
//
// 名字叫 Detection（检测），但它其实包含了「该往哪转」的信息
// （delta_yaw / delta_pitch），也就是已经算过一部分决策了。
// 所以它更像「一路视野的完整结论」而不是原始检测。
// ============================================================================

#ifndef OMNIPERCEPTION__DETECTION_HPP
#define OMNIPERCEPTION__DETECTION_HPP

#include <chrono>
#include <list>

#include "tasks/auto_aim/armor.hpp"

namespace omniperception
{
//一个识别结果可能包含多个armor,需要排序和过滤。armors, timestamp, delta_yaw, delta_pitch
struct DetectionResult
{
  std::list<auto_aim::Armor> armors;
  std::chrono::steady_clock::time_point timestamp;
  // ⚠️ 这两个没有默认初始化，是未定义值。
  //    生产者（parallel_infer）会显式赋值，所以正常路径没问题；
  //    但如果有人 `DetectionResult dr;` 之后忘了赋值就读，会拿到垃圾。
  double delta_yaw;    //rad
  double delta_pitch;  //rad

  // Assignment operator
  //
  // ⚠️ 这个手写的 operator= 是**多余的**：四个成员都是可拷贝类型
  //    （list / time_point / double），编译器生成的默认版本完全等价，
  //    而且默认版本还会正确处理自赋值（这里也处理了，但没必要手写）。
  //
  //    手写它的唯一可能原因是「历史上曾经有过指针成员」，或者作者习惯了显式写。
  //    建议删掉，让编译器生成。
  DetectionResult & operator=(const DetectionResult & other)
  {
    if (this != &other) {
      armors = other.armors;
      timestamp = other.timestamp;
      delta_yaw = other.delta_yaw;
      delta_pitch = other.delta_pitch;
    }
    return *this;
  }
};
}  // namespace omniperception

#endif
