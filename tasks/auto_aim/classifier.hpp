// =============================================================================
// classifier.hpp —— 装甲板「数字分类器」（传统法专用，YOLO 路径不用）
// =============================================================================
// 【它是干什么的】
//   传统灯条法只能判断"这里有一块装甲板"，但不知道它是几号、是敌是友。
//   于是把装甲板中间的图案裁出来，喂给一个小网络做 9 分类：
//   one/two/three/four/five/sentry/outpost/base/not_armor
//
// 【为什么 YOLO 路径不用它】
//   YOLO 的网络直接输出 38 类（见 armor.hpp 的 armor_properties 表），
//   一次前向就同时得到颜色、编号、大小，不需要这个二次分类。
//   所以这个类只在 `use_traditional: true` 且走 detector.cpp 时才会被调用。
//
// 【一个明显的浪费】
//   构造函数里同时加载了两份模型：cv::dnn 的 Net 和 OpenVINO 的 CompiledModel，
//   而实际只会用其中一个（classify 用 cv::dnn，ovclassify 用 OpenVINO）。
//   在 Jetson/NUC 上，多编译一份模型要花几秒钟和几百 MB 内存。
// =============================================================================

#ifndef AUTO_AIM__CLASSIFIER_HPP
#define AUTO_AIM__CLASSIFIER_HPP

#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include <string>

#include "armor.hpp"

namespace auto_aim
{
class Classifier
{
public:
  explicit Classifier(const std::string & config_path);

  // 走 OpenCV 的 dnn 后端（导入的是 ONNX）
  void classify(Armor & armor);

  // 走 OpenVINO 后端（先把 ONNX 读进来再编译成 IR 执行）
  // 两者做的是同一件事，只是推理引擎不同，用于对比性能
  void ovclassify(Armor & armor);

private:
  cv::dnn::Net net_;                  // OpenCV 后端
  ov::Core core_;                     // OpenVINO 后端（读模型用）
  ov::CompiledModel compiled_model_;  // OpenVINO 编译产物
};

}  // namespace auto_aim

#endif  // AUTO_AIM__CLASSIFIER_HPP
