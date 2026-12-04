// =============================================================================
// yolo.cpp —— 检测器工厂：按配置挑一个后端，对外只暴露统一接口
// =============================================================================
// 【为什么要有这一层】
//   三套实现（yolov5 / yolov8 / yolo11）的行为对上层完全一致：
//   输入一张 BGR 图，输出 list<Armor>。上层（Tracker）不该关心用的是哪套。
//   所以这里用 YOLOBase 虚接口 + unique_ptr 做运行时多态，
//   配置里改一行 yolo_name 就能换模型，其余代码一行不动。
//
// 【当前配置实际用的是 yolov5】
//   configs/standard3.yaml 和 sentry.yaml 都是 yolo_name: yolov5，
//   虽然仓库里同时带着 yolo11 和 yolov8 的模型。
//   想试 yolo11 只改这一行（前提是 yolo11_model_path 指向的文件存在）。
// =============================================================================

#include "yolo.hpp"

#include <yaml-cpp/yaml.h>

#include "yolos/yolo11.hpp"
#include "yolos/yolov5.hpp"
#include "yolos/yolov8.hpp"

namespace auto_aim
{
// 构造：读 yolo_name，实例化对应的实现类
//   第二个参数 debug 会一路传给实现类，决定要不要 cv::imshow 显示结果
//   （调试时传 true，上车时传 false——省一次图像拷贝和一次窗口刷新）
YOLO::YOLO(const std::string & config_path, bool debug)
{
  auto yaml = YAML::LoadFile(config_path);
  auto yolo_name = yaml["yolo_name"].as<std::string>();

  // 注意判断顺序：先 v8，再 11，最后 v5。字符串是精确匹配，
  // 写成 "yolo11" 不匹配 "yolov11"，写错就是抛异常而不是静默降级
  if (yolo_name == "yolov8") {
    yolo_ = std::make_unique<YOLOV8>(config_path, debug);
  }

  else if (yolo_name == "yolo11") {
    yolo_ = std::make_unique<YOLO11>(config_path, debug);
  }

  else if (yolo_name == "yolov5") {
    yolo_ = std::make_unique<YOLOV5>(config_path, debug);
  }

  else {
    // 这里抛异常是好事：配置写错应该在启动时就炸，而不是跑起来才发现没检测结果
    throw std::runtime_error("Unknown yolo name: " + yolo_name + "!");
  }
}

// 同步检测（单线程版用这条）
// frame_count 只是给画图时显示帧号用的，-1 表示不显示
std::list<Armor> YOLO::detect(const cv::Mat & img, int frame_count)
{
  return yolo_->detect(img, frame_count);
}

// 只做后处理（双线程版用这条）
// 预处理和推理已经在检测线程里做完了，主线程拿到输出张量后调这个解码
std::list<Armor> YOLO::postprocess(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  return yolo_->postprocess(scale, output, bgr_img, frame_count);
}

}  // namespace auto_aim
