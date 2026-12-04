// ============================================================================
// yolov5.hpp —— YOLOv5 装甲板检测器声明
//
// 继承自 YOLOBase（见 yolo.hpp），和 YOLOV8 / YOLO11 是同一套接口的三个实现。
// 选哪个由配置里的 yolo_name 决定，工厂在 yolo.cpp 里。
//
// 三者的差异只在「输出张量长什么样」：
//   yolov5: [1, 25200, 22]  双头（颜色 4 类 + 编号 9 类）
//   yolov8: [1, 8400, 14]   单头 2 类 + 4 点
//   yolo11:[1, 50, 8400]    单头 38 类 + 4 点，需要 transpose
// ============================================================================

#ifndef AUTO_AIM__YOLOV5_HPP
#define AUTO_AIM__YOLOV5_HPP

#include <list>
#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include <string>
#include <vector>

#include "tasks/auto_aim/armor.hpp"
#include "tasks/auto_aim/detector.hpp"
#include "tasks/auto_aim/yolo.hpp"

namespace auto_aim
{
class YOLOV5 : public YOLOBase
{
public:
  // 构造时读配置、建 OpenVINO 预处理管线、编译模型。
  // debug = true 会在每帧画框并 imshow，实机上必须是 false（imshow 是阻塞的）。
  YOLOV5(const std::string & config_path, bool debug);

  // 完整链路：预处理 → 推理 → 解码 → NMS → 业务过滤
  std::list<Armor> detect(const cv::Mat & bgr_img, int frame_count) override;

  // 只做后半段（解码 → NMS → 业务过滤），给多线程版本用。
  // 生产者线程负责预处理和推理，消费者线程调这个来解析。
  std::list<Armor> postprocess(
    double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count) override;

private:
  std::string device_, model_path_;
  // save_path_ 是难例图片的落盘目录（"imgs"），构造函数里会创建。
  // debug_path_ **声明了但从未被赋值或使用**，是历史遗留。
  std::string save_path_, debug_path_;
  bool debug_, use_roi_, use_traditional_;

  // ---- 下面三个是硬编码的常量，不读配置 ----
  // class_num_ = 13：颜色 4 + 编号 9。但注意——**这个成员在 yolov5.cpp 里从未被使用**
  //   （解码时直接写死 colRange(9,13) 和 colRange(13,22)）。
  //   只有 yolov8.cpp / yolo11.cpp 真正用了 class_num_。
  //   所以改这个数对 YOLOv5 完全没影响，是个死成员。
  const int class_num_ = 13;
  // NMS 的 IoU 阈值。0.3 偏严格，因为装甲板密集时（哨兵、多车并排）
  // 包围盒重叠严重，放宽会保留重复框。
  const float nms_threshold_ = 0.3;
  // 粗筛阈值：在 NMS 之前就把低于 0.7 的候选丢掉，目的是减少送进 NMS 的框数。
  // 真正决定「报不报」的是 min_confidence_（从 yaml 读，默认 0.8）。
  // 两个阈值分散在两处，调参时容易只改一个——见 .cpp 里 NMSBoxes 那一段的说明。
  const float score_threshold_ = 0.7;
  // binary_threshold_ 从 yaml 的 threshold 读出，但**读进来之后从未使用**。
  // 名字暗示它本来是给传统灯条法做二值化的，后来那部分逻辑挪进了 Detector，
  // 这里就空转了。（yolov8 / yolo11 里同样如此）
  double min_confidence_, binary_threshold_;

  ov::Core core_;
  ov::CompiledModel compiled_model_;

  // ROI 与它的原点偏移。offset_ 用来把 ROI 局部坐标还原成整图坐标。
  cv::Rect roi_;
  cv::Point2f offset_;
  // tmp_img_ 只给 save() 用：存难例图时需要拿到「当前这一帧」。
  cv::Mat tmp_img_;

  // 传统灯条检测器。只在 use_traditional_ = true 时被调用，
  // 作用是在网络给出的框内重新精修 4 个角点（亚像素级）。
  // 注意它构造时也读了一遍配置，但传的 debug = false。
  Detector detector_;
  // 多线程版本需要访问 postprocess 和内部成员，所以开放友元。
  // 注意 postprocess 本身是 public 的，这个 friend 主要是为将来访问私有成员留的。
  friend class MultiThreadDetector;

  // 业务过滤：名字有效 + 置信度达标
  bool check_name(const Armor & armor) const;
  // 业务过滤：尺寸与编号自洽（小装甲板不可能是 1 号/基地，反之亦然）
  bool check_type(const Armor & armor) const;

  // 归一化中心点（0~1），供 Tracker 判断「哪个目标离画面中心近」
  cv::Point2f get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center) const;

  // 核心解码函数
  std::list<Armor> parse(double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count);

  // 存难例图（当前调用点都被注释掉了）
  void save(const Armor & armor) const;
  // 调试绘制
  void draw_detections(const cv::Mat & img, const std::list<Armor> & armors, int frame_count) const;
  // 数值稳定版 sigmoid
  double sigmoid(double x);
};

}  // namespace auto_aim

#endif  //AUTO_AIM__YOLOV5_HPP
