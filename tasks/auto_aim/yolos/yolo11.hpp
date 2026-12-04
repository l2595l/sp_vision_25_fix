// ============================================================================
// yolo11.hpp —— YOLO11 装甲板检测器声明
//
// 三个检测器里**输出格式最反直觉**的一个：
//   张量形状是 [1, 50, 8400]，即「列优先」——50 个属性排在前面，8400 个候选框排在后面。
//   所以必须先 transpose 成 [8400, 50] 才能按行遍历。这是 YOLO11 官方导出的默认格式。
//
// 和 YOLOv5 的关键差别：
//   YOLOv5：双头（颜色 4 类 + 编号 9 类），22 列，不需要 transpose
//   YOLO11：单头 38 类（颜色/编号/尺寸编码在一起），50 列，需要 transpose
//
// 38 类的定义见 armor.hpp 里那张表，class_num_ 必须和它对上。
// ============================================================================

#ifndef AUTO_AIM__YOLO11_HPP
#define AUTO_AIM__YOLO11_HPP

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
class YOLO11 : public YOLOBase
{
public:
  YOLO11(const std::string & config_path, bool debug);

  std::list<Armor> detect(const cv::Mat & bgr_img, int frame_count) override;

  std::list<Armor> postprocess(
    double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count) override;

private:
  std::string device_, model_path_;
  std::string save_path_, debug_path_;
  bool debug_, use_roi_;

  // ★ 38 是最重要的常量：class_num_ = 38 意味着
  //   列布局是 [4 个 xywh][38 个类别][8 个关键点] = 50 列。
  //   换模型时必须同步改这里，否则 colRange 会切错位置——
  //   症状不是崩溃，而是「关键点坐标变成分类分数」，PnP 解出一堆垃圾。
  const int class_num_ = 38;
  const float nms_threshold_ = 0.3;
  // 和 yolov5 一样是硬编码的粗筛阈值；真正生效的是 yaml 里的 min_confidence_
  const float score_threshold_ = 0.7;
  double min_confidence_, binary_threshold_;

  ov::Core core_;
  ov::CompiledModel compiled_model_;
  // 【优化】推理请求只创建一次、反复使用。原来每帧 create_infer_request()，
  // 会重复分配输入/输出 tensor 并绑定 plugin 内部结构，开销在百微秒级。
  // 本类走的是同步推理，单个请求复用是安全的。
  ov::InferRequest infer_request_;

  cv::Rect roi_;
  cv::Point2f offset_;
  cv::Mat tmp_img_;

  // 【优化】原来的 Detector detector_ 在本类里从未被使用（只有 yolov5 的
  // use_traditional_ 分支会用到），但它构造时会连带加载两份数字分类模型
  // （cv::dnn + OpenVINO 各一份），白白拖慢启动、占内存。已移除。
  //
  // 注意上面还 include 了 detector.hpp——现在这个 include 已经没有实际用途了，
  // 属于可以顺手删掉的残留。

  bool check_name(const Armor & armor) const;
  bool check_type(const Armor & armor) const;

  cv::Point2f get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center) const;

  std::list<Armor> parse(double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count);

  void save(const Armor & armor) const;
  void draw_detections(const cv::Mat & img, const std::list<Armor> & armors, int frame_count) const;
  // 把 4 个角点排成「左上→右上→右下→左下」。实现很朴素（按 y 分上下，再按 x 分左右），
  // 所以装甲板倾斜超过 45° 时会排错——详见 .cpp 里的说明。
  void sort_keypoints(std::vector<cv::Point2f> & keypoints);
};

}  // namespace auto_aim

#endif  //AUTO_AIM__YOLO11_HPP
