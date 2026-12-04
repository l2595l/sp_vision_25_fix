// ============================================================================
// yolo.hpp —— 检测器的抽象接口与工厂
//
// 两个类，职责完全不同，但名字很像，容易混：
//
//   YOLOBase  纯虚基类，三个子类 YOLOV5 / YOLOV8 / YOLO11 各实现一遍。
//             只声明两个方法：detect（全链路）和 postprocess（只做后处理）。
//
//   YOLO      **包装器**（注意它不继承 YOLOBase），内部持有一个
//             unique_ptr<YOLOBase>，构造时按配置里的 yolo_name 决定 new 哪个子类。
//             上层只跟 YOLO 打交道，不知道底下是哪个版本。
//
// 为什么用「包装 + 基类」而不是「继承 + 工厂函数返回基类指针」：
//   这样 YOLO 是个**值类型**，可以直接当成员变量（mt_detector 里的 yolo_），
//   不需要手动管理 new/delete，也天然不可拷贝（unique_ptr 决定了这一点）。
// ============================================================================

#ifndef AUTO_AIM__YOLO_HPP
#define AUTO_AIM__YOLO_HPP

#include <opencv2/opencv.hpp>

#include "armor.hpp"

namespace auto_aim
{
class YOLOBase
{
public:
  // 完整检测：预处理 → 推理 → 解码 → NMS → 业务过滤
  virtual std::list<Armor> detect(const cv::Mat & img, int frame_count) = 0;

  // 只做后半段：解码 → NMS → 业务过滤。给多线程版本用（推理已在别处完成）。
  // 注意 output 是**非 const 引用**——因为 YOLO11 的 parse 里会原地 transpose，
  // 而 YOLOv5 不会。这个签名是为了迁就那个实现。
  virtual std::list<Armor> postprocess(
    double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count) = 0;

  // 虚析构函数**必须**有。
  // 这里没有显式写，是因为编译器会给有虚函数的类隐式生成——
  // 但隐式生成的虚析构是 public non-virtual？不，规则是：
  // 只要有虚函数，隐式析构函数就是 virtual。所以这里是安全的。
  // （一个常见的面试题：什么时候必须显式写虚析构？答：基类没有其他虚函数
  //   但又想通过基类指针 delete 派生类对象时。）
};

class YOLO
{
public:
  // ★ 默认 debug = true！
  //   但实际调用点都显式传了值：
  //     - mt_detector 里 yolo_(config_path, debug)，debug 来自它自己的构造参数（默认 false）
  //     - detector_video_test 里 YOLO yolo(config_path, true) 想看框
  //   如果谁忘了传，就会在实机上弹窗——而 imshow 会直接拖垮帧率。
  //   这个默认值是个隐患，改成 false 更安全。
  YOLO(const std::string & config_path, bool debug = true);

  std::list<Armor> detect(const cv::Mat & img, int frame_count = -1);

  std::list<Armor> postprocess(
    double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count);

private:
  // 多态通过这一层实现。构造之后就不再改变（没有 setter），所以是「策略对象」模式。
  std::unique_ptr<YOLOBase> yolo_;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__YOLO_HPP
