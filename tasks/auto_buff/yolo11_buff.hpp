#ifndef AUTO_BUFF__YOLO11_BUFF_HPP
#define AUTO_BUFF__YOLO11_BUFF_HPP
// ============================================================================
// yolo11_buff.hpp —— 能量机关专用检测器
//
// 和 auto_aim 里的 YOLO11 是**完全独立的两套实现**（不继承 YOLOBase）：
//   自瞄：38 类 + 4 关键点，走 PrePostProcessor 自动做预处理
//   打符：1 类 + 6 关键点，预处理全部手写（fill_tensor_data_image）
//
// 输出格式 [1, 17, 8400]（列优先），17 行 = 4 框 + 1 分数 + 6×2 关键点。
// 6 个关键点的语义见 buff_solver.hpp 的 OBJECT_POINTS：
// 上、右、下、左、中心、内侧参考点。
//
// ★ 这个类有两个入口，但只有一个是能用的：
//   get_onecandidatebox()      —— 正确实现，主链路在用（大符）
//   get_multicandidateboxes()  —— 有三处明显错误，实际不可用（见 .cpp）
// 所以 detect_24（小符多候选）这条路是可疑的。
// ============================================================================
#include <yaml-cpp/yaml.h>

#include <filesystem>
#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>

#include "tools/logger.hpp"

namespace auto_buff
{
// ⚠️ 声明了但**从未被使用**：本类只取第 4 行的单个分数（没有多类 softmax），
// 所以这张类别表是给多类模型准备的遗留物。"r" 大概指「红」。
const std::vector<std::string> class_names = {"buff", "r"};

class YOLO11_BUFF
{
public:
  struct Object
  {
    cv::Rect_<float> rect;
    // label 声明了但两个检测函数都**没有赋值**——单类别模型不需要。
    // 读它只会得到未初始化的值。
    int label;
    float prob;
    // 6 个关键点，(x, y) 交错成 12 个 float 存在中间数组里。
    std::vector<cv::Point2f> kpt;
  };

  YOLO11_BUFF(const std::string & config);

  // 使用NMS，用来获取多个框
  // ⚠️ 这条路径有三处错误（局部张量遮蔽、缩放因子、关键点切分起点），
  //    实际上推理的是构造时的空张量。详见 .cpp 里的逐条说明。
  std::vector<Object> get_multicandidateboxes(cv::Mat & image);

  // 寻找置信度最高的框
  // 这是唯一正确的实现，mt_standard 的打符链路走的就是它。
  std::vector<Object> get_onecandidatebox(cv::Mat & image);

private:
  ov::Core core;  // 创建OpenVINO Runtime Core对象
  std::shared_ptr<ov::Model> model;
  ov::CompiledModel compiled_model;
  ov::InferRequest infer_request;
  // 注意这个张量是**成员**，构造时从 infer_request 取得并 set_shape。
  // 它的数据由 fill_tensor_data_image 原地填充（零拷贝），
  // 所以 get_onecandidatebox 不需要再 set_input_tensor——request 和张量共享内存。
  ov::Tensor input_tensor;
  // 6 个关键点。注意注释里两种模型都提到过（17 行 / 15 行），
  // 说明换过模型版本，而这个常量没有跟着分成两套。
  const int NUM_POINTS = 6;

  // 转换图像数据: 先转换元素类型, (可选)然后归一化到[0, 1], (可选)然后交换RB通道
  void convert(
    const cv::Mat & input, cv::Mat & output, const bool normalize, const bool exchangeRB) const;

  // 对网络的输入为图片数据的节点进行赋值，实现图片数据输入网络,return 缩放因子, 该缩放是为了将input_image塞进input_tensor
  //
  // ★ 返回的其实是 **1/scale**（放大倍数），不是 scale。调用方用它把
  //   640 坐标系下的坐标还原回原图：orig = coord * (1/scale)。
  //   命名和注释都容易让人以为是 scale 本身。
  float fill_tensor_data_image(ov::Tensor & input_tensor, const cv::Mat & input_image) const;

  // 打印模型信息, 这个函数修改自$${OPENVINO_COMMON}/utils/src/args_helper.cpp的同名函数
  // 用的是 std::cout 而不是 logger，且构造里的调用点被注释掉了。
  // 排查「模型输出形状和代码假设不符」时打开它最直接。
  void printInputAndOutputsInfo(const ov::Model & network);

  // 将image保存为"../result/$${programName}.jpg"
  //
  // ⚠️ 路径是**相对工作目录**的 "../result/"，不是配置里的 save_path。
  //    get_onecandidatebox 里每帧置信度 < 0.7 都会调用它，
  //    连续跑一会儿就能写满硬盘。调试完记得关掉那行。
  void save(const std::string & programName, const cv::Mat & image);
};
}  // namespace auto_buff
#endif