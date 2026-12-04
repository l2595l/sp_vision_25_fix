// ============================================================================
// mt_detector.cpp —— 多线程检测器实现
//
// 注意本文件已经过本地优化（未提交到远端），改动处都在注释里标了「【优化】」：
//   1) 修 ov::Tensor 外部内存的 use-after-free
//   2) 队列满时改丢最旧帧，深度 16 → 3
// 其余逻辑与上游一致。
// ============================================================================

#include "mt_detector.hpp"

#include <yaml-cpp/yaml.h>

namespace auto_aim
{
namespace multithread
{

// ---------------------------------------------------------------------------
// 构造：再建一套 OpenVINO 预处理管线 + 编译模型
//
// 三项和 yolov5.cpp 的对比，值得注意：
//
//  1) device 从配置读，和 YOLOV5 一致；
//  2) 编译用的是 **THROUGHPUT** 模式，而 yolov5.cpp 里是 LATENCY。
//     这不是笔误：多线程流水的目标是「单位时间处理尽量多的帧」，
//     OpenVINO 在 THROUGHPUT 模式下会开多个 infer stream 并行，
//     单帧延迟略增但吞吐明显提升。对 130fps 的相机，吞吐才是矛盾。
//  3) 少了 roi / use_traditional 的处理——本类**不支持 ROI**（见 pop 里的说明）。
// ---------------------------------------------------------------------------
MultiThreadDetector::MultiThreadDetector(const std::string & config_path, bool debug)
: yolo_(config_path, debug)
{
  auto yaml = YAML::LoadFile(config_path);
  // 配置文件里的模型是「按名字拼路径」的：yolo_name = "yolov5" →
  // 去读 "yolov5_model_path" 这个键。所以 yolo_name 和 *_model_path 必须成对改，
  // 只改一个会读到另一个模型的路径（或者直接键不存在抛异常）。
  auto yolo_name = yaml["yolo_name"].as<std::string>();
  auto model_path = yaml[yolo_name + "_model_path"].as<std::string>();
  device_ = yaml["device"].as<std::string>();

  auto model = core_.read_model(model_path);
  ov::preprocess::PrePostProcessor ppp(model);
  auto & input = ppp.input();

  input.tensor()
    .set_element_type(ov::element::u8)
    .set_shape({1, 640, 640, 3})  // TODO
    // ↑ 640×640 写死。改模型输入尺寸时这里和 push() 里的 resize 要一起改。
    .set_layout("NHWC")
    .set_color_format(ov::preprocess::ColorFormat::BGR);

  input.model().set_layout("NCHW");

  input.preprocess()
    .convert_element_type(ov::element::f32)
    .convert_color(ov::preprocess::ColorFormat::RGB)
    // .resize(ov::preprocess::ResizeAlgorithm::RESIZE_LINEAR)
    // ↑ 被注释掉的 resize：本可以把「缩放到 640」这一步也交给 OpenVINO 做，
    //   但那样就得把整幅原图（比如 1920×1080）塞进张量，传输成本更高，
    //   所以在 CPU 上先 cv::resize 更划算。这行注释说明作者试过这条路。
    .scale(255.0);

  model = ppp.build();
  compiled_model_ = core_.compile_model(
    model, device_, ov::hint::performance_mode(ov::hint::PerformanceMode::THROUGHPUT));

  tools::logger()->info("[MultiThreadDetector] initialized !");
}

// ---------------------------------------------------------------------------
// push：采集线程调用。只做「缩放 + 提交推理」，不做任何解析
//
// 注意参数是**按值**传 cv::Mat，但 cv::Mat 的拷贝是浅拷贝（只复制引用计数和指针），
// 所以这里并没有真的复制像素。真正的复制发生在下面 img.clone()。
// ---------------------------------------------------------------------------
void MultiThreadDetector::push(cv::Mat img, std::chrono::steady_clock::time_point t)
{
  // ---- 等比缩放到 640（letterbox 第一步）----
  // 和 yolov5.cpp 的 detect() 完全一样：取较小缩放比，保证不变形。
  auto x_scale = static_cast<double>(640) / img.rows;
  auto y_scale = static_cast<double>(640) / img.cols;
  auto scale = std::min(x_scale, y_scale);
  auto h = static_cast<int>(img.rows * scale);
  auto w = static_cast<int>(img.cols * scale);

  // preproces
  // 黑底 640×640，把缩放后的图贴在左上角。黑边在右侧和下侧，
  // 所以坐标还原时只需要除以 scale，不需要减 padding 偏移。
  auto input = cv::Mat(640, 640, CV_8UC3, cv::Scalar(0, 0, 0));
  auto roi = cv::Rect(0, 0, w, h);
  cv::resize(img, input(roi), {w, h});

  // 取一下输入端口，确认模型有输入。（这个变量没被使用，加 (void) 消警告）
  auto input_port = compiled_model_.input();  // 保留：用于确认输入端口存在
  (void)input_port;
  // 每次 push 都新建 InferRequest。这里和 yolov5.cpp 一样是老写法，
  // 其实可以做一个 request pool 复用——create 的开销是百微秒级。
  auto infer_request = compiled_model_.create_infer_request();
  // ★ ov::Tensor 只是**包装** input.data，不接管所有权。
  ov::Tensor input_tensor(ov::element::u8, {1, 640, 640, 3}, input.data);

  infer_request.set_input_tensor(input_tensor);
  // start_async() 立即返回，推理在 OpenVINO 的线程池里跑。
  // 此时 input_tensor 仍然指向 input.data —— 所以 input 绝对不能在这里析构！
  infer_request.start_async();

  // 【优化】把 input 一起入队：保证推理期间它不被释放（修 use-after-free）
  //
  // 原代码是：queue_.push({img.clone(), t, std::move(infer_request)});
  // 而 input 是 push() 的局部变量，函数一返回就析构，推理线程可能还在读那块内存。
  // 症状是「偶发检测框错位/漏检」，因为读到的可能是刚被别的线程复用的内存，
  // 表现为一张「半新半旧」的图。极难复现、极难定位。
  //
  // 这里用 std::move(input)：cv::Mat 的移动只是搬指针，零拷贝。
  //
  // img.clone() 是必要的：调用方（mt_standard）传进来的 img 是主循环复用的同一个
  // Mat，相机下一帧会覆盖它。不 clone 的话，pop() 里画图/解码用的就不是当时那张图。
  queue_.push({img.clone(), t, std::move(infer_request), std::move(input)});
}

// ---------------------------------------------------------------------------
// pop：跟踪线程调用。出队 → 等推理完 → 解码 → NMS
// ---------------------------------------------------------------------------
std::tuple<std::list<Armor>, std::chrono::steady_clock::time_point> MultiThreadDetector::pop()
{
  // 绑上 input 但不用它：目的是让缓冲区活到 wait() 结束之后
  //
  // 结构化绑定声明的变量作用域是整个函数体，所以 input 会一直活到 pop() 返回，
  // 自然覆盖了下面的 wait()。这就是修复 UAF 的全部机制——不需要任何显式操作。
  // (void) 只是告诉编译器「我知道它没用，别警告」。
  auto [img, t, infer_request, input] = queue_.pop();
  (void)input;
  // 阻塞直到推理完成。如果队列里是旧帧，这里会立刻返回（早就算完了）。
  infer_request.wait();

  // postprocess
  auto output_tensor = infer_request.get_output_tensor();
  auto output_shape = output_tensor.get_shape();
  // 按 (N, 22) 的 CV_32F 矩阵解释输出，不拷贝数据——直接指向 OpenVINO 的缓冲区。
  // 所以下面 postprocess 必须在这块内存失效前用完（infer_request 还活着，安全）。
  cv::Mat output(output_shape[1], output_shape[2], CV_32F, output_tensor.data());
  // 重新算一遍 scale。push() 里算过一次，但没存下来。
  // 重算的成本可以忽略（两次除法 + 一个 min），但严格说应该放进 Frame 里，
  // 否则哪天 push 的缩放逻辑和这里不一致就会静默出错。
  auto x_scale = static_cast<double>(640) / img.rows;
  auto y_scale = static_cast<double>(640) / img.cols;
  auto scale = std::min(x_scale, y_scale);
  // frame_count 传 0：所以即使在 debug 模式下，画面左上角也永远显示 [0]。
  // （单线程 YOLOV5::detect 会传真实帧号，这里没有）
  auto armors = yolo_.postprocess(scale, output, img, 0);  //暂不支持ROI

  // 注意这里返回的 t 是**原样透传**的，即 mt_standard 传给 push() 的那个图像时间戳。
  // 中间经历了「排队 + 推理」的延迟，但时间戳不变——这是对的，
  // 因为下游 Tracker 需要的是「这张图是什么时候拍的」，不是「什么时候算完的」。
  return {std::move(armors), t};
}

// ---------------------------------------------------------------------------
// debug_pop：和 pop 一样，但把原图也返回，供调试显示
//
// 唯一的实质差别是返回 img（而不是丢弃）。因为 img 在 Frame 里已经是 clone 过的，
// 所以可以直接拿去画图，不会和相机缓冲冲突。
// ---------------------------------------------------------------------------
std::tuple<cv::Mat, std::list<Armor>, std::chrono::steady_clock::time_point>
MultiThreadDetector::debug_pop()
{
  auto [img, t, infer_request, input] = queue_.pop();
  (void)input;
  infer_request.wait();

  // postprocess
  auto output_tensor = infer_request.get_output_tensor();
  auto output_shape = output_tensor.get_shape();
  cv::Mat output(output_shape[1], output_shape[2], CV_32F, output_tensor.data());
  auto x_scale = static_cast<double>(640) / img.rows;
  auto y_scale = static_cast<double>(640) / img.cols;
  auto scale = std::min(x_scale, y_scale);
  auto armors = yolo_.postprocess(scale, output, img, 0);  //暂不支持ROI

  return {img, std::move(armors), t};
}

}  // namespace multithread

}  // namespace auto_aim
