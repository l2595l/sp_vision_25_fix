// =============================================================================
// classifier.cpp —— 9 分类的数字识别（传统法用，输入是装甲板图案小图）
// =============================================================================
// 【两个函数几乎一样】
//   classify()   用 cv::dnn 跑 ONNX
//   ovclassify() 用 OpenVINO 跑同一个 ONNX
//   除了推理 API 不同，前后处理完全一致。留两份应该是为了对比速度，
//   实际只会用一个（detector.cpp 里调用的是前者）。
//
// 【共同的假设（改模型时必须同步改）】
//   1. 输入固定 32×32 单通道灰度，等比缩放 + 左上角贴边 + 黑边填充
//   2. 输出 9 类，顺序必须与 ArmorName 枚举一致：
//      one=0, two=1, three=2, four=3, five=4, sentry=5, outpost=6, base=7, not_armor=8
//      最后是直接 static_cast<ArmorName>(label_id) 强转的，顺序错了不会报错，
//      只会把"3 号步兵"认成"4 号"。
// =============================================================================

#include "classifier.hpp"

#include <yaml-cpp/yaml.h>

namespace auto_aim
{
// 构造：读配置里的模型路径，然后**同时**加载两份
// 注意 "AUTO" 这个设备字符串，意思是让 OpenVINO 自己挑（有 GPU 用 GPU，没有就用 CPU）
Classifier::Classifier(const std::string & config_path)
{
  auto yaml = YAML::LoadFile(config_path);
  auto model = yaml["classify_model"].as<std::string>();
  net_ = cv::dnn::readNetFromONNX(model);  // 第一份：OpenCV dnn
  auto ovmodel = core_.read_model(model);  // 第二份：OpenVINO
  compiled_model_ = core_.compile_model(
    ovmodel, "AUTO", ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
}

// ---- OpenCV dnn 版本 ---------------------------------------------------------
void Classifier::classify(Armor & armor)
{
  // 没有图案就直接判为"不是装甲板"（传统法里图案可能因为裁切失败而为空）
  if (armor.pattern.empty()) {
    armor.name = ArmorName::not_armor;
    return;
  }

  cv::Mat gray;
  cv::cvtColor(armor.pattern, gray, cv::COLOR_BGR2GRAY);  // 模型只吃灰度

  // 等比缩放到 32×32 以内，左上角对齐，剩余部分保持黑色——和训练时的预处理必须一致
  auto input = cv::Mat(32, 32, CV_8UC1, cv::Scalar(0));
  auto x_scale = static_cast<double>(32) / gray.cols;
  auto y_scale = static_cast<double>(32) / gray.rows;
  auto scale = std::min(x_scale, y_scale);
  auto h = static_cast<int>(gray.rows * scale);
  auto w = static_cast<int>(gray.cols * scale);

  // 极端情况下（图案只有 1 像素宽）会缩成 0，直接放弃
  if (h == 0 || w == 0) {
    armor.name = ArmorName::not_armor;
    return;
  }
  auto roi = cv::Rect(0, 0, w, h);
  cv::resize(gray, input(roi), {w, h});

  // blobFromImage 顺便做了 1/255 归一化和维度重排（HWC → NCHW），得到 1×1×32×32 的 blob
  auto blob = cv::dnn::blobFromImage(input, 1.0 / 255.0, cv::Size(), cv::Scalar());

  net_.setInput(blob);
  cv::Mat outputs = net_.forward();  // 形状 1×9

  // ---- 手写 softmax ----
  // 先减最大值再取 exp，是为了防止 exp 溢出（否则大数会变成 inf）
  float max = *std::max_element(outputs.begin<float>(), outputs.end<float>());
  cv::exp(outputs - max, outputs);  // 原地运算，outputs 被覆盖
  float sum = cv::sum(outputs)[0];
  outputs /= sum;  // 归一化成概率

  // 取概率最大的那一类
  double confidence;
  cv::Point label_point;
  cv::minMaxLoc(outputs.reshape(1, 1), nullptr, &confidence, nullptr, &label_point);
  int label_id = label_point.x;

  armor.confidence = confidence;
  armor.name = static_cast<ArmorName>(label_id);  // 【隐含契约】类别顺序 = ArmorName 枚举顺序
}

// ---- OpenVINO 版本（逻辑与上面逐行对应，只是换了推理 API）--------------------
void Classifier::ovclassify(Armor & armor)
{
  if (armor.pattern.empty()) {
    armor.name = ArmorName::not_armor;
    return;
  }

  cv::Mat gray;
  cv::cvtColor(armor.pattern, gray, cv::COLOR_BGR2GRAY);

  // Resize image to 32x32
  auto input = cv::Mat(32, 32, CV_8UC1, cv::Scalar(0));
  auto x_scale = static_cast<double>(32) / gray.cols;
  auto y_scale = static_cast<double>(32) / gray.rows;
  auto scale = std::min(x_scale, y_scale);
  auto h = static_cast<int>(gray.rows * scale);
  auto w = static_cast<int>(gray.cols * scale);

  if (h == 0 || w == 0) {
    armor.name = ArmorName::not_armor;
    return;
  }

  auto roi = cv::Rect(0, 0, w, h);
  cv::resize(gray, input(roi), {w, h});
  // Normalize the input image to [0, 1] range
  // OpenVINO 不做归一化，所以要手动转成 float 并除以 255
  input.convertTo(input, CV_32F, 1.0 / 255.0);

  ov::Tensor input_tensor(ov::element::f32, {1, 1, 32, 32}, input.data);

  // 【性能】这里每调用一次就新建一个 InferRequest。
  // 分类器调用频率低（只在传统法里用），影响不大，但和 yolo11 是同一个毛病。
  ov::InferRequest infer_request = compiled_model_.create_infer_request();
  infer_request.set_input_tensor(input_tensor);
  infer_request.infer();

  auto output_tensor = infer_request.get_output_tensor();
  auto output_shape = output_tensor.get_shape();
  // 注意这里 "9" 是硬编码的类别数，换模型（比如加了 Bb 平衡兵种）要改
  cv::Mat outputs(1, 9, CV_32F, output_tensor.data());

  // Softmax
  float max = *std::max_element(outputs.begin<float>(), outputs.end<float>());
  cv::exp(outputs - max, outputs);
  float sum = cv::sum(outputs)[0];
  outputs /= sum;

  double confidence;
  cv::Point label_point;
  cv::minMaxLoc(outputs.reshape(1, 1), nullptr, &confidence, nullptr, &label_point);
  int label_id = label_point.x;

  armor.confidence = confidence;
  armor.name = static_cast<ArmorName>(label_id);
}

}  // namespace auto_aim
