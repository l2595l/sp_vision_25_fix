// ============================================================================
// yolo11_buff.cpp —— 能量机关检测实现
//
// 两个函数，实现质量差别很大：
//   get_onecandidatebox()     ✅ 完整正确，主链路在用
//   get_multicandidateboxes() ❌ 三处错误叠加，实际推理的是空张量
//
// 所以读这个文件时，建议只把 get_onecandidatebox 当作「真实实现」，
// 另一个当成「没写完/没验证」的版本。
//
// 三处错误的细节，都在 get_multicandidateboxes 里标了出来。
// ============================================================================

#include "yolo11_buff.hpp"

// 两个阈值都是**文件级常量**，不读配置。
//   0.7：置信度门槛，和自瞄那边的 score_threshold_ 同值
//   0.4：NMS 的 IoU 阈值。比自瞄的 0.3 宽，因为符是单个大目标，
//        相邻扇叶框重叠是正常现象，不必那么严格
const double ConfidenceThreshold = 0.7f;
const double IouThreshold = 0.4f;
namespace auto_buff
{
YOLO11_BUFF::YOLO11_BUFF(const std::string & config)
{
  auto yaml = YAML::LoadFile(config);
  // 注意键名是 "model"，不是 "buff_model" 或 "yolo11_buff_model"。
  // 自瞄那边用的是 yolov5_model_path / yolov8_model_path / yolo11_model_path 这种
  // 「按名字拼」的写法，这里就直接叫 model，风格不统一。
  std::string model_path = yaml["model"].as<std::string>();
  model = core.read_model(model_path);
  // printInputAndOutputsInfo(*model);  // 打印模型信息
  /// 载入并编译模型
  // ★ 设备**硬编码 "CPU"**，不读 yaml 的 device。
  //   好处是打符永远不会因为「配了 GPU 但机器没 Intel 核显」而崩；
  //   坏处是没法用 GPU 加速，而且和自瞄那边的设备配置不一致（会在 CPU 上抢核）。
  //   打符只占几秒钟，用 CPU 是合理取舍。
  compiled_model = core.compile_model(model, "CPU");
  /// 创建推理请求
  // 注意这里**只创建一次**（比 yolo11.cpp 的原始写法好），
  // 后续每帧复用。
  infer_request = compiled_model.create_infer_request();
  // 获取模型输入节点
  // 关键：拿到的张量和 request **共享同一块内存**，所以后面
  // fill_tensor_data_image 只要往 input_tensor.data() 里写，
  // request 就自动看到了新数据，不需要再 set_input_tensor。
  input_tensor = infer_request.get_input_tensor();
  // 形状改成 {1, 3, 640, 640} —— NCHW，**通道在前**。
  // 这和 get_multicandidateboxes 里手工构造的 NHWC 张量是矛盾的（见那里的说明）。
  input_tensor.set_shape({1, 3, 640, 640});
}

// ---------------------------------------------------------------------------
// get_multicandidateboxes：多候选（小符用）
//
// 【原本有三处叠加错误，现已全部修复】
//   ① 局部 ov::Tensor 遮蔽成员、且从未 set_input_tensor → 实际推理的是空张量
//   ② 缩放因子用了 scale 而非 1/scale → 框全挤到画面左上角
//   ③ 关键点切分行区间写成 rowRange(NUM_POINTS, 15)，起点终点都错
//   现在改为复用 get_onecandidatebox 的预处理函数（fill_tensor_data_image），
//   并修正了行区间与缩放因子。
//
// 但要注意：**这条路径仍未上机验证过**。主链路（Buff_Detector::detect，大符）
// 走的是 get_onecandidatebox，只有 detect_24（小符多候选）会调这里。
// 若小符打不好，先确认这里的行为，再去调参数。
// ---------------------------------------------------------------------------
std::vector<YOLO11_BUFF::Object> YOLO11_BUFF::get_multicandidateboxes(cv::Mat & image)
{
  const int64 start = cv::getTickCount();  // 设置模型输入

  /// 预处理

  if (image.empty()) {
    tools::logger()->warn("Empty img!, camera drop!");
    return std::vector<YOLO11_BUFF::Object> ();
  }

  // 【已修复】改用和 get_onecandidatebox 完全相同的预处理：
  // fill_tensor_data_image 内部完成 resize + 归一化 + BGR→RGB + HWC→CHW，
  // 并把数据直接写进**成员** input_tensor（与 infer_request 共享），
  // 返回值是 1/scale（把 640 坐标还原到原图的放大倍数）。
  //
  // 原来的手工预处理有三个问题（现已删除）：
  //   ① 局部 ov::Tensor 遮蔽成员，且从未 set_input_tensor → 推理的是空张量
  //   ② 缩放因子用了 scale 而不是 1/scale → 框全挤到左上角
  //   ③ 只做了 resize，没做 BGR→RGB、归一化、HWC→CHW → 数据布局与模型不符
  const double factor = fill_tensor_data_image(input_tensor, image);

  /// 执行推理计算
  infer_request.infer();

  /// 处理推理计算结果
  const ov::Tensor output = infer_request.get_output_tensor();  // 获得推理结果
  const ov::Shape output_shape = output.get_shape();
  const float * output_buffer = output.data<const float>();
  const int out_rows = output_shape[1];  // 获得"output"节点的rows 15
  const int out_cols = output_shape[2];  // 获得"output"节点的cols 8400
  const cv::Mat det_output(
    out_rows, out_cols, CV_32F, (float *)output_buffer);  // output_buff类型转换
  std::vector<cv::Rect> boxes;                            // 目标框
  std::vector<float> confidences;                         // 置信度
  std::vector<std::vector<float>> objects_keypoints;      // 关键点
  // 输出格式是 [4+1+2N, 8400]，每列一个框，前面 4 行是 [cx, cy, ow, oh]，
  // 第 4 行是 score，之后是 N 个关键点的 (x, y)。
  // 本项目 N = NUM_POINTS = 6 → 行数应为 17。
  // （原注释写 "15 = 4 + 1 + NUM_POINTS*2"，那是 5 点模型的算术，已过时；
  //   正因为按 15 去切，才导致了【错误 3】——现在按 5..5+2N 切，与 N 无关。）
  for (int i = 0; i < det_output.cols; ++i) {
    const float score = det_output.at<float>(4, i);
    // 如果置信度满足条件则放进vector
    if (score > ConfidenceThreshold) {
      // 获取目标框
      const float cx = det_output.at<float>(0, i);
      const float cy = det_output.at<float>(1, i);
      const float ow = det_output.at<float>(2, i);
      const float oh = det_output.at<float>(3, i);
      cv::Rect box;
      box.x = static_cast<int>((cx - 0.5 * ow) * factor);
      box.y = static_cast<int>((cy - 0.5 * oh) * factor);
      box.width = static_cast<int>(ow * factor);
      box.height = static_cast<int>(oh * factor);
      boxes.push_back(box);

      // 获取置信度
      confidences.push_back(score);

      // 获取关键点
      std::vector<float> keypoints;
      // 【已修复】行布局是 [0..3]=xywh, [4]=score, [5..5+2N)=关键点，
      // 所以起点是 5、长度是 NUM_POINTS*2。原来是 rowRange(NUM_POINTS, 15)：
      // 从第 6 行开始、只取 9 个值，既错位又越界。
      cv::Mat kpts = det_output.col(i).rowRange(5, 5 + NUM_POINTS * 2);
      for (int j = 0; j < NUM_POINTS; ++j) {
        // 现在 kpts 有 2N 行，j*2+1 最大 11，不再越界（原来只有 9 行，会读到相邻数据）
        const float x = kpts.at<float>(j * 2 + 0, 0) * factor;
        const float y = kpts.at<float>(j * 2 + 1, 0) * factor;
        // const float s = kpts.at<float>(j * 3 + 2, 0);
        keypoints.push_back(x);
        keypoints.push_back(y);
        // keypoints.push_back(s);
      }
      objects_keypoints.push_back(keypoints);
    }
  }

  /// NMS,消除具有较低置信度的冗余重叠框,用于处理多个框的情况
  std::vector<int> indexes;
  cv::dnn::NMSBoxes(boxes, confidences, ConfidenceThreshold, IouThreshold, indexes);

  std::vector<Object> object_result;  // 最终得到的object
  for (size_t i = 0; i < indexes.size(); ++i) {
    Object obj;
    const int index = indexes[i];
    obj.rect = boxes[index];
    obj.prob = confidences[index];

    const std::vector<float> & keypoint = objects_keypoints[index];
    for (int i = 0; i < NUM_POINTS; ++i) {
      const float x_coord = keypoint[i * 2];
      const float y_coord = keypoint[i * 2 + 1];
      obj.kpt.push_back(cv::Point2f(x_coord, y_coord));
    }
    object_result.push_back(obj);

    /// 绘制关键点和连线
    // ⚠️ 下面这些绘制是**无条件执行**的（没有 debug 开关），
    //    而且直接画在传入的 image 上（修改了调用方的图）。
    //    每帧一次 rectangle + putText + 6 次 circle，在 Jetson 上不算便宜。
    //    正式跑打符时，这些绘制是纯粹的浪费——而且会让 Buff_Detector 里
    //    后续的 handle_img 二值化看到「画上去的白框和蓝点」。
    //    （打符的二值化阈值是 100，白框是 255，会被当成亮区！）
    cv::rectangle(image, obj.rect, cv::Scalar(255, 255, 255), 1, 8);            // 绘制矩形框
    const std::string label = "buff:" + std::to_string(obj.prob).substr(0, 4);  // 绘制标签
    const cv::Size textSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, nullptr);
    const cv::Rect textBox(
      obj.rect.tl().x, obj.rect.tl().y - 15, textSize.width, textSize.height + 5);
    cv::rectangle(image, textBox, cv::Scalar(0, 255, 255), cv::FILLED);
    cv::putText(
      image, label, cv::Point(obj.rect.tl().x, obj.rect.tl().y - 5), cv::FONT_HERSHEY_SIMPLEX, 0.5,
      cv::Scalar(0, 0, 0));
    const int radius = 2;  // 绘制关键点
    // ⚠️ 这个变量从未被使用（和 get_onecandidatebox 里那一处一样）。
    const cv::Size & shape = image.size();
    for (int i = 0; i < NUM_POINTS; ++i)
      cv::circle(image, obj.kpt[i], radius, cv::Scalar(255, 0, 0), -1, cv::LINE_AA);
  }
  /// 计算FPS
  // 注意这个「FPS」包含预处理 + 推理 + 后处理 + 绘制，不是纯推理速度。
  // 而且它是**瞬时值**（单帧耗时取倒数），抖动很大，不能当性能指标看。
  const float t = (cv::getTickCount() - start) / static_cast<float>(cv::getTickFrequency());
  cv::putText(
    image, cv::format("FPS: %.2f", 1.0 / t), cv::Point(20, 40), cv::FONT_HERSHEY_PLAIN, 2.0,
    cv::Scalar(255, 0, 0), 2, 8);

  // #ifdef SAVE
  //         save("save", image);
  // #endif
  return object_result;
}

// ---------------------------------------------------------------------------
// get_onecandidatebox：单候选（大符用，**主链路走这里**）
//
// 流程是干净的：
//   1) fill_tensor_data_image 做完整预处理（resize + 归一化 + BGR→RGB + HWC→CHW）
//      并返回 1/scale
//   2) infer
//   3) 在 8400 列里扫一遍，取置信度最高的那一列（不做 NMS）
//   4) 还原坐标、取关键点
//
// 为什么可以不做 NMS：大符同一时刻只有 1 片亮，正常情况下只有一个框。
// 直接取 argmax 比 NMS 简单，而且不会因为两个重叠框而误删。
// 代价是：如果模型误检了别的东西（反光、屏幕），argmax 可能选中它。
// ---------------------------------------------------------------------------
std::vector<YOLO11_BUFF::Object> YOLO11_BUFF::get_onecandidatebox(cv::Mat & image)
{
  const int64 start = cv::getTickCount();  // 设置模型输入

  /// 预处理
  // ★ 这行的返回值是 **1/scale**（放大倍数），用它把 640 坐标还原到原图。
  //   命名叫 factor 很含糊，看注释「return 缩放因子」会以为是 scale。
  const float factor = fill_tensor_data_image(input_tensor, image);  // 填充图片到合适的input size

  /// 执行推理计算

  // 注意这里**没有** set_input_tensor —— 因为 fill_tensor_data_image 直接写了
  // 成员 input_tensor 的内存，而它和 request 共享同一块数据。
  infer_request.infer();

  /// 处理推理计算结果  output 输出格式是[17,8400], 每列代表一个框(即最多有8400个框), 前面4行分别是[cx, cy, ow, oh], 中间score, 最后6*2关键点

  const ov::Tensor output = infer_request.get_output_tensor();  // 获得推理结果
  const ov::Shape output_shape = output.get_shape();
  const float * output_buffer = output.data<const float>();
  const int out_rows = output_shape[1];  // 获得"output"节点的rows 17
  const int out_cols = output_shape[2];  // 获得"output"节点的cols 8400
  // 注意这里用 (float*) 强转掉 const，构造了一个**只读视图**。
  // cv::Mat 不会拷贝数据，所以 det_output 指向的是 OpenVINO 的输出缓冲区。
  const cv::Mat det_output(
    out_rows, out_cols, CV_32F, (float *)output_buffer);  // output_buff类型转换

  /// 寻找置信度最大的框

  int best_index = -1;
  float max_confidence = 0.0f;
  // 8400 列扫一遍。这就是「不做 NMS 的代价」：没有排序，只能全扫。
  // 不过只是 8400 次比较，比 NMS 便宜得多。
  for (int i = 0; i < det_output.cols; ++i) {
    const float confidence = det_output.at<float>(4, i);
    if (confidence > max_confidence) {
      max_confidence = confidence;
      best_index = i;
    }
  }
  std::vector<Object> object_result;  // 最终得到的object
  if (max_confidence > ConfidenceThreshold) {
    Object obj;
    // 获取目标框
    const float cx = det_output.at<float>(0, best_index);
    const float cy = det_output.at<float>(1, best_index);
    const float ow = det_output.at<float>(2, best_index);
    const float oh = det_output.at<float>(3, best_index);
    obj.rect.x = static_cast<int>((cx - 0.5 * ow) * factor);
    obj.rect.y = static_cast<int>((cy - 0.5 * oh) * factor);
    obj.rect.width = static_cast<int>(ow * factor);
    obj.rect.height = static_cast<int>(oh * factor);
    // 获取置信度
    obj.prob = max_confidence;
    // 获取关键点
    // ★ 这里的 rowRange 是**正确**的：从第 5 行（score 之后）取 12 行。
    //   对比 get_multicandidateboxes 里的 rowRange(NUM_POINTS, 15) —— 那处错了。
    cv::Mat kpts = det_output.col(best_index).rowRange(5, 5 + NUM_POINTS * 2);
    for (int i = 0; i < NUM_POINTS; ++i) {
      const float x = kpts.at<float>(i * 2 + 0, 0) * factor;
      const float y = kpts.at<float>(i * 2 + 1, 0) * factor;
      obj.kpt.push_back(cv::Point2f(x, y));
    }
    object_result.push_back(obj);

    /// 0.3-0.7 save
    // ⚠️ 每帧置信度 < 0.7 就存一张 jpg 到 ../result/。
    //    打符时置信度经常在 0.5~0.7 之间（远距离、扇叶部分遮挡），
    //    所以这条会以接近帧率的速度写盘 —— 既是 IO 负担，也会写满硬盘。
    //    调试收集难例时可以开着跑一会儿，正式比赛必须注释掉。
    if (max_confidence < 0.7) save(std::to_string(start), image);

    /// 绘制关键点和连线
    // 同样是无条件绘制，且画在传入的 image 上。这里的颜色是 (255,255,0)
    // （青色），而多候选版是 (255,0,0)（蓝色）——两处不一致，纯属顺手写的。
    cv::rectangle(image, obj.rect, cv::Scalar(255, 255, 255), 1, 8);                  // 绘制矩形框
    const std::string label = "buff:" + std::to_string(max_confidence).substr(0, 4);  // 绘制标签
    const cv::Size textSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, nullptr);
    const cv::Rect textBox(
      obj.rect.tl().x, obj.rect.tl().y - 15, textSize.width, textSize.height + 5);
    cv::rectangle(image, textBox, cv::Scalar(0, 255, 255), cv::FILLED);
    cv::putText(
      image, label, cv::Point(obj.rect.tl().x, obj.rect.tl().y - 5), cv::FONT_HERSHEY_SIMPLEX, 0.5,
      cv::Scalar(0, 0, 0));
    const int radius = 2;  // 绘制关键点
    // 死变量（和多候选版那一处一样）
    const cv::Size & shape = image.size();
    for (int i = 0; i < NUM_POINTS; ++i) {
      cv::circle(image, obj.kpt[i], radius, cv::Scalar(255, 255, 0), -1, cv::LINE_AA);
      // 每个关键点旁边标序号 1~6 —— 对应 OBJECT_POINTS 的语义：
      // 1=上 2=右 3=下 4=左 5=中心 6=内侧。
      // 检查检测器是否正常，看这个编号的顺序最直观。
      cv::putText(
        image, std::to_string(i + 1), obj.kpt[i] + cv::Point2f(5, -5), cv::FONT_HERSHEY_SIMPLEX,
        0.5, cv::Scalar(255, 255, 0), 1, cv::LINE_AA);
    }
  }

  /// 计算FPS
  const float t = (cv::getTickCount() - start) / static_cast<float>(cv::getTickFrequency());
  cv::putText(
    image, cv::format("FPS: %.2f", 1.0 / t), cv::Point(20, 40), cv::FONT_HERSHEY_PLAIN, 2.0,
    cv::Scalar(255, 0, 0), 2, 8);
  return object_result;
}

// ---------------------------------------------------------------------------
// convert：类型转换 + 归一化 + 通道交换
//
// 三个步骤按顺序做，且后两步可选。注意它**原地操作** output 且最后一步
// cvtColor(output, output) 是原地换通道——cv::cvtColor 支持原地吗？
// 对于 BGR2RGB 这种同尺寸换通道，它内部会处理（先拷贝到临时再写回），
// 所以能工作，但会多一次分配。
// ---------------------------------------------------------------------------
void YOLO11_BUFF::convert(
  const cv::Mat & input, cv::Mat & output, const bool normalize, const bool BGR2RGB) const
{
  input.convertTo(output, CV_32F);
  if (normalize) output = output / 255.0;  // 归一化到[0, 1]
  if (BGR2RGB) cv::cvtColor(output, output, cv::COLOR_BGR2RGB);
}

// ---------------------------------------------------------------------------
// fill_tensor_data_image：打符版的预处理（手写，不用 PrePostProcessor）
//
// 和自瞄那边用 OpenVINO 的 PrePostProcessor 自动预处理不同，这里全部手写：
//   1) 等比缩放（letterbox，贴左上角）
//   2) 归一化 + BGR→RGB
//   3) HWC → CHW 三重循环搬运
//
// 为什么自瞄那边用自动、这边用手的：这段代码是从
// OPENVINO 的 hello_classification 示例搬来的（见 hpp 里 printInputAndOutputsInfo
// 的出处注释），整套是示例风格。手写的好处是每一步都看得见，坏处是慢
// （第 269~276 行的三重循环是纯标量搬运，没有向量化）。
//
// 「先缩小再换通道 / 先换通道再放大」这个分支：注释说这是为了稍微提速，
// 因为 cvtColor 在缩小后的图上做，像素少、cache 友好。影响很小。
// ---------------------------------------------------------------------------
float YOLO11_BUFF::fill_tensor_data_image(ov::Tensor & input_tensor, const cv::Mat & input_image) const
{
  /// letterbox变换: 不改变宽高比(aspect ratio), 将input_image缩放并放置到blob_image左上角
  const ov::Shape tensor_shape = input_tensor.get_shape();
  const size_t num_channels = tensor_shape[1];
  const size_t height = tensor_shape[2];
  const size_t width = tensor_shape[3];
  // 缩放因子
  // 取两个方向的较小值，保证整幅图都能塞进 height×width 且不变形。
  const float scale = std::min(height / float(input_image.rows), width / float(input_image.cols));
  // 2×3 仿射矩阵：只有缩放，没有平移。所以图像落在左上角，
  // 空白部分由 warpAffine 默认的 BORDER_CONSTANT（黑色）填充。
  // 这意味着坐标还原**不需要减 padding 偏移**，乘 1/scale 就够了。
  const cv::Matx23f matrix{
    scale, 0.0, 0.0, 0.0, scale, 0.0,
  };
  cv::Mat blob_image;
  // 下面根据scale范围进行数据转换, 这只是为了提高一点速度(主要是提高了交换通道的速度)
  // 如果不在意这点速度提升的可以固定一种做法(两个if分支随便一个都可以)
  if (scale < 1.0f) {
    // 要缩小, 那么先缩小再交换通道
    // 注意 warpAffine 输出固定为 cv::Size(width, height)，所以缩放到
    // 左上角 + 黑边，正好是 letterbox。
    cv::warpAffine(input_image, blob_image, matrix, cv::Size(width, height));
    convert(blob_image, blob_image, true, true);
  } else {
    // 要放大, 那么先交换通道再放大
    convert(input_image, blob_image, true, true);
    cv::warpAffine(blob_image, blob_image, matrix, cv::Size(width, height));
  }

  /// 将图像数据填入input_tensor
  float * const input_tensor_data = input_tensor.data<float>();
  // 原有图片数据为 HWC格式，模型输入节点要求的为 CHW 格式
  //
  // ⚠️ 这是纯标量三重循环：640×640×3 = 122 万次赋值。
  //    在 Jetson 上大约 2~4ms —— 比推理本身还贵。
  //    OpenCV 的 split + memcpy、或者直接 cv::dnn::blobFromImage 都能快好几倍。
  //    打符只在几秒内跑，所以作者没优化；但这是这条链路最大的性能点。
  for (size_t c = 0; c < num_channels; c++) {
    for (size_t h = 0; h < height; h++) {
      for (size_t w = 0; w < width; w++) {
        input_tensor_data[c * width * height + h * width + w] =
          blob_image.at<cv::Vec<float, 3>>(h, w)[c];
      }
    }
  }
  // 返回 **1/scale**：调用方拿它把 640 坐标还原成原图坐标。
  // 命名是「缩放因子」但实际上返回的是「放大因子」，容易误用
  // ——get_multicandidateboxes 就误用成了 scale。
  return 1 / scale;
}

// 调试工具：打印模型的输入输出形状
// 调用点在构造函数里被注释掉了。换模型时第一件事就该打开它，
// 确认输出是 [1,17,8400] 还是 [1,15,8400]——这决定了关键点切分的位置。
void YOLO11_BUFF::printInputAndOutputsInfo(const ov::Model & network)
{
  std::cout << "model name: " << network.get_friendly_name() << std::endl;

  const std::vector<ov::Output<const ov::Node>> inputs = network.inputs();
  for (const ov::Output<const ov::Node> & input : inputs) {
    std::cout << "    inputs" << std::endl;

    const std::string name = input.get_names().empty() ? "NONE" : input.get_any_name();
    std::cout << "        input name: " << name << std::endl;

    const ov::element::Type type = input.get_element_type();
    std::cout << "        input type: " << type << std::endl;

    const ov::Shape shape = input.get_shape();
    std::cout << "        input shape: " << shape << std::endl;
  }

  const std::vector<ov::Output<const ov::Node>> outputs = network.outputs();
  for (const ov::Output<const ov::Node> & output : outputs) {
    std::cout << "    outputs" << std::endl;

    const std::string name = output.get_names().empty() ? "NONE" : output.get_any_name();
    std::cout << "        output name: " << name << std::endl;

    const ov::element::Type type = output.get_element_type();
    std::cout << "        output type: " << type << std::endl;

    const ov::Shape shape = output.get_shape();
    std::cout << "        output shape: " << shape << std::endl;
  }
}

// 存图到 ../result/<programName>.jpg
// programName 传的是 cv::getTickCount() 的字符串，所以文件名是递增的数字。
// 注意目录是相对**工作目录**的，而程序要求从仓库根目录运行，
// 所以实际会写到仓库**上一级**的 result/ 目录里——不在工程内，容易被忽略。
void YOLO11_BUFF::save(const std::string & programName, const cv::Mat & image)
{
  const std::filesystem::path saveDir = "../result/";
  if (!std::filesystem::exists(saveDir)) {
    std::filesystem::create_directories(saveDir);
  }
  const std::filesystem::path savePath = saveDir / (programName + ".jpg");
  cv::imwrite(savePath.string(), image);
}
}  // namespace auto_buff
