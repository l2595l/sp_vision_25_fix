// =============================================================================
// recorder.cpp —— 录制图像 + 四元数（离线调试的数据来源）
//
// 【产出两个文件】records/<时间戳>.avi 和 .txt
//   .avi : MJPG 编码的逐帧图像
//   .txt : 每行 "t w x y z"，t 是相对录制开始的秒数
//   这两个文件就是 auto_aim_test / auto_buff_test / split_video 的输入。
//
// 【设计：录制线程 + 保存线程】
//   record() 在主循环里被调用，只做"限帧率 + 入队"，绝不阻塞；
//   真正的磁盘写入在 saving_thread_ 里异步做。
//   队列深度 1（queue_(1)）——**磁盘慢的时候直接丢帧**，保证主循环不被拖慢。
//   这个取舍是对的：录制是辅助功能，不能影响实时性。
//
// 【限帧率】
//   record() 用 since_last < 1/fps 直接 return，所以即使主循环 130fps，
//   录制出来也是固定 fps（通常 100 或 120），文件更小、回放更平滑。
//   ⚠️ 注意判断依据是"这一帧的时间戳"，不是"当前时刻"，所以回放录像时
//      （时间戳是录制时的）限帧逻辑同样生效，行为一致。
//
// 【退出时的空帧技巧】
//   析构时先 push 一个空 img，让 save_to_file 里阻塞的 pop 立刻返回；
//   但注意 stop_thread_ 已经是 true，循环条件会先判断——所以这个空帧其实是
//   为了"唤醒"而不是"被处理"，属于双保险。如果 saving_thread_ 正好卡在
//   video_writer_.write()（磁盘慢），join 仍会等它写完。
// =============================================================================

#include "recorder.hpp"

#include <fmt/chrono.h>

#include <filesystem>
#include <string>

#include "math_tools.hpp"
#include "tools/logger.hpp"

namespace tools
{
// 构造：只用时间戳生成文件名，**此时不创建文件**（第一次 record 才 init）
// 这样即使整个程序没录到一帧，也不会留下 0 字节的 avi
Recorder::Recorder(double fps) : init_(false), fps_(fps), queue_(1), stop_thread_(false)
{
  start_time_ = std::chrono::steady_clock::now();
  last_time_ = start_time_;

  auto folder_path = "records";
  auto file_name = fmt::format("{:%Y-%m-%d_%H-%M-%S}", std::chrono::system_clock::now());
  text_path_ = fmt::format("{}/{}.txt", folder_path, file_name);
  video_path_ = fmt::format("{}/{}.avi", folder_path, file_name);

  // ⚠️ create_directory 在目录已存在时返回 false（不报错），所以多次运行是安全的；
  //    但如果 records 路径被一个同名**文件**占着，这里会失败且不打印任何东西。
  std::filesystem::create_directory(folder_path);
}

Recorder::~Recorder()
{
  stop_thread_ = true;
  // 退出时给队列中额外推入一个空帧，避免pop一直等待
  queue_.push({cv::Mat::zeros(0, 0, 0), {0, 0, 0, 0}, std::chrono::steady_clock::now()});
  if (saving_thread_.joinable()) saving_thread_.join();  // 等待视频保存线程结束

  // 从没录到帧的话，两个 writer 都没打开，直接返回
  if (!init_) return;
  text_writer_.close();
  video_writer_.release();
}

// 保存线程：从队列取帧 → 写视频 → 写一行四元数
// 注意这里不检查视频写入是否成功（磁盘满 / 编码器不支持时静默失败）
void Recorder::save_to_file()
{
  while (!stop_thread_) {
    FrameData frame;
    queue_.pop(frame);  // 从队列中取出帧数据
    if (frame.img.empty()) {
      tools::logger()->debug("Recorder received empty img. Skip this frame.");
      continue;
    }
    // 写入视频文件
    video_writer_.write(frame.img);

    // 写入文本文件（输出顺序为wxyz）
    // t 是"相对录制开始"的秒数——回放时要用它还原时间轴，所以精度直接决定回放的真实性
    Eigen::Vector4d xyzw = frame.q.coeffs();
    auto since_begin = tools::delta_time(frame.timestamp, start_time_);
    text_writer_ << fmt::format(
      "{} {} {} {} {}\n", since_begin, xyzw[3], xyzw[0], xyzw[1], xyzw[2]);
  }
}

// 主循环调用。三个快速返回：空图、未到下一帧时间、队列满（内部丢帧）
void Recorder::record(
  const cv::Mat & img, const Eigen::Quaterniond & q,
  const std::chrono::steady_clock::time_point & timestamp)
{
  if (img.empty()) return;
  if (!init_) init(img);   // 用第一帧的尺寸创建 VideoWriter

  // 限帧率：注意这里用"这一帧的时间戳"而非 now()，所以回放时行为一致
  auto since_last = tools::delta_time(timestamp, last_time_);
  if (since_last < 1.0 / fps_) return;

  last_time_ = timestamp;
  queue_.push({img, q, timestamp});   // 深度 1：磁盘慢就丢，不阻塞主循环
}

// 第一次录制时初始化：建文本文件 + 建 VideoWriter + 起保存线程
void Recorder::init(const cv::Mat & img)
{
  text_writer_.open(text_path_);
  auto fourcc = cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
  video_writer_ = cv::VideoWriter(video_path_, fourcc, fps_, img.size());
  saving_thread_ = std::thread(&Recorder::save_to_file, this);  // 启动保存线程
  init_ = true;
}

}  // namespace tools
