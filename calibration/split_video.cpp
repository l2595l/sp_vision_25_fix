// =============================================================================
// split_video.cpp —— 把录制文件切成片段（视频 + 四元数文本同步裁剪）
//
// 【背景：Recorder 录出来的是两个文件】
//   records/xxx.avi  —— 图像序列
//   records/xxx.txt  —— 每帧一行 "t w x y z"（时间戳 + 四元数）
//   要做离线回放调试时，经常只需要其中一段（比如某次打小陀螺的 3 秒），
//   这个工具就是把一段剪出来，且保证 avi 和 txt **行数一致**。
//
// 【参数】
//   input-path  : 不带扩展名的路径前缀（如 records/Big/2024-05-14_11-6-26）
//   output-path : 同样不带扩展名
//   -s / -e     : 起始/结束帧号（e ≤ 0 表示到结尾）
//
// ⚠️ 这里有一个 **off-by-one**：文本流的同步方式见下方 getline 处的注释。
//    剪出来的前几帧会与四元数错位一行，严格回放时会有 ~7ms 的相位偏移。
// =============================================================================

#include <fmt/format.h>

#include <chrono>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>

#include "tools/exiter.hpp"
#include "tools/img_tools.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

// 定义命令行参数
const std::string keys =
  "{help h usage ? |                        | 输出命令行参数说明 }"
  "{start-index s  |                        | 视频起始帧下标    }"
  "{end-index e    |                        | 视频结束帧下标    }"
  "{output-path p  | records/Big/2024-05-14_11-6-26     | avi和txt文件的路径}"
  "{@input-path    |                        | avi和txt文件的路径}";

int main(int argc, char * argv[])
{
  // 读取命令行参数
  cv::CommandLineParser cli(argc, argv, keys);
  if (cli.has("help")) {
    cli.printMessage();
    return 0;
  }
  auto input_path = cli.get<std::string>(0);
  auto output_path = cli.get<std::string>("output-path");
  auto start_index = cli.get<int>("start-index");
  std::cout << start_index << std::endl;
  auto end_index = cli.get<int>("end-index");

  // 初始化绘图器和退出器（Exiter 会捕获 Ctrl+C，让程序能干净退出）
  tools::Exiter exiter;

  // 构造视频和文本文件路径（约定：同名 .avi + .txt）
  auto video_path = fmt::format("{}.avi", input_path);
  auto text_path = fmt::format("{}.txt", input_path);
  cv::VideoCapture video(video_path);
  std::ifstream text(text_path);

  // 设置视频起始帧
  video.set(cv::CAP_PROP_POS_FRAMES, start_index);
  // 同步跳过文本的前 start_index 行
  // 【已修复】原来用 `text >> t >> w >> x >> y >> z` 逐项读：
  // 读完最后一个数后流停在该行换行符**之前**，于是后面第一次 getline 返回空串，
  // 从第 start_index 帧开始四元数整体错后一行（严格回放会差 ~7ms 的相位）。
  // 改成按行跳过，位置精确对齐；start_index==0 时天然不动文件指针。
  {
    std::string skipped;
    for (int i = 0; i < start_index; i++) std::getline(text, skipped);
  }
  // 获取原始视频的参数（输出文件必须保持完全一致，否则回放对不上）
  int frameWidth = video.get(cv::CAP_PROP_FRAME_WIDTH);
  int frameHeight = video.get(cv::CAP_PROP_FRAME_HEIGHT);
  double fps = video.get(cv::CAP_PROP_FPS);
  int fourcc = static_cast<int>(video.get(cv::CAP_PROP_FOURCC));

  // 创建输出文件
  auto outvideo_path = fmt::format("{}.avi", output_path);
  auto outtext_path = fmt::format("{}.txt", output_path);
  cv::VideoWriter outvideo(outvideo_path, fourcc, fps, cv::Size(frameWidth, frameHeight));
  std::ofstream outtext(outtext_path);

  std::string line;
  cv::Mat img;

  // 循环处理视频帧
  for (int frame_count = start_index; !exiter.exit(); frame_count++) {
    if (end_index > 0 && frame_count > end_index) break;

    video.read(img);
    if (img.empty()) break;   // 视频读完，正常结束

    outvideo.write(img);

    // 一行文本对应一帧（注意上面的 off-by-one）
    getline(text, line);
    outtext << line << std::endl;

    // 预览（缩小到 0.8 倍）
    cv::resize(img, img, cv::Size(img.size().width * 0.8, img.size().height * 0.8));
    cv::imshow("result", img);

    int key = cv::waitKey(1);
    if (key == 'q') break;
  }
  cv::destroyAllWindows();
  text.close();  // 关闭文件
  outtext.close();

  return 0;
}
