// ============================================================================
// hikrobot.cpp —— 海康工业相机驱动
//
// 这个文件是整条视觉链路的最前端，也是**时间戳的起源地**。
// 前面几轮讨论过的「时间轴没对上」，根子就在这里：
// 时间戳取的是「主机从 SDK 缓冲区取出这一帧的时刻」，不是「光进入镜头的时刻」。
//
// 结构上有点特别——它有两层线程：
//   daemon 线程（守护） 每 100ms 看一眼 capturing_ 标志，掉线了就 reset USB 重连
//   capture 线程（采集）循环取帧、转格式、推入队列
// 加上调用方的主线程，一共三层。
// ============================================================================

#include "hikrobot.hpp"

#include <libusb-1.0/libusb.h>

#include "tools/logger.hpp"

using namespace std::chrono_literals;

namespace io
{
// ---------------------------------------------------------------------------
// 构造：只做三件事——解析 vid_pid、初始化 libusb、起守护线程
//
// 注意真正的相机初始化不在构造函数里做，而是在守护线程里做（capture_start）。
// 这样即使相机没插，构造函数也能正常返回，程序不会崩在启动阶段。
// 代价是「构造成功」不代表「相机可用」——要看日志里有没有 "Opened"。
// ---------------------------------------------------------------------------
HikRobot::HikRobot(double exposure_ms, double gain, const std::string & vid_pid)
  // queue_(1)：**深度只有 1**。这是刻意的：
  //   相机 150fps，消费端如果卡一下，堆 2 帧就多 13ms 延迟。
  //   深度 1 表示「永远只保留最新一帧」，旧的直接丢——对实时视觉是正确的选择。
  //   （对比 mt_detector 里那个 3，因为那里存的是已提交的推理请求，不能丢）
: exposure_us_(exposure_ms * 1e3), gain_(gain), queue_(1), daemon_quit_(false), vid_(-1), pid_(-1)
{
  set_vid_pid(vid_pid);
  // 初始化 libusb，只用于 reset_usb()（相机掉线时软复位）。
  // 失败只 warn 不退出：大部分情况下相机工作正常，用不到 libusb。
  if (libusb_init(NULL)) tools::logger()->warn("Unable to init libusb!");

  // ---- 守护线程：看门狗 ----
  daemon_thread_ = std::thread{[this] {
    tools::logger()->info("HikRobot's daemon thread started.");

    capture_start();

    while (!daemon_quit_) {
      std::this_thread::sleep_for(100ms);

      // capturing_ 是「采集线程是否还在正常工作」的标志，由采集线程自己置位/清零。
      // 若采集线程因为 MV_CC_GetImageBuffer 连续失败而 break 退出，它会把
      // capturing_ 置 false，这里就能发现。
      if (capturing_) continue;

      // 掉线恢复：停抓 → 软复位 USB → 重新开始。
      // 这是海康 USB 相机在长时间运行后常见的问题（USB 链路卡死、
      // 相机固件无响应），软复位是唯一不需要人工拔插的恢复手段。
      capture_stop();
      reset_usb();
      capture_start();
    }

    capture_stop();

    tools::logger()->info("HikRobot's daemon thread stopped.");
  }};
}

HikRobot::~HikRobot()
{
  // 注意顺序：先置 quit 让守护线程退出循环，再 join。
  // 守护线程退出前会调 capture_stop()，那里面会 join 采集线程，
  // 所以这里 join 守护线程就等于间接等采集线程也结束。
  daemon_quit_ = true;
  if (daemon_thread_.joinable()) daemon_thread_.join();
  tools::logger()->info("HikRobot destructed.");
}

// ---------------------------------------------------------------------------
// read：阻塞等待下一帧
//
// queue_ 深度为 1，所以这里拿到的基本永远是最新帧。
// 如果消费端比相机慢，中间帧会被丢弃（相机端主动丢，不是这里丢）。
// ---------------------------------------------------------------------------
void HikRobot::read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp)
{
  CameraData data;
  queue_.pop(data);

  // 注意 img 是**赋值**不是引用：CameraData::img 已经是一份独立内存
  // （采集线程里 cvtColor 产生了新的 Mat），所以这里 cv::Mat 的赋值只是共享引用计数，
  // 不会产生像素拷贝。安全。
  img = data.img;
  // ★ 时间戳原样透传。它就是采集线程里 now() 的那一刻，
  //   后面会一路传到 Solver 和 Aimer，中间不再修正。
  timestamp = data.timestamp;
}

// ---------------------------------------------------------------------------
// capture_start：完整初始化相机并启动采集线程
//
// 这个函数里每一步失败都只是 warn + return，不抛异常。
// 所以它可能「部分成功」（比如拿到 handle 但 StartGrabbing 失败），
// 此时 capturing_ 仍为 false，守护线程会在 100ms 后重试。
// ---------------------------------------------------------------------------
void HikRobot::capture_start()
{
  capturing_ = false;
  capture_quit_ = false;

  unsigned int ret;

  // ---- 1. 枚举设备 ----
  MV_CC_DEVICE_INFO_LIST device_list;
  ret = MV_CC_EnumDevices(MV_USB_DEVICE, &device_list);
  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_EnumDevices failed: {:#x}", ret);
    return;
  }

  if (device_list.nDeviceNum == 0) {
    tools::logger()->warn("Not found camera!");
    return;
  }

  // ---- 2. 创建句柄 + 打开设备 ----
  // 注意用的是 pDeviceInfo[0]：**永远只取第一台**。
  // 接两台海康相机时没法区分哪台是哪个，这在多相机场景（比如哨兵的
  // omniperception）是个限制。
  ret = MV_CC_CreateHandle(&handle_, device_list.pDeviceInfo[0]);
  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_CreateHandle failed: {:#x}", ret);
    return;
  }

  ret = MV_CC_OpenDevice(handle_);
  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_OpenDevice failed: {:#x}", ret);
    return;
  }

  // ---- 3. 相机参数 ----
  // 白平衡设为连续自动（颜色随环境光变化会自动修正，对红蓝识别有利）；
  // 曝光和增益都关掉自动，改手动固定值——这是视觉组的标准做法：
  // 自动曝光会让画面亮度随目标移动而变，颜色阈值全部失效。
  set_enum_value("BalanceWhiteAuto", MV_BALANCEWHITE_AUTO_CONTINUOUS);
  set_enum_value("ExposureAuto", MV_EXPOSURE_AUTO_MODE_OFF);
  set_enum_value("GainAuto", MV_GAIN_MODE_OFF);
  set_float_value("ExposureTime", exposure_us_);
  set_float_value("Gain", gain_);
  // 目标帧率 150fps。这是**上限**，实际能达到多少取决于曝光时间和 USB 带宽：
  //   曝光 3ms → 理论上限 333fps，够；曝光 8ms → 理论上限 125fps，达不到 150。
  // 所以调大 exposure_ms 时要注意帧率会掉，而代码里没有检查这一点。
  MV_CC_SetFrameRate(handle_, 150);

  ret = MV_CC_StartGrabbing(handle_);
  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_StartGrabbing failed: {:#x}", ret);
    return;
  }

  // ---- 4. 采集线程 ----
  capture_thread_ = std::thread{[this] {
    tools::logger()->info("HikRobot's capture thread started.");

    capturing_ = true;

    MV_FRAME_OUT raw;
    MV_CC_PIXEL_CONVERT_PARAM cvt_param;

    while (!capture_quit_) {
      // 1ms 的主动延迟。
      // 因为下面的 GetImageBuffer 是阻塞的（超时 100ms），正常情况下不需要这个
      // sleep；它是为了「相机断流但 SDK 不报错」这种情形下不要空转烧 CPU。
      // 副作用：人为引入了最多 1ms 的相位抖动——时间戳的抖动源之一。
      std::this_thread::sleep_for(1ms);

      unsigned int ret;
      unsigned int nMsec = 100;

      // 阻塞取一帧，最多等 100ms。
      // 返回的不是像素数据本身，而是「SDK 内部缓冲区的一个地址 + 帧信息」。
      // 用完必须调 MV_CC_FreeImageBuffer 归还，否则 SDK 缓冲池会被耗尽。
      ret = MV_CC_GetImageBuffer(handle_, &raw, nMsec);
      if (ret != MV_OK) {
        // 取帧失败就退出采集线程，交给守护线程去 reset + 重启。
        tools::logger()->warn("MV_CC_GetImageBuffer failed: {:#x}", ret);
        break;
      }

      // ★★★ 时间戳在这里产生 ★★★
      //
      // 这一行 = 「主机把这个帧从 SDK 缓冲区里取出来的时刻」。
      // 而真实值应该是「传感器曝光结束的时刻」。两者之间隔着：
      //   - SDK 内部队列的等待（相机到主机 USB 传输完成 → 回调 → 缓冲排队）
      //   - USB 3.0 传输时间（1080p Bayer8 一帧 2MB，按 400MB/s 算约 5ms）
      //   - 用户态唤醒调度（上面的 1ms sleep 造成的相位差 + 内核调度）
      //
      // 总偏差典型 5~15ms，抖动几 ms。这个偏差会原样传到 Solver，
      // 导致「用 t 时刻的云台姿态去解释 t' 时刻的画面」。
      //
      // 海康其实给了正确的数据：raw.stFrameInfo 里有
      //   nDevTimeStampHigh / nDevTimeStampLow —— 相机自己的时钟（曝光时刻）
      //   nHostTimeStamp                     —— 主机收到帧的时刻（更精确的版本）
      // 正确做法是拿 nDevTimeStamp 做一次标定，换算到主机 steady_clock，
      // 那样才能把偏差从「十几 ms」降到「亚毫秒」。这里没用，是这份代码
      // 时间精度上最大的短板。
      auto timestamp = std::chrono::steady_clock::now();
      // 注意这行只是**包装** raw.pBufAddr，cv::Mat 不拷贝数据，
      // 所以 img 指向的是 SDK 的缓冲区。此时它是只读的、且马上要被释放。
      cv::Mat img(cv::Size(raw.stFrameInfo.nWidth, raw.stFrameInfo.nHeight), CV_8U, raw.pBufAddr);

      // ---- 5. 像素格式转换 ----
      // 下面这段 cvt_param 是给 MV_CC_ConvertPixelType 准备的，
      // 但真正调用的那一行被注释掉了（见 132 行），改用了 OpenCV 的 cvtColor。
      // 所以这十几行赋值**全是死代码**——算出来但没人用。
      // （作者大概是先写了 SDK 转换，遇到问题后换成 OpenCV，忘了删）
      cvt_param.nWidth = raw.stFrameInfo.nWidth;
      cvt_param.nHeight = raw.stFrameInfo.nHeight;

      cvt_param.pSrcData = raw.pBufAddr;
      cvt_param.nSrcDataLen = raw.stFrameInfo.nFrameLen;
      cvt_param.enSrcPixelType = raw.stFrameInfo.enPixelType;

      cvt_param.pDstBuffer = img.data;
      cvt_param.nDstBufferSize = img.total() * img.elemSize();
      cvt_param.enDstPixelType = PixelType_Gvsp_BGR8_Packed;

      // ret = MV_CC_ConvertPixelType(handle_, &cvt_param);
      // 改用 OpenCV 做 Bayer → 彩色。好处是不依赖 SDK 的转换实现、
      // 可以直接指定 Bayer 排列方式；坏处是这条路径只支持 4 种 Bayer 格式，
      // 遇到 Mono8 或 YUV 会在 type_map.at() 抛 out_of_range。
      const auto & frame_info = raw.stFrameInfo;
      auto pixel_type = frame_info.enPixelType;
      cv::Mat dst_image;
      // static：只初始化一次，避免每帧构造一个 unordered_map（那会是几百次分配/秒）。
      const static std::unordered_map<MvGvspPixelType, cv::ColorConversionCodes> type_map = {
        {PixelType_Gvsp_BayerGR8, cv::COLOR_BayerGR2RGB},
        {PixelType_Gvsp_BayerRG8, cv::COLOR_BayerRG2RGB},
        {PixelType_Gvsp_BayerGB8, cv::COLOR_BayerGB2RGB},
        {PixelType_Gvsp_BayerBG8, cv::COLOR_BayerBG2RGB}};
      // ★ 颜色通道这里有个容易绕晕的地方，改之前一定要读：
      //   1) cvtColor 用的是 ...2RGB，所以 dst_image 的内存排列是 R,G,B
      //   2) 但下游 OpenVINO 预处理声明的是 set_color_format(BGR)，
      //      然后 convert_color(RGB) 会做一次 R↔B 交换
      //   3) 两次「转成 RGB」叠加的结果是：模型最终收到的是 **BGR**
      // 也就是说这一行的 "RGB" 和 OpenVINO 那边的 "BGR" 是配套的，
      // 单独看任何一处都会以为写错了。实际是否与训练时的格式一致，
      // 需要看训练脚本（不在本仓库里）——如果红蓝总是识别反，先查这里。
      cv::cvtColor(img, dst_image, type_map.at(pixel_type));
      img = dst_image;

      // 推入队列。注意此时 img 已经是 dst_image（独立内存），
      // 所以下面释放 raw buffer 是安全的。
      //
      // 【隐式依赖】如果哪天有人为了省一次拷贝，把这里改成
      //   queue_.push({img, timestamp});   // img 还指着 raw.pBufAddr
      // 那 FreeImageBuffer 之后队列里就是悬垂指针——和 mt_detector 里
      // 那个 use-after-free 是同一类 bug。这行 cvtColor 不知不觉地
      // 保证了内存安全，值得知道。
      queue_.push({img, timestamp});

      // 归还 SDK 缓冲区。必须在 push 之后（因为 push 只是浅拷贝 Mat 头），
      // 又必须在下一轮 GetImageBuffer 之前。位置是对的。
      ret = MV_CC_FreeImageBuffer(handle_, &raw);
      if (ret != MV_OK) {
        tools::logger()->warn("MV_CC_FreeImageBuffer failed: {:#x}", ret);
        break;
      }
    }

    // 循环退出（正常 quit 或出错）都置 false，守护线程据此判断要不要重启。
    capturing_ = false;
    tools::logger()->info("HikRobot's capture thread stopped.");
  }};
}

// ---------------------------------------------------------------------------
// capture_stop：停抓并释放资源
//
// 注意三个 `return` 的位置：任何一步失败就**直接返回**，后面的清理不会执行。
// 也就是说 StopGrabbing 失败 → CloseDevice 和 DestroyHandle 都被跳过 → 句柄泄漏。
// 而守护线程每 100ms 就会重试一次 capture_stop + capture_start，
// 如果相机处于某种半死状态，这里会以每秒 10 次的速度持续泄漏。
//
// 正确写法是把三步都执行完，用「收集错误码最后统一打日志」的方式。
// 这类问题在长时间运行（比赛一整天）时才暴露，属于「跑两小时才崩」型 bug。
// ---------------------------------------------------------------------------
void HikRobot::capture_stop()
{
  capture_quit_ = true;
  if (capture_thread_.joinable()) capture_thread_.join();

  unsigned int ret;

  ret = MV_CC_StopGrabbing(handle_);
  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_StopGrabbing failed: {:#x}", ret);
    return;
  }

  ret = MV_CC_CloseDevice(handle_);
  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_CloseDevice failed: {:#x}", ret);
    return;
  }

  ret = MV_CC_DestroyHandle(handle_);
  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_DestroyHandle failed: {:#x}", ret);
    return;
  }
}

// ---------------------------------------------------------------------------
// set_float_value / set_enum_value：两个薄封装
//
// 存在的意义只是把「设参数 → 检查返回码 → 打日志」这个模式收敛到一处，
// 免得每加一个参数就复制四行。注意失败只 warn 不抛异常：
// 某些参数在某些型号上不支持（比如老型号没有 BalanceWhiteAuto），
// 报错但不影响主流程更合理。
// ---------------------------------------------------------------------------
void HikRobot::set_float_value(const std::string & name, double value)
{
  unsigned int ret;

  ret = MV_CC_SetFloatValue(handle_, name.c_str(), value);

  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_SetFloatValue(\"{}\", {}) failed: {:#x}", name, value, ret);
    return;
  }
}

void HikRobot::set_enum_value(const std::string & name, unsigned int value)
{
  unsigned int ret;

  ret = MV_CC_SetEnumValue(handle_, name.c_str(), value);

  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_SetEnumValue(\"{}\", {}) failed: {:#x}", name, value, ret);
    return;
  }
}

// ---------------------------------------------------------------------------
// set_vid_pid：解析 "2bdf:0001" 这种格式的 VID:PID
//
// 为什么需要它：reset_usb() 要用 libusb 找到这台相机做软复位，
// 而 libusb 只认数值 VID/PID，不认设备名。
//
// 注意 std::stoi 的三个参数是 (str, pos, base)，所以
//   stoi(vid_str, 0, 16)
// 意思是「从位置 0 开始，按**十六进制**解析」。第二个参数传 0 等价于传 nullptr。
// 这样 "2bdf" 会被正确解析成 11231，符合 USB VID 是十六进制的事实。
// （如果哪天有人把 16 改成 0，就变成「自动识别进制」，遇到带字母的 VID 会出错）
// ---------------------------------------------------------------------------
void HikRobot::set_vid_pid(const std::string & vid_pid)
{
  auto index = vid_pid.find(':');
  if (index == std::string::npos) {
    tools::logger()->warn("Invalid vid_pid: \"{}\"", vid_pid);
    return;
  }

  auto vid_str = vid_pid.substr(0, index);
  auto pid_str = vid_pid.substr(index + 1);

  try {
    vid_ = std::stoi(vid_str, 0, 16);
    pid_ = std::stoi(pid_str, 0, 16);
  } catch (const std::exception &) {
    tools::logger()->warn("Invalid vid_pid: \"{}\"", vid_pid);
  }
}

// ---------------------------------------------------------------------------
// reset_usb：用 libusb 对相机做一次 USB 端口软复位
//
// 等效于「拔了再插」，但不用人手。这是 USB 工业相机长时间运行后
// 卡死的标准恢复手段（USB 链路层状态机卡住，只有 reset 能出来）。
//
// 注意：libusb_reset_device 会把设备重新枚举一遍，此时 SDK 手里的句柄
// 已经失效——所以调用顺序必须是「先 capture_stop（销毁句柄）→ reset → capture_start」，
// 守护线程里正是这个顺序。
// ---------------------------------------------------------------------------
void HikRobot::reset_usb() const
{
  if (vid_ == -1 || pid_ == -1) return;

  // https://github.com/ralight/usb-reset/blob/master/usb-reset.c
  auto handle = libusb_open_device_with_vid_pid(NULL, vid_, pid_);
  if (!handle) {
    tools::logger()->warn("Unable to open usb!");
    return;
  }

  if (libusb_reset_device(handle))
    tools::logger()->warn("Unable to reset usb!");
  else
    tools::logger()->info("Reset usb successfully :)");

  libusb_close(handle);
}

}  // namespace io
