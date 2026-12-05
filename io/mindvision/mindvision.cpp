// ============================================================================
// mindvision.cpp —— 迈德威视（MindVision）工业相机驱动
//
// 结构和 hikrobot.cpp **几乎逐行同构**，换了 SDK 而已：
//   守护线程（100ms 看一次 ok_，掉了就 reset USB 重连）
//   采集线程（GetImageBuffer → 转换 → 入队）
//   队列深度 1（只保留最新帧）
//   vid_pid 解析 + libusb 软复位
//
// 所以两个文件可以对照着读，差异只有三处：
//   1) 迈德威视用 gamma 调对比度，海康用 gain 调亮度（配置项不同）
//   2) 迈德威视 SDK 直接输出 BGR8，不需要自己做 Bayer 转换
//   3) 迈德威视每帧新建一个 cv::Mat，海康是 cvtColor 产生新图（下文细说）
//
// 时间戳问题和海康那边**一模一样**：取的是「主机拿到 buffer 的时刻」，
// 不是「曝光时刻」。所以换相机并不能解决时间轴的根本偏差。
// ============================================================================

#include "mindvision.hpp"

#include <libusb-1.0/libusb.h>

#include <stdexcept>

#include "tools/logger.hpp"

using namespace std::chrono_literals;

namespace io
{
// ---------------------------------------------------------------------------
// 构造：解析 vid_pid、初始化 libusb、尝试打开、起守护线程
//
// 注意 try_open() 失败只 warn 不抛异常，所以「构造成功」不等于「相机可用」。
// 这和 hikrobot 一致，好处是相机没插也能启动程序。
// handle_ 初始化为 -1 是 close() 的哨兵值（close 里 `if (handle_ == -1) return;`）。
// ---------------------------------------------------------------------------
MindVision::MindVision(double exposure_ms, double gamma, const std::string & vid_pid)
: exposure_ms_(exposure_ms),
  gamma_(gamma),
  handle_(-1),
  quit_(false),
  ok_(false),
  queue_(1),
  vid_(-1),
  pid_(-1)
{
  set_vid_pid(vid_pid);
  if (libusb_init(NULL)) tools::logger()->warn("Unable to init libusb!");

  try_open();

  // 守护线程
  // 逻辑和 HikRobot 完全相同：ok_ 是「采集线程是否健在」的标志，
  // 为 false 就 join 旧线程、关设备、软复位 USB、重新打开。
  daemon_thread_ = std::thread{[this] {
    while (!quit_) {
      std::this_thread::sleep_for(100ms);

      if (ok_) continue;

      // 必须先 join 再 close，否则采集线程可能正在用一个已释放的 handle
      if (capture_thread_.joinable()) capture_thread_.join();

      close();
      reset_usb();
      try_open();
    }
  }};
}

MindVision::~MindVision()
{
  // 顺序：置 quit → join 守护 → join 采集 → 关闭设备。
  // 守护线程退出前不会再重连，所以 join 它之后 capture_thread_ 也不会被重启。
  quit_ = true;
  if (daemon_thread_.joinable()) daemon_thread_.join();
  if (capture_thread_.joinable()) capture_thread_.join();
  close();
  tools::logger()->info("Mindvision destructed.");
}

// ---------------------------------------------------------------------------
// read：阻塞等下一帧。队列深度 1，所以拿到的基本永远是最新帧
// （相机推得快时，中间的帧由 push 时「队列满丢新帧」的策略丢掉）。
// ---------------------------------------------------------------------------
void MindVision::read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp)
{
  CameraData data;
  queue_.pop(data);

  img = data.img;
  // 时间戳原样透传，后面 Solver/Aimer 不再修正
  timestamp = data.timestamp;
}

// ---------------------------------------------------------------------------
// open：初始化 SDK、枚举设备、设参数、起采集线程
// ---------------------------------------------------------------------------
void MindVision::open()
{
  int camera_num = 1;
  tSdkCameraDevInfo camera_info_list;
  tSdkCameraCapbility camera_capbility;
  // CameraSdkInit 的参数是「语言资源索引」，1 一般表示中文/默认资源。
  // 失败返回值没有检查——枚举调用会顺带暴露问题。
  CameraSdkInit(1);
  CameraEnumerateDevice(&camera_info_list, &camera_num);

  if (camera_num == 0) throw std::runtime_error("Not found camera!");

  // 注意 camera_info_list 是**单个结构体**不是数组，且 camera_num 初始化为 1。
  // 所以这个「枚举」实际上只支持一台相机——接两台时会永远拿到第一台。
  if (CameraInit(&camera_info_list, -1, -1, &handle_) != CAMERA_STATUS_SUCCESS)
    throw std::runtime_error("Failed to init camera!");

  // 取能力集里的**最大分辨率**。也就是说分辨率不受配置控制，
  // 永远是相机的满分辨率。想降分辨率得改这里（或用 CameraSetResolution）。
  CameraGetCapability(handle_, &camera_capbility);
  width_ = camera_capbility.sResolutionRange.iWidthMax;
  height_ = camera_capbility.sResolutionRange.iHeightMax;

  CameraSetAeState(handle_, FALSE);                        // 关闭自动曝光
  // 注意单位：SDK 的 CameraSetExposureTime 单位是**微秒**，而构造参数是毫秒，
  // 所以这里乘 1e3。和海康那边乘 1e3 变成微秒是同一个套路。
  CameraSetExposureTime(handle_, exposure_ms_ * 1e3);      // 设置曝光
  // 同理：配置里 gamma 是 1.0 量级的小数，SDK 要的是 100 量级的整数，乘 1e2。
  CameraSetGamma(handle_, gamma_ * 1e2);                   // 设置伽马
  CameraSetIspOutFormat(handle_, CAMERA_MEDIA_TYPE_BGR8);  // 设置输出格式为BGR
  CameraSetTriggerMode(handle_, 0);                        // 设置为连续采集模式
  // ⚠️ 这里的注释「设置为低帧率模式」**和 SDK 手册可能不符**：
  //    迈德威视的 CameraSetFrameSpeed 通常 0=低速、1=高速、2=超高速。
  //    如果真是高速，那注释就是笔误。要确认的话看 SDK 头文件里的宏定义。
  //    实际影响：帧率上限不同，进而影响时间戳的抖动统计。
  CameraSetFrameSpeed(handle_, 1);                         // 设置为低帧率模式

  CameraPlay(handle_);

  // 取图线程
  capture_thread_ = std::thread{[this] {
    tSdkFrameHead head;
    BYTE * raw;

    ok_ = true;
    while (!quit_) {
      // 和海康一样的 1ms 主动延迟，避免断流时空转烧 CPU
      std::this_thread::sleep_for(1ms);

      // ★ 每帧**新建**一个 cv::Mat（1080p×3 = 约 6MB）。
      //   看起来是个可以优化的「每帧分配」，但其实是**必要的**：
      //   因为 queue_ 深度为 1 且 push 只做浅拷贝，如果复用同一块缓冲，
      //   消费者拿到的 Mat 会在下一帧被覆盖。
      //   （想省掉分配就得用「双缓冲 + 交换」或者 push 时 clone，两者都比现在贵。）
      auto img = cv::Mat(height_, width_, CV_8UC3);

      // 阻塞取帧，超时 100ms。raw 指向 SDK 内部缓冲，用完必须 Release。
      auto status = CameraGetImageBuffer(handle_, &head, &raw, 100);
      // ★ 时间戳 = 主机拿到 buffer 的时刻。和 hikrobot 一样，这是整条时间轴上
      //   第一个、也是最大的偏差源（真实值应该是曝光结束时刻）。
      //   迈德威视 SDK 的 tSdkFrameHead 里有 uiTimeStamp 字段（相机时钟），
      //   这里同样没有使用。换相机不解决这个问题，必须改代码。
      auto timestamp = std::chrono::steady_clock::now();

      if (status != CAMERA_STATUS_SUCCESS) {
        // 取帧失败 → 退出采集线程，交给守护线程重连
        tools::logger()->warn("Camera dropped!");
        ok_ = false;
        break;
      }

      // SDK 直接做 Bayer→BGR 的转换（因为上面设了 CAMERA_MEDIA_TYPE_BGR8），
      // 所以这里只需要把像素搬进 img，不需要 cv::cvtColor。
      CameraImageProcess(handle_, raw, img.data, &head);
      // 归还 SDK 缓冲区。注意顺序：必须在 CameraImageProcess 之后、
      // 且 img 已经是一份独立内存（CameraImageProcess 写进去的）。
      CameraReleaseImageBuffer(handle_, raw);

      queue_.push({img, timestamp});
    }
  }};

  tools::logger()->info("Mindvision opened.");
}

void MindVision::try_open()
{
  try {
    open();
  } catch (const std::exception & e) {
    tools::logger()->warn("{}", e.what());
  }
}

// ---------------------------------------------------------------------------
// close：反初始化
//
// ⚠️ 和 socketcan.hpp 的 close() 同一个毛病：**没有把 handle_ 置回 -1**。
//    如果 try_open() 失败（CameraInit 没写进 handle_），handle_ 还留着上次的值，
//    下次 close() 会对一个已经销毁的句柄再调 CameraUnInit。
//    当前调用路径下一般不会触发（守护线程 close 后会立刻 try_open 覆盖），
//    但析构路径 + 打开失败组合起来有这个风险。
// ---------------------------------------------------------------------------
void MindVision::close()
{
  if (handle_ == -1) return;
  CameraUnInit(handle_);
}

// ---------------------------------------------------------------------------
// set_vid_pid / reset_usb：和 hikrobot.cpp 里的实现**逐字相同**
// （连注释里的 GitHub 链接都一样），说明是复制过来的。
// 这两个函数存在的原因也一样：libusb 只认数值 VID/PID，用于 USB 软复位。
// ---------------------------------------------------------------------------
void MindVision::set_vid_pid(const std::string & vid_pid)
{
  auto index = vid_pid.find(':');
  if (index == std::string::npos) {
    tools::logger()->warn("Invalid vid_pid: \"{}\"", vid_pid);
    return;
  }

  auto vid_str = vid_pid.substr(0, index);
  auto pid_str = vid_pid.substr(index + 1);

  try {
    // stoi(str, pos, base)：这里 pos=0 等价于 nullptr，base=16 表示十六进制。
    // USB 的 VID/PID 本身就是十六进制表示，所以这个解析是对的。
    vid_ = std::stoi(vid_str, 0, 16);
    pid_ = std::stoi(pid_str, 0, 16);
  } catch (const std::exception &) {
    tools::logger()->warn("Invalid vid_pid: \"{}\"", vid_pid);
  }
}

void MindVision::reset_usb() const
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
