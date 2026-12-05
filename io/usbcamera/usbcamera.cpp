// =============================================================================
// usbcamera.cpp —— UVC 摄像头驱动实现
//
// 【结构】构造 → try_open() 起采集线程 → 守护线程每 100ms 检查 ok_
//          ok_ = false（打不开或读帧失败）→ 关设备、join 采集线程、重开
//          连续失败 20 次 → 放弃，quit_ = true，整个对象进入"假死"（read 会阻塞）
//
// 【三个必须知道的细节】
//   1. 时间戳同样是"主机调完 cap_.read() 之后"的时刻，不是曝光时刻。
//      比工业相机更糟：V4L2 内部还有 2~4 个缓冲区的排队延迟（几十毫秒）。
//      USB 相机的自动曝光还会动态调整，帧率不稳，延迟随之抖动。
//      → 后视相机只用来"发现有没有人从后面来"，不参与精确解算，所以能忍。
//   2. 采集线程每轮 sleep 1ms，这是为了不让它把 CPU 吃满（cap_.read() 本身阻塞）。
//      代价是 60fps（16.7ms/帧）时多等 1ms，影响可忽略。
//   3. 左右相机靠 sharpness 的默认值区分（2=left, 3=right）。这是硬件层面的巧合，
//      不是设计。换摄像头后要重新确认这一条。
// =============================================================================

#include "usbcamera.hpp"

#include <stdexcept>

#include "tools/logger.hpp"
#include "tools/yaml.hpp"

using namespace std::chrono_literals;

namespace io
{
// 注意：queue_(1) 深度 1 —— 只保留最新帧；open_count_(0) 用于放弃判定
USBCamera::USBCamera(const std::string & open_name, const std::string & config_path)
: open_name_(open_name), quit_(false), ok_(false), queue_(1), open_count_(0)
{
  auto yaml = tools::load(config_path);
  image_width_ = tools::read<double>(yaml, "image_width");
  image_height_ = tools::read<double>(yaml, "image_height");
  usb_exposure_ = tools::read<double>(yaml, "usb_exposure");
  usb_frame_rate_ = tools::read<double>(yaml, "usb_frame_rate");
  usb_gamma_ = tools::read<double>(yaml, "usb_gamma");
  usb_gain_ = tools::read<double>(yaml, "usb_gain");
  try_open();

  // ---------------------------------------------------------------------------
  // 守护线程：检测"掉线"并自动重连
  //
  // 判定依据是 ok_（采集线程存活标志），而不是直接问 V4L2。
  // 因为 USB 相机最常见的故障是"设备节点还在、但不出图"，V4L2 查询不会报错。
  //
  // 重连流程：
  //   join 旧采集线程（它可能卡在 cap_.read 里，要等它自己返回）
  //   → close() 释放句柄 → try_open() 重新打开
  // capture_thread_.join() 放在锁外面，避免和采集线程里的 cap_mutex_ 死锁。
  // ---------------------------------------------------------------------------
  daemon_thread_ = std::thread{[this] {
    // tools::logger()->info("daemon thread start");
    while (!quit_) {
      std::this_thread::sleep_for(100ms);

      if (ok_) continue;

      if (open_count_ > 20) {
        tools::logger()->warn("Give up to open {} USB camera", this->device_name);
        quit_ = true;

        {
          std::lock_guard<std::mutex> lock(cap_mutex_);
          close();  // 先关闭摄像头
        }

        if (capture_thread_.joinable()) {
          tools::logger()->warn("Stopping capture thread");
          capture_thread_.join();
        }

        break;
      }

      if (capture_thread_.joinable()) capture_thread_.join();

      {
        std::lock_guard<std::mutex> lock(cap_mutex_);
        close();
      }
      try_open();
    }
    // tools::logger()->info("daemon thread exit");
  }};
}

// 析构：先置 quit_（让两个线程的 while 条件失效），再逐个 join
// 顺序很重要——先关设备能让卡在 cap_.read() 的采集线程返回
USBCamera::~USBCamera()
{
  quit_ = true;
  {
    std::lock_guard<std::mutex> lock(cap_mutex_);
    close();
  }
  if (daemon_thread_.joinable()) daemon_thread_.join();
  if (capture_thread_.joinable()) capture_thread_.join();
  tools::logger()->info("USBCamera destructed.");
}

// 旧版读图：直接操作 cap_（当前无调用点，且与采集线程冲突，见 .hpp 的警告）
cv::Mat USBCamera::read()
{
  std::lock_guard<std::mutex> lock(cap_mutex_);
  if (!cap_.isOpened()) {
    tools::logger()->warn("Failed to read {} USB camera", this->device_name);
    return cv::Mat();
  }
  cap_ >> img_;
  return img_;
}

// 推荐路径：从队列取帧。queue_.pop 在队列空时**阻塞**，所以这个函数会等下一帧。
// 这也是 Perceptron 里"每路相机一个线程"的前提——每个线程读各自的队列。
void USBCamera::read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp)
{
  CameraData data;
  queue_.pop(data);

  img = data.img;
  timestamp = data.timestamp;
}

// ---------------------------------------------------------------------------
// open()：打开设备 + 配置 + 起采集线程
//
// ⚠️ 整个函数持有 cap_mutex_，而末尾启动的采集线程也会去抢这把锁。
//    因为线程是"启动后"才去抢，所以不会死锁，但意味着 open() 返回前
//    采集线程一帧都拿不到（要等 open() 退出作用域）。
//
// V4L2 的两个坑：
//   - CAP_PROP_FOURCC 设为 MJPG 才能跑高帧率（YUYV 在 1080p 下通常只有 5~10fps）
//   - CAP_PROP_AUTO_EXPOSURE = 1 在 V4L2 下表示"手动曝光"（0.25 才是自动），
//     所以后面设的 EXPOSURE 才生效；换 OpenCV 版本/后端时这个语义可能变
// ---------------------------------------------------------------------------
void USBCamera::open()
{
  std::lock_guard<std::mutex> lock(cap_mutex_);
  std::string true_device_name = "/dev/" + open_name_;
  cap_.open(true_device_name, cv::CAP_V4L);
  if (!cap_.isOpened()) {
    tools::logger()->warn("Failed to open USB camera");
    return;
  }
  // 先把当前锐度读出来——用它区分左右相机（见文件头说明）
  sharpness_ = cap_.get(cv::CAP_PROP_SHARPNESS);
  cap_.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
  cap_.set(cv::CAP_PROP_FPS, usb_frame_rate_);
  cap_.set(cv::CAP_PROP_AUTO_EXPOSURE, 1);
  cap_.set(cv::CAP_PROP_GAMMA, usb_gamma_);
  cap_.set(cv::CAP_PROP_GAIN, usb_gain_);

  // 只有锐度恰为 2 / 3 的相机才设分辨率和曝光。
  // 其它值 → device_name 保持空字符串，采集线程照样跑，但日志里看不出是哪一路。
  if (sharpness_ == 2) {
    device_name = "left";
    cap_.set(cv::CAP_PROP_FRAME_WIDTH, image_width_);
    cap_.set(cv::CAP_PROP_FRAME_HEIGHT, image_height_);
    cap_.set(cv::CAP_PROP_EXPOSURE, usb_exposure_);
  } else if (sharpness_ == 3) {
    device_name = "right";
    cap_.set(cv::CAP_PROP_FRAME_WIDTH, image_width_);
    cap_.set(cv::CAP_PROP_FRAME_HEIGHT, image_height_);
    cap_.set(cv::CAP_PROP_EXPOSURE, usb_exposure_);
  }

  tools::logger()->info("{} USBCamera opened", device_name);
  // tools::logger()->info("USBCamera exposure time:{}", cap_.get(cv::CAP_PROP_EXPOSURE));
  tools::logger()->info("USBCamera fps:{}", cap_.get(cv::CAP_PROP_FPS));
  // tools::logger()->info("USBCamera gamma:{}", cap_.get(cv::CAP_PROP_GAMMA));

  // ---------------------------------------------------------------------------
  // 采集线程
  //
  // 循环体：
  //   sleep 1ms → 加锁读一帧 → 解锁 → 打时间戳 → 入队
  //
  // 为什么先 sleep 再读：cap_.read() 本身会阻塞到下一帧，sleep 只是让出 CPU。
  // 为什么读帧要加锁：close()/read() 也可能动 cap_，必须互斥。
  // 为什么时间戳在锁外打：尽量减少锁的持有时间（实际上差几百纳秒，可忽略）。
  //
  // ok_ = false 在循环结束时设置——守护线程看到它就知道该重连了。
  // ---------------------------------------------------------------------------
  capture_thread_ = std::thread{[this] {
    ok_ = true;
    std::this_thread::sleep_for(50ms);   // 等相机稳定出图（否则前几帧常是黑的）
    tools::logger()->info("[{} USB camera] capture thread started ", this->device_name);
    while (!quit_) {
      std::this_thread::sleep_for(1ms);

      cv::Mat img;
      bool success;
      {
        std::lock_guard<std::mutex> lock(cap_mutex_);
        if (!cap_.isOpened()) {
          break;
        }
        success = cap_.read(img);
      }

      if (!success) {
        tools::logger()->warn("Failed to read frame, exiting capture thread");
        break;
      }

      // 时间戳 = "读到这一帧之后"的时刻，不等于曝光时刻（见文件头）
      auto timestamp = std::chrono::steady_clock::now();
      queue_.push({img, timestamp});   // 队列深度 1，满则丢新帧
    }
    ok_ = false;
  }};
}

// open() 的异常包装 + 计数。open() 内部不会抛（失败只 warn），
// 但 cap_.open 在某些后端下会抛 cv::Exception，所以这里兜一层。
void USBCamera::try_open()
{
  try {
    open();
    open_count_++;
  } catch (const std::exception & e) {
    tools::logger()->warn("{}", e.what());
  }
}

void USBCamera::close()
{
  if (cap_.isOpened()) {
    cap_.release();
    tools::logger()->info("USB camera released.");
  }
}

}  // namespace io
