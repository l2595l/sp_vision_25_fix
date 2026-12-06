# sp_vision_25 架构分析与优化建议

> 分析对象：TongjiSuperPower/sp_vision_25 @ bd9f5e7（2026-08-13）
> 代码规模：213 文件，核心逻辑约 6000 行 C++（不含厂商 SDK 头文件）

---

## 一、整体架构

### 1.1 分层

```
src/            组装层：13 个 main，把模块拼成不同兵种的程序
tasks/          业务层：auto_aim（自瞄） / auto_buff（打符） / omniperception（全向感知）
io/             驱动层：camera、cboard(CAN)、gimbal(串口)、hikrobot、mindvision、usbcamera、dm_imu、ros2
tools/          基础层：logger、plotter、recorder、exiter、math_tools、trajectory、EKF、线程安全队列
calibration/    标定工具：相机内参、手眼标定、视频拆分
```

依赖方向是单向的（src → tasks → io/tools），没有循环依赖。这是这套代码最值得肯定的地方：`io` 对上层只暴露 `read(img, t)` 和 `imu_at(t)`，换相机/换通信方式不动业务代码。

### 1.2 数据流（standard 单线程版）

```
camera.read(img, t)
  -> cboard.imu_at(t - 1ms)            取与图像时间戳对齐的云台姿态（slerp 插值）
  -> solver.set_R_gimbal2world(q)      更新 gimbal->world 旋转
  -> detector.detect(img)              OpenVINO 推理 + NMS -> list<Armor>
  -> tracker.track(armors, t)          EKF 滤波 -> list<Target>
  -> aimer.aim(targets, t, v0)         预测 + 弹道解算 -> Command{yaw, pitch}
  -> cboard.send(command)              CAN 下发
```

### 1.3 双线程版（mt_standard）

检测线程只做「采集 + 预处理 + 异步推理」，主线程做「后处理 + PnP + EKF + 弹道」。
两者之间用 `ThreadSafeQueue<tuple<img, t, InferRequest>>`（深度 16）解耦。

### 1.4 状态估计的建模思路

`Target` 不直接跟踪装甲板，而是跟踪**整车旋转中心**：

```
x = [cx, vx, cy, vy, cz, vz, yaw, vyaw, r, r_v, a]   11 维
```

由整车中心 + 半径 + 旋转角反推 4 个装甲板的世界坐标（`armor_xyza_list()`）。
好处是小陀螺时被遮挡的装甲板也能被"算"出来，这是 RM 视觉的主流做法，这套实现是完整且正确的。

---

## 二、设计得好的部分

1. **坐标系三段转换清晰**：camera → gimbal → world，全部收敛在 `Solver` 里，其他模块只吃世界坐标。`reproject_armor()` 反向投影也能复用同一套外参。
2. **单目 yaw 不可观的处理**：`solvePnP(IPPE)` 给的 yaw 噪声大，于是用「沿 gimbal yaw 附近 ±70° 做重投影搜索，取像素误差最小」来修 yaw。思路正确，是同济这套代码的核心 trick 之一。
3. **EKF 带质量监控**：NIS 卡方检验失败计数 + `diverged()` + `convergened()`，发散就重置状态机。比"永远相信滤波器"的实现稳得多。
4. **IMU 时间对齐用插值而不是取最近帧**：`imu_at()` 用 slerp 在相邻两帧四元数之间按时间比例插值，并且会阻塞等待未来的数据。这个细节很多队都做错。
5. **状态机完备**：lost / detecting / tracking / temp_lost / switching 五态，配合优先级排序做目标切换，前哨站单独放宽 `max_temp_lost_count`。
6. **多后端 YOLO 抽象**：`YOLOBase` 虚接口 + 工厂，配置里改 `yolo_name` 就能换模型。

---

## 三、可优化点

### A 类：正确性风险（建议优先修）

#### A1. 异步推理的悬垂指针（高危）

`tasks/auto_aim/multithread/mt_detector.cpp:push()`

```cpp
auto input = cv::Mat(640, 640, CV_8UC3, cv::Scalar(0,0,0));   // 局部变量
ov::Tensor input_tensor(ov::element::u8, {1,640,640,3}, input.data);  // 外部内存，不持有
infer_request.set_input_tensor(input_tensor);
infer_request.start_async();                                   // 立即返回
queue_.push({img.clone(), t, std::move(infer_request)});
}   // <- input 在这里析构，缓冲区被释放，推理线程可能还在读
```

`ov::Tensor` 包装外部指针时**不接管所有权**。`start_async()` 返回后函数结束，`input` 的缓冲区被 OpenCV 回收，而推理可能还在跑 → use-after-free。
表现通常是"偶发检测框错位/漏检"，很难复现。

修法：把 `input` 也放进队列（让生命周期跟着 InferRequest 走），或者用 `infer_request.get_input_tensor()` 直接写进 OpenVINO 自己分配的 buffer。

#### A2. 队列满时丢的是新帧

```cpp
tools::ThreadSafeQueue<...> queue_{16, []{ log("queue is full!"); }};
```

`ThreadSafeQueue` 的 `PopWhenFull` 模板参数默认 `false`，满了直接 `return` 丢弃**新来的**帧，保留队列里 16 个**旧**帧。
对控制回路来说这是最坏策略：消费端一卡，延迟立刻堆到 16 帧（130fps 下约 120ms），而且恢复后先吐出十几帧过期数据。

修法：`ThreadSafeQueue<T, true>`（丢最旧），或直接把深度降到 2~3。

#### A3. 硬编码分辨率

`tracker.cpp:54` 和 `:119`

```cpp
cv::Point2f img_center(1440 / 2, 1080 / 2);  // TODO
```

换相机（`mvs.yaml`、`sentry.yaml` 分辨率不同）后，"选靠近画面中心的装甲板"这个策略就失效了。配置里已经有 `image_width/height`，直接读即可。

#### A4. 忙等空转

`mt_standard.cpp` 检测线程：

```cpp
while (!exiter.exit()) {
  if (mode.load() == io::Mode::auto_aim) { ... }
  else continue;      // 非自瞄模式时死循环空转，吃满一个核
}
```

主循环同样有 `else continue;`。机器人待机时 CPU 单核 100%，在 Jetson/NUC 上直接反映为发热和降频。

修法：`else std::this_thread::sleep_for(1ms);` 或用条件变量等模式切换。

#### A5. 写死的时间补偿

`aimer.cpp:55`：`auto dt = 0.005 + delay_time;   // detector-aimer 耗时 0.005`

这个 5ms 是在某台机器上测出来的。换设备（Orin → 笔记本）后误差直接变成脱靶量。建议把实测的 pipeline 延迟（图像时间戳到当前时刻的真实差值）喂进来，`to_now=true` 那条分支其实已经这么做了，只是默认没开。

#### A6. 死代码与拷贝

```cpp
auto ekf = target.ekf();   // aimer.cpp:39，赋值后从未使用
```

`target.ekf()` 返回的是 `const&`，但 `auto` 会拷贝一份（里面是动态 Eigen 矩阵 + `std::map<std::string,double>`）。每帧白拷一次。

---

### B 类：性能

按预估收益排序。

#### B1. yaw 暴力搜索 —— 最大的 CPU 黑洞

`solver.cpp:optimize_yaw()`

```cpp
constexpr double SEARCH_RANGE = 140;
for (int i = 0; i < SEARCH_RANGE; i++) {           // 140 次
  armor_reprojection_error(armor, yaw, ...);        // 每次内部 projectPoints + Rodrigues + 6 次矩阵乘
}
```

而 `solve()` 在每个装甲板上都会被调用（`tracker::update_target` 里对所有同名装甲板循环调用），所以最坏情况是 **140 × N 次重投影 / 帧**。`projectPoints` 单次约 2~5 μs，N=4 时一帧就是 1~3 ms —— 在 130fps（7.7ms 预算）里占比很高。

优化方向（收益从高到低）：

1. **粗到细**：15° 步长扫 10 次 → 在最优值 ±15° 内 3° 扫 10 次 → ±3° 内 1° 扫 6 次，合计约 26 次，精度持平，成本降到 1/5。
2. **以上一帧的 best_yaw 为初值**做局部搜索（±20°），连续帧之间 yaw 不会突变，可以再省一个数量级。
3. **手写重投影**：4 个点的情况下，`R * p + t` 展开成标量运算比调 `cv::projectPoints`（内部有动态分配和畸变分支）快 5~10 倍。畸变系数是常量，可以预先算。
4. 理论上可以解析：给定 yaw 时 4 点重投影误差是 yaw 的光滑函数，用三分搜索替代网格搜索（约 15 次迭代到 0.1°）。

#### B2. 每帧新建 InferRequest

```cpp
auto infer_request = compiled_model_.create_infer_request();   // 每帧
```

`create_infer_request()` 会分配输入/输出 tensor、绑定 plugin 内部结构，开销在百微秒级。OpenVINO 的标准用法是**创建一次、反复用**，或者按 pipeline 深度建一个小 pool（2~3 个）。

`yolo11.cpp:90` 和 `mt_detector.cpp:push()` 两处都有这个问题。

#### B3. 每帧的堆分配

- `yolo11.cpp:84`：`cv::Mat input(640,640,CV_8UC3, Scalar(0,0,0))` 每帧 1.2MB 分配 + 清零，可以提成成员变量，只清 padding 区。
- `mt_detector.cpp`：`img.clone()` 每帧 6MB 内存拷贝。其实 `push` 的调用方在下一帧 `camera.read` 时会覆盖缓冲区，所以确实需要一份拷贝 —— 但可以做成环形缓冲（2~3 个预分配 Mat 轮转），避免反复 malloc。
- `yolo11.cpp:105`：`cv::transpose(output, output)` 把 8400×50 的矩阵每帧转置一次。两个办法：让 ONNX 导出时就不转置；或者解析时按下标直接读（`output.at<float>(c, r)`），省掉整个转置和它的临时内存。

#### B4. Target 的深拷贝 ×10

`aimer.cpp:82`

```cpp
std::vector<Target> iteration_target(10, target);   // 10 份深拷贝
```

`Target` 内含 `ExtendedKalmanFilter`（动态 `VectorXd`/`MatrixXd` + `std::map<std::string,double>` + `std::deque<int>`），一次拷贝 ≈ 十几次堆分配。10 份就是 100+ 次分配，每帧。

而且这 10 份拷贝只用来 `predict()` 后算瞄准点 —— 完全可以只拷贝 EKF 的状态向量 `x`（11 个 double）和 `armor_num_`，做个轻量 `TargetView`。

顺带：`Aimer::aim(std::list<Target> targets, ...)` 是**按值传参**，入口又拷一次。

#### B5. EKF 用动态矩阵

`ExtendedKalmanFilter` 的 `x` 和 `P` 是 `Eigen::VectorXd` / `MatrixXd`，每次 `predict` 都 malloc。状态维度固定是 11，改成 `Eigen::Matrix<double, 11, 1>` / `Matrix<double, 11, 11>` 后全部走栈上，编译器还能向量化。11×11 的乘法从 ~2μs 降到 ~0.2μs，而它每帧要跑十几次（10 次 aimer 迭代 + tracker）。

另外 `std::function` 形式的 `f` / `x_add` 每次 predict 都是间接调用，模板化后可以内联。

#### B6. 启动时白编译三份模型

```cpp
YOLO11::YOLO11(...) : detector_(config_path, false)   // Detector 内含 Classifier
Classifier::Classifier(...) {
  net_ = cv::dnn::readNetFromONNX(model);             // 加载一份
  compiled_model_ = core_.compile_model(ovmodel, ...); // 再编译一份
}
```

- `YOLO11` 里的 `detector_` **从未被使用**（只有 yolov5 在 `use_traditional_` 时用）
- `YOLOv8` 更夸张：成员里有 `classifier_` 和 `detector_`，后者又含一个 `Classifier` → **三份模型编译**

在 Jetson 上 `compile_model` 是秒级、几百 MB 内存。删掉或改懒加载即可。

---

### C 类：工程结构

#### C1. 13 个 main 复制粘贴

```
standard / mt_standard / standard_mpc / auto_aim_debug_mpc / mt_auto_aim_debug
auto_buff_debug / auto_buff_debug_mpc / uav / uav_debug
sentry / sentry_bp / sentry_debug / sentry_multithread
```

每个 82~195 行，做的事都是「构造模块 → while 循环 → read/detect/track/aim/send」。差异只在：单线程还是双线程、有没有 MPC、通信是 CAN 还是 ROS2、带不带打符。

改一个接口签名要同步改 13 个文件，这是当前最大的维护成本。

建议：抽一个 `VisionPipeline` 类，把「模式 → 处理函数」的映射收进去，main 只负责读配置和选 pipeline。兵种差异用配置项（`enable_buff`、`enable_mpc`、`communication: can|ros2`）表达。

#### C2. 配置漂移

10 个 yaml，每个 50~66 个键，重合度目测 80%。同一个参数（比如 `min_confidence`）在 `standard3.yaml` 改了，`sentry.yaml` 不会跟着变。而且 yaml-cpp 都是 `yaml["key"].as<T>()`，**键写错直接抛异常或段错误，没有默认值兜底**。

建议：`base.yaml` + yaml 的 merge key / 自定义 include；读取统一走 `tools::read<T>(yaml, "key", default)`（文件里其实已经有这个工具，但 `Tracker`、`Aimer`、`Solver` 都没用）。

#### C3. 三套 YOLO 实现重复

`yolov5.cpp`(267) / `yolov8.cpp`(329) / `yolo11.cpp`(270)，`parse()` 里「读 xywh → 读 scores → minMaxLoc → 还原 scale → NMSBoxes → sort_keypoints」几乎逐行相同，差异只是输出张量布局和是否带 keypoints。

建议：把 decode 抽成 `decode(output, layout_desc, ...)`，三个子类只提供 `layout_desc`。

#### C4. 构建系统

- `CMakeLists.txt:6` 硬编码 `set(CMAKE_BUILD_TYPE Release)`，会**覆盖**命令行传入的值，调试时没法切 Debug
- `CMakeLists.txt:15` 硬编码 `/opt/intel/openvino_2024.6.0/runtime/cmake/`，换机器必挂
- 默认编译 30+ 个测试可执行文件（每个都链 OpenCV），全量构建时间翻倍；应加 `option(BUILD_TESTS OFF)`
- 用全局 `include_directories` 而不是 `target_include_directories` + `target_link_libraries(INTERFACE)`，改一个头文件会触发大面积重编

#### C5. 没有自动化测试

`tests/` 下 20 个文件全是「需要相机/CAN/串口才能跑」的手动程序，没有 gtest、没有 CI、没有录制回放。

对于视觉算法，最划算的测试是**离线回放**：`Recorder` 已经有录制 img+q+t 的能力（`standard.cpp:67` 只是一行注释），把它接上「读录像 → 跑完整 pipeline → 输出与基准比对」就能覆盖 Solver/Tracker/Aimer 三个最易回归的模块，完全不需要硬件。

#### C6. 异常处理

构造函数里 `throw std::runtime_error`（配置缺键、模型路径错），但 `main` 里没有 try/catch。机器人上场时配置写错 → 直接 abort，没有可读日志。建议在 main 外包一层，打印后优雅退出。

---

## 四、优先级建议

| 优先级 | 事项 | 收益 | 成本 | 风险 |
|---|---|---|---|---|
| P0 | 修 A1 悬垂指针 | 消除偶发漏检 | 30 行 | 低 |
| P0 | A2 队列改丢最旧 | 延迟可控 | 1 行 | 低 |
| P0 | A4 忙等加 sleep | 省一个核 | 2 行 | 低 |
| P1 | B1 yaw 搜索粗到细 | 每帧省 1~3ms | 50 行 | 中（要验精度） |
| P1 | B2 复用 InferRequest | 省 0.2~1ms | 20 行 | 低 |
| P1 | B6 删多余模型编译 | 启动快、省内存 | 10 行 | 低 |
| P2 | A3 分辨率读配置 | 换相机可用 | 5 行 | 低 |
| P2 | B4/B5 减少拷贝、EKF 定长 | 追踪链路省 0.3~1ms | 半天 | 中 |
| P2 | B3 预分配 buffer | 降抖动 | 半天 | 低 |
| P3 | C1 抽 VisionPipeline | 维护成本 | 2~3 天 | 高（要大改） |
| P3 | C5 离线回放测试 | 长期质量 | 1~2 天 | 低 |

### 如果只做三件事

1. **队列丢旧帧 + 修悬垂指针** —— 直接影响稳定性，改动量最小
2. **yaw 搜索改粗到细** —— 单项性能收益最大
3. **InferRequest 复用 + 删掉未使用的模型编译** —— 启动和单帧延迟双收益

---

## 五、一句话总结

架构分层干净、状态估计建模正确，是一份工程质量在 RM 圈子里属上游的代码。
它的问题不在"设计错了"，而在**为了跑通而留下的性能妥协**（暴力搜索、每帧重建对象、无脑拷贝）和**为多兵种快速复制而产生的结构重复**（13 个 main、10 份配置、3 套 YOLO）。
