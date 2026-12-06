# sp_vision_25 考核题库：面试问答 + 操作实践

> 考核范围：config 文件夹里 yaml 参数的作用、整个代码的文件结构、编译后每个可执行文件的作用。不涉及 Linux 环境与部署。
> 答案依据：开源原版 `TongjiSuperPower/sp_vision_25 @ bd9f5e7`。本地仓库后来做过修改（提交 `1f3b4c0`、`299f302`），行为不同的地方在答案里用「本地版」标出。
> 实践题的参考数据：在 Windows + OpenVINO 2026.5（CPU）上按原版 yolov5 的预处理和后处理逻辑复现、跑 `assets/demo/demo.avi` 得到。Ubuntu 上用 OpenVINO 2024.6 跑，数字可能差几帧，结论不变。
>
> 作者：ClawsGO Science Agent

题目难度：★ 基础（看过代码就该会）、★★ 进阶（要读懂实现）、★★★ 挑战（要发现代码里的坑）。

---

## 第一部分　面试问答题

### A. 文件结构（10 题）

**A1 ★　仓库顶层有哪些目录？各管什么？依赖方向是怎样的？**

参考答案：
- `src/`：13 个上车主程序，每个兵种或调试场景一个 `main`。
- `tasks/`：算法层，分 `auto_aim`（自瞄）、`auto_buff`（打符）、`omniperception`（哨兵全向感知）。
- `io/`：硬件层，包括工业相机、USB 相机、CAN 下位机、串口云台、达妙 IMU、ROS2。
- `tools/`：通用工具，包括日志、绘图、录像、退出、EKF、弹道、数学函数、线程安全队列。
- `calibration/`：5 个标定工具。`tests/`：21 个单项测试程序。
- `configs/`：10 份 yaml。`assets/`：模型和演示录像。

依赖方向单向：`src / tests / calibration → tasks → io + tools`，没有反向依赖。

追问：换一款相机要改哪几层？答：只改 `io/`（新增驱动 + `io/camera.cpp` 工厂里加一个分支）和 yaml，`tasks/` 不用动，因为上层只调用 `camera.read(img, t)`。

---

**A2 ★　`tasks/auto_aim` 下面的主要类按一帧的处理顺序排列，各自做什么？**

参考答案：
1. `YOLO`（`yolo.cpp`）：检测器工厂，按 `yolo_name` 创建 `yolos/` 下的具体实现，输出装甲板列表（四个角点像素坐标、颜色、编号、大小板、置信度）。
2. `Solver`：PnP 解算，把像素角点变成相机系、云台系、世界系坐标。
3. `Tracker`：过滤敌方颜色、选目标、维护状态机，内部调用 `Solver::solve` 并更新 `Target`。
4. `Target`：单个目标的 11 维 EKF，状态是整车中心位置和速度、装甲板角度、角速度、半径和两个修正量。
5. `Aimer`：预测未来位置、选打哪块板、迭代飞行时间、解弹道，输出 `Command{control, shoot, yaw, pitch}`。
6. `Shooter`：根据指令和云台当前位置决定是否开火。

另外：`Detector` 是传统灯条法，`Classifier` 是传统法的数字分类网络；`multithread/` 是异步推理和下发线程，`planner/` 是 MPC。

追问：`YOLO::detect()` 返回的装甲板里有世界坐标吗？答：没有，只有像素坐标。世界坐标是 `Tracker` 在 `set_target` / `update_target` 里调用 `solver_.solve(armor)` 时才算出来的。

---

**A3 ★　`yolos/` 下三套 YOLO 实现有什么区别？现在的配置用的是哪一套？**

参考答案：

| 实现 | 输入尺寸 | 网络直接输出 | 数字怎么来 |
|---|---|---|---|
| `yolov5` | 640×640 | 颜色 4 类 + 编号 9 类（双头） | 网络直接给 |
| `yolov8` | 416×416 | 只有 2 类（颜色） | 另外用 `Classifier`（tiny_resnet）识别数字 |
| `yolo11` | 640×640 | 38 类（颜色和编号合在一起） | 网络直接给 |

10 份 yaml 全部是 `yolo_name: yolov5`。

---

**A4 ★　`assets/` 里的 `.xml` 和 `.bin` 是什么关系？`.onnx` 又是谁用的？**

参考答案：`.xml + .bin` 是 OpenVINO IR 格式，`.xml` 存网络结构，同名 `.bin` 存权重，两个必须放在同一目录。`tiny_resnet.onnx` 是传统法的数字分类器，由 `Classifier` 同时用 OpenCV dnn 和 OpenVINO 各加载一次。`best2-sim.onnx` 和 `standard_fanblade.jpg` 当前代码没有引用。`demo/demo.avi + demo.txt` 是一段录像和对应的每帧时间戳 + 四元数。

---

**A5 ★★　视觉和下位机之间有哪两种通信方式？为什么 MPC 只能走其中一种？**

参考答案：
- `io::CBoard`：CAN，下发帧只有 8 字节，内容是控制位、开火位、yaw、pitch、水平距离（各 2 字节，乘 10000 取整）。
- `io::Gimbal`：串口，帧头 `'S','P'`，结尾 CRC16，下发 yaw/pitch 的位置、速度、加速度。

MPC（Planner）输出的是带速度和加速度前馈的轨迹，8 字节的 CAN 帧放不下，所以只有 `*_mpc` 程序走串口。

---

**A6 ★　`tools/` 里的 `Plotter`、`Recorder`、`Exiter`、`logger` 分别做什么？输出到哪里？**

参考答案：
- `Plotter`：把 JSON 用 UDP 发到 `127.0.0.1:9870`，用 PlotJuggler 的 UDP 接收器看曲线。没开 PlotJuggler 也不报错。
- `Recorder`：录像到 `records/<时间>.avi`，同名 `.txt` 每行是 `t w x y z`（相对开始的秒数 + 四元数）。
- `Exiter`：捕获 Ctrl+C（SIGINT），把主循环的 `exiter.exit()` 置为真，让程序正常析构退出。
- `logger`：spdlog，同时打印到终端和 `logs/<时间>.log`。原版不会自动创建 `logs/` 目录（本地版 `299f302` 已改成自动创建）。

---

**A7 ★　编译后一共有多少个可执行文件？没装 ROS2 时少了哪几个？**

参考答案：顶层 `CMakeLists.txt` 里一共 39 个 `add_executable`：src 13 个、calibration 5 个、tests 21 个。CMake 用 `find_package(... QUIET)` 检查 `ament_cmake`、`rclcpp`、`std_msgs`、`rosidl_typesupport_cpp`、`sp_msgs`，有一个找不到就跳过 7 个：`sentry`、`sentry_bp`、`sentry_debug`、`sentry_multithread`、`publish_test`、`subscribe_test`、`topic_loop_test`，剩 32 个。

追问：`sp_msgs` 是什么？答：队伍自定义的 ROS2 消息包，不在这个仓库里，所以就算装了 ROS2，没有这个包也编不出哨兵程序。

---

**A8 ★★★　CMake 要求必须装 Ceres，那 Ceres 在代码里是干什么用的？**

参考答案：在原版里搜索全部源码，没有一个 `.cpp` / `.hpp` 包含 Ceres 头文件或调用 Ceres。它只出现在 `tasks/auto_buff/CMakeLists.txt` 的 `find_package(Ceres REQUIRED)` 和两个打符程序的链接参数里，是遗留的构建依赖。去掉这几行 CMake 也能编译通过（打符的拟合实际用的是 `tools/ransac_sine_fitter` 和 EKF）。

考察点：会不会用 `grep -rn -i ceres` 自己验证，而不是照着 readme 回答「打符用 Ceres 做拟合」。

---

**A9 ★　`calibration/` 和 `tests/` 都是独立小程序，它们的区别是什么？**

参考答案：`calibration/` 里的程序是**产出参数**的（采图、算内参、算外参、截录像），结果要粘贴进 yaml。`tests/` 里的程序是**验证模块**的，每个只跑一个环节（只开相机、只跑检测、只测 CAN、只测云台响应等），用来排查问题。

---

**A10 ★★　`src/` 里的程序和 `tests/minimum_vision_system`、`tests/auto_aim_test` 有什么本质区别？**

参考答案：
- `src/` 里的程序接真实下位机（CAN 或串口），会下发指令、控制云台，大多数会开火。
- `minimum_vision_system`：接真实相机，姿态来自串口达妙 IMU（写死 `/dev/ttyACM0`、921600 波特率），完整跑检测、跟踪、瞄准、开火判定，但**不下发**，是桌面联调用的。
- `auto_aim_test`：完全离线，读录像 + txt 里的四元数，不需要任何硬件。

---

### B. yaml 参数（22 题）

**B1 ★★　代码是怎么读 yaml 的？缺一个键时会出现什么现象？**

参考答案：没有统一的配置类，每个模块在构造函数里自己 `YAML::LoadFile(config_path)`，只读自己要的键。读法有两种：
- `tools::read<T>(yaml, "key")`（`Camera`、`CBoard`、`Gimbal`、`USBCamera`、`Planner`）：缺键时打印 `[YAML] key not found!` 并 `exit(1)`，一眼能看出缺什么。
- `yaml["key"].as<T>()`（YOLO、Detector、Tracker、Aimer、Shooter、Solver、打符、Decider）：缺键时 yaml-cpp 抛异常，终端只显示 `terminate called after throwing an instance of 'YAML::TypedBadConversion<double>'`、`what(): bad conversion`，**看不出是哪个键**。

追问：遇到 `bad conversion` 怎么排查？答：看程序构造了哪些模块，把这些模块读的键和 yaml 逐个对，或者对照兼容矩阵（见《配置参数与可执行文件详解》第五节）。

---

**B2 ★★　大多数 yaml 里 `min_confidence` 出现了两次，生效的是哪一个？**

参考答案：Ubuntu 22.04 自带 yaml-cpp 0.7.0，解析时两个同名键都会保存，`operator[]` 按顺序查找，**返回第一个**，也就是「神经网络参数」段的那个。现有配置里两处值相同，所以没出过问题；改的时候两处都要改，或者删掉一处。

---

**B3 ★　`enemy_color` 是谁读的？写成 `Red` 会怎样？**

参考答案：`Tracker` 构造函数读，`track()` 一开始就把颜色不等于敌方的装甲板全部删掉。哨兵的 `Decider` 也读一份。判断写的是 `== "red" ? red : blue`，所以只有小写 `red` 是红方，`Red`、`RED` 或拼错都会**静默当成蓝方**。

追问：敌我颜色设反会出现什么现象？答：只跟踪我方车辆；如果场上没有我方车出现在画面里，就表现为什么都不锁定。

---

**B4 ★★　`yolo_name` 和三个 `*_model_path` 是什么关系？多线程程序里有什么额外约束？**

参考答案：单线程路径由 `YOLO` 工厂按 `yolo_name` 创建实现，实现类各自读自己的 `yolov5_model_path` / `yolov8_model_path` / `yolo11_model_path`。多线程检测器 `MultiThreadDetector` 用 `yaml[yolo_name + "_model_path"]` 拼键名找模型，并且把输入写死成 640×640。`yolov8.xml` 的输入是 416×416，所以 `mt_standard`、`mt_auto_aim_debug`、`minimum_vision_system` 不能配 `yolov8`。`yolo_name` 写错会抛 `Unknown yolo name`。

---

**B5 ★★　`device` 填 `GPU` 指什么？它控制哪些模型？**

参考答案：OpenVINO 的设备名，`GPU` 指 Intel 核显或 Intel 独显的插件，与 NVIDIA 无关。它只控制 YOLO 自瞄模型（单线程和多线程两条路径都读）。另外两个模型不受它控制：数字分类器在 `classifier.cpp` 里写死 `"AUTO"`，打符模型在 `yolo11_buff.cpp` 里写死 `"CPU"`。

---

**B6 ★★★　把 `min_confidence` 从 0.8 调到 0.5，远处小目标会多检出来吗？调到 0.3 呢？**

参考答案：`yolov5.hpp` 里写死了 `score_threshold_ = 0.7`，`parse()` 先用它筛候选、做 NMS，之后 `check_name()` 才用 `min_confidence` 筛同一个分数。实际门限是两者中较大的那个：
- 0.8 → 0.5：门限从 0.8 降到 0.7，会多检出一些。
- 0.5 → 0.3：门限都是 0.7，**结果完全一样**。

实测（demo.avi 687 帧，统计至少有一个检测结果的帧数）：0.95 → 107 帧，0.9 → 263 帧，0.8 → 520 帧，0.69 / 0.5 / 0.3 → 都是 585 帧。

追问：真想要 0.7 以下怎么办？答：改代码里的 `score_threshold_`，不是改 yaml。

---

**B7 ★★　`use_traditional: true` 时做了什么？关掉会少检测到目标吗？**

参考答案：只有 yolov5 读这个键。为真时，对每个通过筛选的 YOLO 结果，在框附近重新二值化找灯条，用灯条上下端点替换网络给出的四个角点，让 PnP 更准。精修失败就保留原角点，**不增加也不删除检测结果**。所以关掉它不影响检出数量，影响的是角点精度和 PnP 解算的稳定性。精修用到 `threshold` 和灯条级几何阈值。

---

**B8 ★★　`roi` 和 `use_roi` 怎么用？`width: -1` 是什么意思？有什么坑？**

参考答案：
- `use_roi: true` 时只在 `roi` 矩形里推理，结果角点再加回 `(x, y)` 偏移。所有配置都是 `false`。
- 即使不开 ROI，`roi.x/y/width/height` 和 `use_roi` 这五个键也必须存在，否则构造函数报 `bad conversion`。
- `width/height = -1` 表示取整幅图的宽/高。但代码只替换宽高、不改 `x/y`，所以 `x = 420, width = -1` 会让矩形超出图像，OpenCV 报 `Assertion failed ... roi.x + roi.width <= m.cols` 后崩溃。`-1` 只能配 `x = 0` / `y = 0`。
- 多线程检测器不裁剪图像，但后处理仍然按 `use_roi` 给角点加偏移，所以多线程程序开 ROI 会让所有角点整体错位。

---

**B9 ★　传统灯条法的阈值里，哪些单位是度、哪些是像素、哪些是比值？哪些程序会用到它们？**

参考答案：
- 度（代码里除以 57.3 转弧度）：`max_angle_error`（灯条偏离竖直的角度上限）、`max_rectangular_error`（灯条与两灯条连线的垂直偏差上限）。
- 像素：`min_lightbar_length`。灰度值：`threshold`（0~255 的二值化阈值）。
- 比值：`min/max_lightbar_ratio`（灯条长 ÷ 宽）、`min/max_armor_ratio`（两灯条中心距 ÷ 较长灯条长）、`max_side_ratio`（长灯条 ÷ 短灯条）。

用到它们的：`uav` / `uav_debug` 的主检测器、`camera_detect_test -t` / `detector_video_test -t`、yolov5 的角点精修。另外原版三套 YOLO 的构造函数里都会建一个 `Detector`，所以**只要用 YOLO，这些键和 `classify_model` 就必须存在**（本地版 `1f3b4c0` / `299f302` 删掉了 yolo11、yolov8 里的这个成员）。

---

**B10 ★★　Tracker 有哪几个状态？`min_detect_count`、`max_temp_lost_count`、`outpost_max_temp_lost_count` 分别控制哪个转移？**

参考答案：五个状态：`lost`、`detecting`、`tracking`、`temp_lost`、`switching`（只有哨兵多线程版用）。
- `lost → detecting`：看到目标。
- `detecting → tracking`：连续检测到 `min_detect_count` 帧；中间漏一帧就回到 `lost`。
- `tracking → temp_lost`：漏检一帧。
- `temp_lost → lost`：连续漏检超过 `max_temp_lost_count` 帧；目标是前哨站时用 `outpost_max_temp_lost_count`。
- 写死的规则：两帧间隔超过 0.1 s 直接判 `lost`；EKF 半径不在 0.05~0.5 m、或最近 40% 的更新卡方检验不通过，也判 `lost`。

追问：`detecting` 状态下云台会动吗？答：会。`track()` 只要状态不是 `lost` 就返回目标，Aimer 照常出指令，Shooter 也可能开火。`min_detect_count` 的实际作用是「新目标攒够帧数之前，漏检一帧就丢弃」。

追问：100 fps 下 `max_temp_lost_count: 15` 对应多长时间？答：约 0.15 s。这段时间里 Tracker 输出的是 EKF 预测的位置，照样会瞄准和开火。

---

**B11 ★★　`yaw_offset` 和 `pitch_offset` 的正负号分别让枪口往哪边偏？弹着点偏右下该怎么调？**

参考答案：
- yaw：输出 `yaw = atan2(y, x) + yaw_offset`。世界系 y 轴朝左，所以**正值让枪口向左**。
- pitch：输出 `pitch = -(弹道仰角 + pitch_offset)`，下位机约定 pitch 向上为负，所以**正值让枪口抬高**。
- 弹着点偏右下：加大 `yaw_offset`、加大 `pitch_offset`。单位都是度。
- 打符的 `buff_aimer` 和 MPC 的 `Planner` 也读这两个键，三者共用。

追问：调 offset 之前应先排除什么？答：标定误差。offset 只能补固定方向的偏差，如果偏差随距离变化，多半是内外参或弹速有问题。

---

**B12 ★★★　`comming_angle` 和 `leaving_angle` 是怎么生效的？**

参考答案：本意是小陀螺时只打「转过来」的那块装甲板。但 `aimer.cpp` 里进入普通分支的条件是 `abs(target.ekf_x()[8]) <= 2 && 不是前哨站`。`ekf_x[8]` 是半径，被 Tracker 限制在 0.5 m 以内，这个条件恒成立，所以**非前哨站目标永远走普通分支**（在车心方向 ±60° 内选夹角最小的板并锁定）。前哨站走小陀螺分支，但用的是写死的 70° / 30°。结论：这两个键**对任何目标都没有作用**。疑似本意是 `ekf_x[7]`（角速度）。

考察点：会不会对照 `target.cpp` 开头的 11 维状态定义去核对下标。

---

**B13 ★★　`decision_speed`、`high_speed_delay_time`、`low_speed_delay_time` 怎么配合？`standard3.yaml` 把两个延迟都设成 0，是不是没有做延迟补偿？**

参考答案：目标角速度 `ekf_x[7]` 大于 `decision_speed` 时用高速延迟，否则用低速延迟。预测时刻 = 图像时刻 + 实测处理耗时（`now - t`）+ 延迟。实测耗时是自动补偿的，这两个值只补额外的云台响应和发弹延迟，所以设成 0 表示「没有额外补偿」，不是「没有补偿」。

追问：Aimer 这里有什么小问题？答：比较时没有取绝对值，反向旋转的小陀螺（角速度为负）永远走低速分支。`Planner` 里取了绝对值，没有这个问题。

---

**B14 ★★　Shooter 的四个参数是什么单位？开火要同时满足哪些条件？**

参考答案：`first_tolerance` / `second_tolerance` 单位度，`judge_distance` 单位米，`auto_fire` 是布尔值。目标水平距离小于 `judge_distance` 用 `first_tolerance`，否则用 `second_tolerance`。开火需要同时满足：
1. 本帧指令有效、有目标、`auto_fire` 为真；
2. 本帧指令 yaw 与上一帧指令 yaw 相差小于 2 倍容差（目标没有跳变）；
3. 云台当前 yaw 与上一帧指令 yaw 相差小于容差（云台已经跟上）；
4. 瞄准点有效。

只检查 yaw，不检查 pitch。`ascento.yaml` 把两个容差设成 100°，等于有目标就打。

---

**B15 ★　`gain` 和 `gamma` 有什么区别？`exposure_ms` 的单位是什么？**

参考答案：两者互斥。`camera_name: hikrobot` 时只读 `gain`（海康的增益），`mindvision` 时只读 `gamma`（迈德威视的伽马），缺了对应的键直接 `[YAML] ... not found!` 退出。`exposure_ms` 单位毫秒，驱动里乘 1000 转成微秒交给 SDK。海康驱动把帧率写死为 150 fps，曝光超过约 6.7 ms 时实际帧率会下降，代码不提示。

---

**B16 ★★　`vid_pid` 是用来选择打开哪台相机的吗？**

参考答案：不是。它是十六进制的 `厂商号:产品号`，只用于相机掉线时用 libusb 对 USB 端口做软复位（相当于拔插一次）。两个驱动都只打开枚举到的第一台相机（`pDeviceInfo[0]`），一台电脑接两台同品牌工业相机时无法指定打开哪一台。

---

**B17 ★★　五个标定参数各是什么？哪些是标定程序算出来的，哪个要人工填？**

参考答案：
- `camera_matrix`：内参 `[fx,0,cx, 0,fy,cy, 0,0,1]`，行优先，单位像素。`calibrate_camera` 算出。
- `distort_coeffs`：畸变 `k1,k2,p1,p2,k3`。标定时固定了 k3，所以第五个总是 0。
- `R_camera2gimbal`、`t_camera2gimbal`：相机系到云台系的旋转和平移（米），手眼标定算出。
- `R_gimbal2imubody`：云台系到 IMU 机体系的安装旋转，**要按 IMU 实际安装方向手写**。IMU 轴向和云台一致时是单位阵；demo.yaml 的 `[-1,0,0, 0,-1,0, 0,0,1]` 表示 IMU 绕竖直轴转了 180° 安装。

追问：`R_camera2gimbal` 的理想值为什么是 `[0,0,1, -1,0,0, 0,-1,0]`？答：旋转矩阵的每一列是相机的一个坐标轴在云台系里的方向。相机 x 轴（右）对应云台的 -y（云台 y 朝左），相机 y 轴（下）对应云台 -z，相机 z 轴（前）对应云台 +x，按列排出来就是这个矩阵。

---

**B18 ★★　CAN 的三个 ID 分别是什么方向？下发帧里有什么？有什么数值范围问题？**

参考答案：
- `quaternion_canid`：下位机 → 视觉，四元数 x、y、z、w，各 2 字节有符号整数 ÷ 10000。
- `bullet_speed_canid`：下位机 → 视觉，弹速 ÷ 100、模式（0 空闲、1 自瞄、2 小符、3 大符、4 前哨站）、枪管选择、`ft_angle`。
- `send_canid`：视觉 → 下位机，控制位、开火位、yaw × 10000、pitch × 10000（弧度）、水平距离 × 10000（米）。

范围问题：2 字节有符号整数最大 32767，水平距离乘 10000 后最多只能表示 3.27 m，更远会溢出成负数（本地版 `299f302` 已改成饱和处理）。yaw、pitch 是弧度，±3.27 rad 够用。

---

**B19 ★★　`fire_thresh`、`max_yaw_acc`、`Q_yaw`、`R_yaw` 是给谁用的？单位是什么？**

参考答案：只给 `Planner`（MPC）用，也就是 `standard_mpc`、`auto_aim_debug_mpc`、`planner_test*`。
- `fire_thresh`：**弧度**（这是少数不用度的角度参数）。比较当前往后 20 ms 处「目标轨迹」与「云台规划轨迹」的偏差，小于它才开火。0.0035 rad ≈ 0.2°。
- `max_yaw_acc` / `max_pitch_acc`：角加速度上下限，rad/s²。
- `Q_*`：状态权重 `[角度误差, 角速度误差]`；`R_*`：加速度权重。现有 Q = 9e6、R = 1，几乎只关心跟上角度。

写死的常量：步长 10 ms，窗口 100 步（1 s）。

---

**B20 ★　打符用到哪几个键？**

参考答案：`model`（打符模型路径，固定 CPU 推理）、`fire_gap_time`（两次开火最小间隔，秒）、`predict_time`（在实测耗时之外额外预测的时间，秒），以及与自瞄共用的 `yaw_offset` / `pitch_offset`，还有 `Solver` 的那组标定参数。

---

**B21 ★★★　配置文件里有哪些键代码根本不读，或者读了没用？**

参考答案：
- 完全不读：`yaw_kp`、`yaw_kd`、`pitch_kp`、`pitch_kd`（standard3）；`new_image_width`、`new_image_height`、`new_usb_exposure`（mvs、uav）；`min_spin_speed`（uav）；`detect:` 整块、`aim_time`、`wait_time`、`command_fire_gap`（demo、mvs，旧版打符参数）。
- 读了没用：`comming_angle` / `leaving_angle`（见 B12）；`fov_h` / `fov_v`（Decider 实际用 `new_fov_*`）；YOLO 类读进来的 `threshold`。
- 读了但对这个程序用不到：uav.yaml 里的 `mode`，uav 程序不构造 Decider。

---

**B22 ★★　10 份 yaml 分别对应什么？给一台新步兵建配置，应该从哪份开始改？**

参考答案：`standard3` / `standard4` 是 3、4 号步兵；`sentry` 是哨兵；`uav` 是无人机；`ascento` 推测是轮腿步兵；`demo` 配合 demo 录像离线回放；`mvs` 推测给 `minimum_vision_system`，外参是理想值占位；`example` 是缺键的早期模板；`calibration` 是标定专用；`camera` 是哨兵后置相机（迈德威视）。

新车从 `standard3.yaml` 复制，它的键最全。要改的是：`enemy_color`、相机三项、CAN ID，四个标定项重新标定后替换；`yaw_offset`、`pitch_offset`、两个延迟先置 0，再实弹调。

---

### C. 可执行文件（16 题）

**C1 ★　程序的命令行参数怎么写？`./build/auto_aim_test -c configs/standard3.yaml` 有什么问题？**

参考答案：所有程序都用 OpenCV 的 `cv::CommandLineParser` 解析参数。
- 位置参数直接写。
- 带名字的选项必须写成 `-c=路径` 或 `--config-path=路径`。
- 用空格隔开时，`c` 的值变成字符串 `"true"`，路径被当成位置参数。在 `auto_aim_test` 里，程序会去读一个名为 `true` 的配置文件，yaml-cpp 报 `bad file: true`。录像路径也会变成 `configs/standard3.yaml.avi`。

拿不准时先跑 `-h`：它打印全部参数和默认值，而且在构造任何硬件之前就返回。

---

**C2 ★　哪些程序不接任何硬件就能在笔记本上跑？**

参考答案：`auto_aim_test`、`auto_buff_test`、`detector_video_test`、`planner_test_offline`、`calibrate_camera`、`calibrate_handeye`、`calibrate_robotworld_handeye`、`split_video`。三个 ROS2 话题测试也不需要硬件，但需要 ROS2 环境和 `sp_msgs`。

---

**C3 ★★　`standard` 是步兵上场用的主程序吗？它会开火吗？**

参考答案：不是。它是最简单的主链路，适合学习，不适合上场。原版 `standard.cpp` 里：
- 第 48 行构造了 `Shooter`，但从来没有调用。
- 第 77 行调用 `aimer.aim(...)` 后直接 `cboard.send(command)`。Aimer 返回的 `shoot` 恒为 false。
- 读了 `cboard.mode`，但只打印日志，没有打符分支。

所以 `standard` **只控制云台，不开火**，任何模式下都在自瞄。真正上场的步兵程序是 `mt_standard`。

---

**C4 ★★　`mt_standard` 有几个线程？各做什么？原版在前哨站模式下会怎样？**

参考答案：有三个线程。
1. 采集线程：只在自瞄模式下取图，交给 `MultiThreadDetector` 做异步推理（OpenVINO THROUGHPUT 模式）。
2. 主线程：取推理结果，做后处理、PnP、跟踪。小符、大符模式下，打符也在主线程里同步跑。
3. `CommandGener` 线程：每 2 ms 取最新目标，做瞄准和开火判定，然后下发。目标超过 0.2 s 没有更新就停止下发。

原版主线程只有「自瞄」和「打符」两个分支，其余模式走第 131 行的 `else continue;`。所以**前哨站模式（mode = 4）什么都不做**。采集线程在非自瞄模式下同样 `continue` 空转，会占满一个 CPU 核。本地版 `299f302` 已经把前哨站并入自瞄分支。

---

**C5 ★　哪些程序会实弹开火？名字带 debug 的会不会？**

参考答案：
- 会开火：`mt_standard`、`standard_mpc`、`mt_auto_aim_debug`、`auto_aim_debug_mpc`、`auto_buff_debug`、`auto_buff_debug_mpc`、`uav`、`uav_debug`、四个 `sentry*`。
- `gimbal_test` 加 `-f` 时开火，`fire_test` 专门测开火，`planner_test` 可能开火。
- `gimbal_response_test` 只动云台不开火，`standard` 只瞄不打。

`mt_auto_aim_debug` 和 `uav_debug` 名字里有 debug，但 Shooter 照常工作，**会实弹开火**。运行前要确认枪口方向没有人，必要时断开摩擦轮电源。

---

**C6 ★　`./build/cboard_test` 不带参数直接跑会怎样？带上正确的配置后一直停在 `Waiting for q...`，说明什么？**

参考答案：
- 不带参数：默认配置是 `configs/standard.yaml`，这个文件不存在，程序直接报 `bad file` 退出。必须手动传 `configs/standard3.yaml` 这类配置。
- 停在 `Waiting for q...`：`CBoard` 的构造函数会一直阻塞，直到收到 2 帧四元数。可能的原因有：CAN 接口没有 up、`can_interface` 名字不对、`quaternion_canid` 和电控的约定不一致、下位机没有发数据。可以先用 `candump can0` 看总线上有没有 `0x100` 帧。

---

**C7 ★★　给一台新车做标定，按什么顺序用哪几个程序？每一步的结果写到哪里？**

参考答案：
1. `capture`：实时显示画面和 IMU 姿态，按 `s` 保存 `N.jpg + N.txt`（四元数，wxyz 顺序），默认存到 `assets/img_with_q`。采图时标定板固定不动，只转云台。
2. `calibrate_camera -c=configs/calibration.yaml`：读取圆点板图片，输出 `camera_matrix`、`distort_coeffs` 和重投影误差。每张图都要按任意键继续。
3. 把内参贴进配置。`calibration.yaml` 原本没有 `camera_matrix`，不贴的话第 4 步会失败。
4. `calibrate_handeye` 或 `calibrate_robotworld_handeye`：输出 `R_camera2gimbal`、`t_camera2gimbal`。后者还会给出标定板的位置。
5. 把四个标定项贴进车的配置，用 `handeye_test` 验证：转动云台时，虚拟的地面网格应该钉在地上不动。`handeye_test` 需要的 `height`、`grid_num`、`grid_size`、`delay` 四个键要自己补。

---

**C8 ★★★　`gimbal_response_test -c=0.5` 里的 `-c` 是什么？**

参考答案：在这个程序里，`-c` 是三角波周期（单位秒，默认 0.2），**不是配置路径**。配置用位置参数传。其他选项：
- `-m=` 选波形：`triangle_wave`、`step` 或 `circle`。
- `-a=` 是幅值，单位度。
- `-x=yaw` 或 `-x=pitch` 只对三角波有效。

这个程序的用途是对比指令角和实际角，用来调下位机的 PID、估计响应延迟。

考察点：不能想当然地以为所有程序的 `-c` 都是配置路径。

---

**C9 ★★　`auto_aim_test` 每一帧做了什么？和上车程序相比做了哪些简化？画面上的绿框和红框是什么？**

参考答案：每一帧的流程：
1. 从 `.avi` 读一张图，从 `.txt` 读一行 `t w x y z`。
2. 用这个四元数调用 `solver.set_R_gimbal2world`。
3. 依次调用 `yolo.detect`、`tracker.track`、`aimer.aim(targets, timestamp, 27, false)`。

和上车程序相比的简化：
- 弹速写死为 27 m/s。
- `to_now = false`，处理耗时固定按 5 ms 算，再加上配置里的延迟。
- 开火判断简化成三个条件：有目标、瞄准点有效、指令 yaw 与上次相差小于 2°。没有用 Shooter。
- 不下发任何指令。

画面说明：
- 绿色四边形：根据 EKF 状态推算出的整车所有装甲板，重投影到图像上。
- 红色四边形：Aimer 选中的瞄准点。
- 左上角：指令的 yaw、pitch（单位度）和 shoot 标志。
- 另有一个 `detection` 窗口，因为 `YOLO` 默认以调试模式构造。曲线数据发给 PlotJuggler。

---

**C10 ★★　`auto_aim_test` 和 `detector_video_test` 的录像路径写法有什么不同？为什么？**

参考答案：
- `auto_aim_test` 的位置参数**不带扩展名**，例如 `assets/demo/demo`。程序自己拼出 `.avi` 和 `.txt` 两个路径，因为它需要每帧的四元数。
- `detector_video_test` 只做检测，不需要姿态，位置参数是**带扩展名**的 `.avi` 完整路径。

另外，`detector_video_test` 的默认配置是 `sentry.yaml`，加 `-t` 改用传统灯条法做全图检测。它同时构造了 `Detector` 和 `YOLO`，所以两套参数都必须齐全。

---

**C11 ★★★　用 `-s=300` 让 `auto_aim_test` 从第 300 帧开始回放 demo，画面和姿态对得上吗？**

参考答案：对不上。程序用 `video.set(CAP_PROP_POS_FRAMES, 300)` 跳帧，同时把 txt 读掉 300 行。但 `demo.avi` 是 MJPG 编码，没有 idx1 索引，OpenCV 无法定位到指定帧，`set` 不起作用。结果是视频仍然从第 0 帧开始，txt 却从第 300 行开始，图像和姿态错开了 300 帧。

另一个问题：`demo.avi` 实际能解出 687 帧，`demo.txt` 只有 620 行。第 620 帧以后 txt 已经读完，时间戳和四元数都无效，后面的跟踪结果不可信。

---

**C12 ★★★　原版 `split_video` 加 `-s=` 截取录像时，输出的 txt 有什么问题？拿 demo 截取时视频又有什么问题？**

参考答案：
- txt 的问题：跳过前 N 行时用的是 `text >> t >> w >> x >> y >> z`，读完后流停在第 N 行的换行符之前。主循环改用 `getline` 读，第一次只读到这个换行符，得到一个空行。于是输出 txt 的第一行是空的，之后每一行都比视频晚一帧。本地版 `299f302` 已经改成统一用 `getline`。
- 视频的问题：它和 C11 一样依赖 `video.set` 跳帧。对 demo.avi 来说跳帧不起作用，输出视频总是从原视频的第 0 帧开始。这一点本地版还没有修。

---

**C13 ★★　`uav` 和其他主程序在检测上有什么不同？`uav_debug` 浪费了什么？**

参考答案：`uav` 的自瞄和前哨站模式都用**传统灯条法** `Detector`，不用 YOLO，因此传统阈值和 `classify_model` 是它的主要参数。Detector 默认处于调试模式，每帧调用 `imshow` 却没有 `waitKey`，所以需要显示环境。`uav_debug` 额外构造了一个 YOLO，但从来不用，白白多加载一次模型。

---

**C14 ★★　四个 `sentry*` 程序分别用在什么场景？为什么没装 ROS2 就编译不出来？**

参考答案：
- `sentry`：主相机负责自瞄。目标丢失时，轮流查看左 USB、右 USB 和后置迈德威视三路副相机，发现敌人就把云台转过去。
- `sentry_bp`：去掉两路 USB 相机，目标丢失时只看后置相机。
- `sentry_debug`：在 `sentry` 基础上加可视化，并且只保留导航指定的目标。
- `sentry_multithread`：4 路 USB 相机各开一个线程、各加载一份 YOLO。Tracker 多了一个 `switching` 状态。

这四个程序都要和导航通信：发布 `auto_aim_target_pos`，订阅 `enemy_status` 和 `autoaim_target`。后两个话题用的是 `sp_msgs` 自定义消息，所以必须有 ROS2 和 `sp_msgs`。

---

**C15 ★★　`planner_test_offline` 和 `planner_test` 有什么区别？调 MPC 参数时应该先用哪个？**

参考答案：两个程序都会构造一个虚拟目标（`-d=` 是距离，单位米；`-w=` 是角速度，单位 rad/s），每 10 ms 跑一次 MPC。
- `planner_test_offline`：只把 `target_yaw`、`plan_yaw`、`plan_yaw_vel`、`plan_yaw_acc` 等数据发给 PlotJuggler，不接硬件。
- `planner_test`：把规划出的轨迹真的发给串口云台，可能开火。

应该先用离线版，把 `max_*_acc`、`Q_*`、`R_*` 调到曲线合理，再上云台验证。

---

**C16 ★★　`standard_mpc` 能在没有显示器的机器上跑吗？它会在硬盘上留下什么？**

参考答案：原版不能。YOLO 以调试模式构造，会调用 `imshow`，没有显示环境时报错退出。即使有显示器，窗口也不会刷新，因为主循环里没有 `waitKey`。

它还会**无条件录像**到 `records/`。`sentry_multithread` 也一样。长时间运行要注意磁盘空间。

---

### D. 综合场景题（7 题）

**D1 ★★　在车上（相机、CAN 都已连好）用 `sentry.yaml` 跑 `mt_standard`，启动就报 `terminate called after throwing an instance of 'YAML::TypedBadConversion<std::string>'`，`what(): bad conversion`。怎么定位？**

参考答案：
1. 这个异常来自 `yaml["key"].as<T>()` 读到了不存在的键。模板参数是 `std::string`，说明缺的是一个字符串类型的键。
2. 列出 `mt_standard` 构造的模块：Camera、CBoard、MultiThreadDetector、Solver、Tracker、Aimer、Shooter，以及打符用的 Buff_Detector、Solver、Aimer。
3. 逐个对照。`sentry.yaml` 缺打符段的 `model`（字符串类型，由 `yolo11_buff.cpp:10` 读取），也缺 `fire_gap_time` 和 `predict_time`。
4. 解决办法：从 `standard3.yaml` 复制打符段，或者直接改用 `standard3.yaml`。

追问：如果报的是 `[YAML] xxx not found!` 呢？答：那是 `tools::read` 读的键，涉及 Camera、CBoard、Gimbal、USBCamera、Planner。报错里直接带键名。

---

**D2 ★★　用 `auto_aim_test` 跑 demo，`detection` 窗口里有检测框，但 `reprojection` 窗口里始终没有绿框和红框，指令一直是 `command is 0`。最可能是哪个参数出了问题？**

参考答案：
- 有检测框，说明 YOLO 正常。没有绿框，说明 Tracker 没有输出目标。
- 最先查 `enemy_color`。demo 里的装甲板都是蓝色的，设成 `red` 时，Tracker 第一步就把所有蓝板删掉了。实测设成 red 后，687 帧里能留给 Tracker 的装甲板是 0。
- `min_detect_count` 设得很大不会造成「始终没有框」，因为 `detecting` 状态也会输出目标。它造成的现象是绿框断断续续。

---

**D3 ★★★　回放 demo 时，同一块装甲板在检测窗口里一会儿标成 sentry，一会儿标成 two 或 outpost，跟踪也跟着断开。为什么标签跳变会导致目标丢失？**

参考答案：
- Tracker 在 `tracking` 状态下，只用**名字和大小板类型都与当前目标相同**的装甲板来更新 EKF（原版 `tracker.cpp:273`）。
- 标签一变，这一帧就算「没找到」，状态进入 `temp_lost`。如果之后一直是新标签，超过 `max_temp_lost_count` 帧后判为丢失，再用新名字重新建立目标。
- 实测 demo 里相邻两帧标签变化约 69 次。
- 可选的改进：提高 `min_confidence` 减少错标，代价是检出率下降；或者对数字识别结果做多帧投票。

demo 里另外两种让跟踪断开的原因：
- 两帧时间戳间隔超过 0.1 s 时直接判丢失。demo 里有 9 处时间戳断档，最大的一处 172.6 s。
- EKF 半径跑出 0.05~0.5 m 的范围，或者最近一个窗口内 40% 以上的更新没通过卡方检验。

---

**D4 ★★　实弹测试发现：2 m 处能打中心，5 m 处明显偏低。应该改 `pitch_offset` 吗？**

参考答案：优先不改。固定的 `pitch_offset` 在所有距离上补同样的角度，只适合补「各个距离都往同一方向偏同样角度」的误差。偏差随距离增大时，应该先查：
- 弹速：下位机上报的弹速是否准确。上报值低于 14 m/s 时，Aimer 会当成 23 m/s 处理。
- 弹道模型：`trajectory.cpp` 用的是不计空气阻力的抛物线，g = 9.7833，远距离会算得偏低。
- 标定：内参、外参，以及 `R_gimbal2imubody` 是否写对。

---

**D5 ★★　战队换了一台 1280×1024 的相机，内外参都重新标定了，却发现 Tracker 总是优先选画面右下方的装甲板。为什么？**

参考答案：原版 `tracker.cpp:54` 把画面中心写死成 `(1440/2, 1080/2) = (720, 540)`，选目标时按装甲板中心到这个点的距离排序。1280×1024 画面的真实中心是 (640, 512)，写死的点偏右下，所以 Tracker 偏好右下方的板。本地版已经改成：配置里有 `image_width` 和 `image_height` 时，从配置读取画面中心。

---

**D6 ★★　步兵切到前哨站模式（mode = 4）后，`mt_standard` 的云台不动，另一台跑 `uav` 的车在同样模式下却正常。为什么？**

参考答案：原版 `mt_standard` 的主线程只处理自瞄和打符两种模式，前哨站模式落进了 `else continue;`。`uav` 的分支写的是「自瞄或前哨站都走自瞄链路」。本地版已修复。

考察点：能否从 `mode` 的取值（0 空闲、1 自瞄、2 小符、3 大符、4 前哨站）出发，找到程序里对应的分支。

---

**D7 ★★★　有人说「把 `comming_angle` 改成 30° 就能让小陀螺时只打正面」。你怎么验证这个说法？**

参考答案：
1. 找到用 `comming_angle_` 的地方：只在 `aimer.cpp` 的小陀螺分支里。
2. 看进入这个分支的条件：`abs(ekf_x()[8]) <= 2 && 不是前哨站` 不成立时才进入。
3. 查 `target.cpp` 开头的状态定义：下标 8 是半径 r。
4. 查 `Target::diverged()`：r 不在 0.05~0.5 m 时判为发散，Tracker 会丢弃目标。所以 r 总是 ≤ 2，非前哨站目标永远走普通分支。
5. 前哨站走的是小陀螺分支，但用的是写死的 70° / 30°，同样不读这个键。

结论：改了没有任何效果。实验验证见实践题 P8。

---

## 第二部分　操作实践题

### 通用约定

- 所有命令都在仓库根目录 `sp_vision_25/` 下执行。配置和模型都是相对路径，换目录运行会找不到文件。
- 做实验时不要改 `configs/` 里的原文件，先复制一份：`cp configs/demo.yaml /tmp/exp.yaml`，再用 `-c=/tmp/exp.yaml` 传入。
- 需要看曲线的题目，先打开 PlotJuggler：Streaming → UDP Server，端口 9870，消息协议选 JSON。
- 需要改代码的题目，改完后执行 `cmake --build build -j` 重新编译。做完用 `git stash` 或 `git checkout -- <文件>` 还原。
- 参考结果由 ClawsGO Science Agent 复现原版 yolov5 的前处理和后处理得到（CPU 推理）。Ubuntu 上用 OpenVINO 2024.6 或 GPU 推理时，帧数可能差几帧，结论不变。

---

### P1 ★　命令行参数的坑（5 分钟）

**步骤**
1. 依次执行 `./build/auto_aim_test -h`、`./build/detector_video_test -h`、`./build/gimbal_response_test -h`、`./build/standard -h`，记下每个程序的配置是用位置参数传，还是用 `-c=` 传，以及默认值是什么。
2. 执行 `./build/auto_aim_test -c configs/demo.yaml`（注意是空格）。
3. 执行 `./build/auto_aim_test -c=configs/demo.yaml`。

**应观察到**
- 第 1 步：`auto_aim_test` 和 `detector_video_test` 用 `-c=`；`gimbal_response_test` 的 `-c` 是周期（默认 0.2）；`standard` 用位置参数，默认 `configs/standard3.yaml`。
- 第 2 步：报 `bad file: true` 后退出。
- 第 3 步：正常开始回放。

**评分要点**：能说清第 2 步失败的原因：`-c` 的值变成了 `"true"`，路径被当成了位置参数。

---

### P2 ★　跑通离线自瞄并解读输出（15 分钟）

**步骤**
1. 执行 `./build/auto_aim_test`（默认 `-c=configs/demo.yaml`、录像 `assets/demo/demo`），同时打开 PlotJuggler。
2. 观察终端日志、`detection` 窗口和 `reprojection` 窗口。
3. 在 PlotJuggler 里拖出 `armor_num`、`gimbal_yaw`、`cmd_yaw`、`w`（目标角速度）、`r`（半径）几条曲线。
4. 按 `q` 退出。

**应观察到**
- 每帧一行日志 `[帧号] yolo: x ms, tracker: x ms, aimer: x ms`。
- 不时出现 `[Tracker] Large dt: x.xxxs` 警告。demo 里有 9 处时间戳断档，Tracker 处于非 lost 状态时遇到断档才会打印。
- `detection` 窗口画出装甲板的四个角点、颜色、编号和置信度。`reprojection` 窗口有目标时画绿框（整车装甲板重投影）和红框（瞄准点）。
- 目标是手持的蓝色装甲板，`r` 曲线应稳定在 0.05~0.5 m 之间。

**评分要点**
- 能指出 3 个窗口和日志各自来自哪个模块：`detection` 来自 YOLOV5 的调试画面，`reprojection` 由 auto_aim_test 自己绘制，日志由 auto_aim_test 打印，警告来自 Tracker。
- 能说出绿框和红框的含义。
- 能解释为什么 `cmd_yaw` 有时会突然跳变：跟踪重置或切换了目标。

---

### P3 ★★　置信度阈值实验：验证 0.7 的硬下限和重复键（25 分钟）

**准备**：给 `tests/auto_aim_test.cpp` 加一个计数器，统计「YOLO 至少检出一个装甲板」的帧数。计数必须放在 `tracker.track` **之前**，因为 `track` 会通过引用修改 `armors`，把非敌方颜色的板删掉：

```cpp
// 在 for 循环前
int frames = 0, frames_with_armor = 0;

// 在 auto armors = yolo.detect(img, frame_count); 之后
frames++;
if (!armors.empty()) frames_with_armor++;

// 在 return 0; 之前
fmt::print("frames={} with_armor={}\n", frames, frames_with_armor);
```

为了跑得快一些，可以把 `cv::waitKey(30)` 临时改成 `cv::waitKey(1)`。

**步骤**
1. 复制 `demo.yaml` 到 `/tmp/exp.yaml`。**两处** `min_confidence` 同时改成下表的值，每个值跑完整段录像，记下 `with_armor`。
2. 重复键实验：第一处 `min_confidence` 改成 0.95，第二处改成 0.3，跑一次；再反过来（第一处 0.3、第二处 0.95）跑一次。

**参考结果**（完整录像 687 帧）

| 第一处 `min_confidence` | 有检测的帧数 | 占比 |
|---|---|---|
| 0.95 | 107 | 15.6% |
| 0.9 | 263 | 38.3% |
| 0.8（默认） | 520 | 75.7% |
| 0.69 | 585 | 85.2% |
| 0.5 | 585 | 85.2% |
| 0.3 | 585 | 85.2% |

- 0.69、0.5、0.3 三个值的结果完全一样，因为 `yolov5.hpp` 里写死的 `score_threshold_ = 0.7` 先把分数低于 0.7 的候选筛掉了。
- 重复键实验：「0.95 在前」得到 107 帧，「0.3 在前」得到 585 帧。说明生效的是**第一处**。
- 默认 0.8 时，每帧检出数分布为 {0 个: 167 帧, 1 个: 435 帧, 2 个: 80 帧, 3 个: 5 帧}，置信度中位数约 0.90。

**评分要点**
- 能从数据中发现 0.7 以下无变化，并在代码里找到原因（`yolov5.hpp:33` 和 `parse()` 中的 sigmoid 筛选）。
- 能用重复键实验证明 yaml-cpp 取第一个同名键。
- 计数位置正确，放在 `track` 之前。放在之后的话，统计的是「敌方颜色装甲板」，数字会小一些（0.8 时约 494 帧有蓝板）。

---

### P4 ★　敌方颜色（10 分钟）

**步骤**
1. `/tmp/exp.yaml` 里把 `enemy_color` 改成 `"red"`，跑 `auto_aim_test`。
2. 改成 `"Red"`（首字母大写），再跑一次。
3. 改回 `"blue"`，对比。

**应观察到**
- `"red"`：`detection` 窗口照常有蓝色装甲板的框，但 `reprojection` 窗口全程没有绿框和红框，指令一直是 `command is 0`。复现统计：687 帧里红色装甲板为 0。
- `"Red"`：和 `"blue"` 表现一样，正常跟踪蓝板。因为代码只判断 `== "red"`，其余字符串一律当成蓝方。

**评分要点**：能说明颜色过滤发生在 `Tracker::track()` 的第一步（`tracker.cpp:43`），检测阶段不过滤颜色；能指出大小写问题是静默的，没有任何报错。

---

### P5 ★★　ROI 实验（15 分钟）

**步骤**
1. `/tmp/exp.yaml` 里设 `use_roi: true`，`roi` 保持 `x: 420, y: 50, width: 600, height: 600`，用 P3 的计数器跑一遍。
2. 把 `width` 改成 `-1`，`x` 保持 420，再跑。
3. 把 `x` 改成 0、`width` 保持 -1，再跑。

**参考结果**
- 第 1 步：有检测的帧数从 520 降到 **283**（41.2%）。目标走出中间那块 600×600 区域后就检测不到了。检测框仍画在原图的正确位置，因为后处理加回了 ROI 偏移。
- 第 2 步：第一帧就崩溃，报 OpenCV 断言 `Assertion failed (0 <= roi.x && 0 <= roi.width && roi.x + roi.width <= m.cols ...)`。代码把 -1 替换成图像宽度 1440，但没有改 `x`，420 + 1440 超出了图像。
- 第 3 步：等价于不裁剪宽度，只裁高度 50~650 这一段。

**评分要点**：能解释 `-1` 的含义和限制；能说出 ROI 键即使不用也必须存在；能说出多线程检测器开 ROI 会让角点整体错位（不裁剪图像，后处理却加了偏移）。

---

### P6 ★★　缺键报错的两种形式（10 分钟）

**步骤**
1. 复制 `demo.yaml` 到 `/tmp/miss1.yaml`，删除 `min_detect_count` 这一行，执行 `./build/auto_aim_test -c=/tmp/miss1.yaml`。
2. 复制 `demo.yaml` 到 `/tmp/miss2.yaml`，删除 `fire_thresh` 这一行，执行 `./build/planner_test_offline /tmp/miss2.yaml`。
3. 用 `./build/planner_test_offline configs/sentry.yaml` 再试一次。

**应观察到**
- 第 1 步：`terminate called after throwing an instance of 'YAML::TypedBadConversion<int>'`，`what(): bad conversion`，看不出缺的是哪个键。
- 第 2 步：`[YAML] fire_thresh not found!` 后退出。
- 第 3 步：sentry.yaml 没有 MPC 段，同样报 `[YAML] ... not found!`。报出来的是 Planner 构造函数里第一个缺失的键。

**评分要点**：能说出两种读法分别对应哪些模块；能从 `TypedBadConversion<int>` 的模板参数缩小范围（Tracker 的三个计数键都是 int）。

---

### P7 ★★　Tracker 状态机参数（20 分钟）

**准备**：在 `auto_aim_test.cpp` 的 `tracker.track(...)` 之后加一行，把状态打印到日志里：

```cpp
tools::logger()->info("[{}] state: {}", frame_count, tracker.state());
```

**步骤**：分别用下面四组参数跑 demo 的前 300 帧（`-e=300`），用 `grep -c tracking`、`grep -c lost` 等命令统计各状态的帧数。

| 组 | `min_detect_count` | `max_temp_lost_count` |
|---|---|---|
| A（默认） | 5 | 15 |
| B | 1 | 15 |
| C | 50 | 15 |
| D | 5 | 0 |

**应观察到（定性）**
- B：几乎看不到 `detecting`，一检测到就进入 `tracking`。
- C：`detecting` 状态很多，只要中间漏检一帧就回到 `lost`，很少能进入 `tracking`。但 `detecting` 状态下绿框照样出现。
- D：`temp_lost` 只持续 1 帧就变成 `lost`，绿框随漏检频繁消失。
- 所有组在时间戳断档处都会出现 `Large dt` 警告，随后变为 `lost`。

**评分要点**：能对照 `state_machine()` 解释每组的结果；能说明 `detecting` 状态也会输出目标；能说出 `max_temp_lost_count` 期间输出的是 EKF 预测的位置。

---

### P8 ★★★　用实验证明 `comming_angle` 不生效（20 分钟）

**准备**：在 `auto_aim_test.cpp` 里，在 `aimer.aim(...)` 之后把每帧的指令写到标准输出：

```cpp
fmt::print("CMD {} {} {:.4f} {:.4f}\n", frame_count, command.control, command.yaw * 57.3, command.pitch * 57.3);
```

**步骤**
1. `cp configs/demo.yaml /tmp/a.yaml`，用它跑完整段录像：`./build/auto_aim_test -c=/tmp/a.yaml | grep CMD > a.txt`。后两步各复制一份再改（`/tmp/b.yaml`、`/tmp/c.yaml`）。
2. 把 `comming_angle` 改成 0、`leaving_angle` 改成 179，跑一遍保存为 `b.txt`。
3. 把 `yaw_offset` 从 -1 改成 0（其他恢复默认），跑一遍保存为 `c.txt`。
4. 分别执行 `diff a.txt b.txt` 和 `diff a.txt c.txt`。

**应观察到**
- `a.txt` 和 `b.txt` **完全一样**：`comming_angle`、`leaving_angle` 对 demo 没有任何影响。
- `c.txt` 里每个 `control = 1` 的帧，yaw 都比 `a.txt` 大 1.0°，pitch 不变。

`auto_aim_test` 用的是录像里的时间戳，`to_now = false`，每次运行结果可以复现，所以能直接 diff。

**评分要点**：能结合 B12 从代码层面解释原因（`ekf_x()[8]` 是半径，不是角速度）；能用对照组（第 3 步）证明实验方法本身有效。

---

### P9 ★★　跳帧陷阱（10 分钟）

**步骤**
1. 执行 `./build/auto_aim_test -e=5`，截图第 0 帧的画面。
2. 执行 `./build/auto_aim_test -s=300 -e=305`，对比显示的第一帧画面和 `gimbal yaw` 读数。

**应观察到**：第 2 步显示的画面和第 1 步**相同**，都是录像的第 0 帧，但 `gimbal yaw` 读数不同，因为四元数取自 txt 的第 300 行。

**评分要点**：能说出原因：demo.avi 是没有索引的 MJPG，`CAP_PROP_POS_FRAMES` 定位无效。能给出正确做法：先截出一段新录像，或者从头播放、跳过前 N 帧的处理（例如在循环里 `if (frame_count < N) continue;`，`continue` 之前要照常读视频和 txt）。

---

### P10 ★★　截取录像（15 分钟）

**步骤**
1. 执行 `./build/split_video assets/demo/demo -s=100 -e=200 -p=/tmp/clip`。
2. 执行 `wc -l /tmp/clip.txt`、`head -2 /tmp/clip.txt`，和 `sed -n 100,101p assets/demo/demo.txt` 对比。
3. 用 `./build/auto_aim_test /tmp/clip` 回放截出的片段。

**应观察到（原版）**
- `clip.txt` 共 101 行，第一行是**空行**，第二行是 demo.txt 的第 101 行。
- `clip.avi` 的内容是原视频的第 0~100 帧，不是第 100~200 帧，原因同 P9。
- 用 `auto_aim_test /tmp/clip` 回放时，空行本身不会报错，因为 `>>` 会跳过空白。但视频是原片第 0~100 帧，姿态却是 demo.txt 第 101~200 行，两者对不上；txt 又比视频少一行，最后一帧读到的时间戳和四元数无效。

本地版 `299f302` 修好了空行，但视频仍然从第 0 帧开始。

**评分要点**：能定位到 `text >>` 和 `getline` 混用的问题；能指出 `-p=` 一定要给，因为默认的 `records/Big/...` 目录多半不存在，`VideoWriter` 打开失败时不报错。

---

### P11 ★★　传统灯条法和阈值（15 分钟）

**步骤**
1. 执行 `./build/detector_video_test -c=configs/demo.yaml -t assets/demo/demo.avi`，观察 `binary_img` 和 `detection` 两个窗口。
2. 把 `threshold` 分别改成 50 和 250，再跑。
3. 去掉 `-t` 再跑一次，对比 YOLO 的检测结果。

**应观察到（定性）**
- `threshold: 50`：二值图里大片背景变白，灯条连成块，误检增多或几何检查失败。
- `threshold: 250`：只剩最亮的灯条中心，灯条变短，低于 `min_lightbar_length` 时检测不到。
- 运行期间 `patterns/` 目录会多出图片：传统法把「名字有效但置信度不够」的数字图案存下来，用来迭代分类器。

**评分要点**：能说出 `threshold` 在二值化里的作用；能说明 `-t` 模式下 YOLO 仍然会被构造（加载模型、要求 YOLO 键齐全）；能把 `patterns/` 的来源追到 `detector.cpp:255`。

---

### P12 ★★　MPC 离线调参（20 分钟）

**步骤**
1. 执行 `./build/planner_test_offline configs/demo.yaml -d=3 -w=5`，在 PlotJuggler 里画出 `target_yaw` 和 `plan_yaw`、`plan_yaw_acc`。
2. 把 `max_yaw_acc` 从 50 改成 10，再跑。
3. 把 `-w=` 改成 10，再跑。

**应观察到（定性）**
- 默认参数：`plan_yaw` 基本贴合 `target_yaw`，但装甲板切换处有跳变，`plan_yaw_acc` 在跳变处冲到 ±50 rad/s²。
- `max_yaw_acc: 10`：`plan_yaw_acc` 被限制在 ±10，跳变处跟不上，`plan_yaw` 明显滞后。
- 角速度加大后，单位时间内的切换次数增多，跟不上的时段变长。

**评分要点**：能说出 `Q`、`R`、`max_acc` 各自的作用；能说明 `-d=`、`-w=` 构造的是虚拟目标，不接任何硬件；能指出 `fire_thresh` 的单位是弧度。

---

### P13 ★　结构摸底（10 分钟，纯命令行）

**题目**：只用 `grep`、`find`、`wc` 回答下面几个问题，并写出所用的命令。
1. 顶层 CMake 一共生成多少个可执行文件？
2. `enemy_color` 被哪几个源文件读取？
3. Ceres 在哪些文件里出现？
4. 哪些模块用 `tools::read` 读配置？

**参考命令和答案**
1. `grep -c "add_executable" CMakeLists.txt` → 39。
2. `grep -rn '"enemy_color"' tasks io tools src tests` → `tasks/auto_aim/tracker.cpp` 和 `tasks/omniperception/decider.cpp`。
3. `grep -rni ceres --include=*.txt --include=*.cpp --include=*.hpp .` → 只在两个 `CMakeLists.txt` 里，代码中没有使用。
4. `grep -rln "tools::read" io tasks` → camera、cboard、gimbal、usbcamera、planner 这几个模块（本地版的注释里还会匹配到 `mindvision.hpp`，它并不调用）。

**评分要点**：命令正确、结论正确；能根据第 3 题的结果说出 Ceres 是遗留依赖。

---

## 附录 A　建议的考核组卷

| 环节 | 时长 | 内容 |
|---|---|---|
| 口试 | 20 分钟 | A 组 2 题、B 组 4 题（含至少 1 道 ★★★）、C 组 3 题、D 组 1 题，每题追问 1 个 |
| 上机 | 60 分钟 | 必做 P1、P2、P3；P4~P13 中抽 2 道 |
| 评分 | — | 口试 40 分；上机 60 分，每道题按「操作正确 / 现象描述准确 / 能定位到代码行」三档给分 |

## 附录 B　原版与本地版的差异（答题时要说明以哪个版本为准）

| 位置 | 原版 `bd9f5e7` | 本地版 `299f302` |
|---|---|---|
| `tools/logger.cpp` | 不创建 `logs/` 目录 | 自动创建 |
| `src/mt_standard.cpp` | 前哨站模式空转 | 并入自瞄分支 |
| `calibration/split_video.cpp` | 输出 txt 首行为空、错一行 | 统一用 `getline`，但 `video.set` 跳帧问题仍在 |
| `tasks/auto_aim/tracker.cpp` | 画面中心写死 720,540 | 配置里有 `image_width/height` 时从配置读 |
| `io/cboard.cpp` | 水平距离超过 3.27 m 溢出 | 饱和处理 |
| `yolov8` / `yolo11` | 构造时建一个用不到的 `Detector` | 删除了这个成员 |
| `tasks/auto_aim/aimer.cpp` | `ekf_x()[8] <= 2`，`comming_angle` 不生效 | **未修改** |
| `yolov5.hpp` | `score_threshold_ = 0.7` | **未修改** |

---

ClawsGO Science Agent
