// ============================================================================
// buff_solver.cpp —— 能量机关解算实现
//
// 核心只有一次 solvePnP（IPPE），前后各一趟坐标变换：
//   buff → camera → gimbal → world
// 和 auto_aim::Solver 的三段式一模一样，只是多了「圆盘自身的朝向」这一层。
//
// 最有意思的是：**只需要 4 个角点**就能解出 target 扇叶的完整位姿，
// 因为 buff 坐标系已经把 target 固定在 (0,0,0.7) 了——
// 解出来的旋转矩阵天然就是「圆盘相对世界的朝向」。
// ============================================================================

#include "buff_solver.hpp"
namespace auto_buff
{
// 绕 x 轴旋转 angle 的矩阵（x 是圆盘法向，所以扇叶在这个平面里转）。
// 注意这里用 float（cv::Matx33f），而其他计算多用 double。
// 对 0.001 量级的角度精度影响很小，但确实是一次不必要的降精度。
cv::Matx33f Solver::rotation_matrix(double angle) const
{
  return cv::Matx33f(
    1, 0, 0, 0, std::cos(angle), -std::sin(angle), 0, std::sin(angle), std::cos(angle));
}

// 旧设计的辅助函数：把「一个扇叶的点表」旋转出另外 4 个扇叶的点表。
// 当前没有被调用（构造里那行 compute_rotated_points(OBJECT_POINTS) 被注释掉了），
// 因为新设计不需要 5 份点表 —— 坐标系跟着 target 转，一份就够。
//
// 注意参数是 std::vector<std::vector<Point3f>>，但当前 OBJECT_POINTS 已经是
// std::vector<Point3f>，类型都不匹配了——所以就算取消注释也编不过。
// 也就是说这段是**双重遗留**：既不用，也不兼容。
void Solver::compute_rotated_points(std::vector<std::vector<cv::Point3f>> & object_points)
{
  const std::vector<cv::Point3f> & base_points = object_points[0];
  for (int i = 1; i < 5; ++i) {
    double angle = i * THETA;
    cv::Matx33f R = rotation_matrix(angle);
    std::vector<cv::Point3f> rotated_points;
    for (const auto & point : base_points) {
      cv::Vec3f vec(point.x, point.y, point.z);
      cv::Vec3f rotated_vec = R * vec;
      rotated_points.emplace_back(rotated_vec[0], rotated_vec[1], rotated_vec[2]);
    }
    object_points[i] = rotated_points;
  }
}

// ---------------------------------------------------------------------------
// 构造：读手眼标定 + 相机内参
//
// 注意 R_gimbal2world_ 初始化为**单位阵**。也就是说在第一次
// set_R_gimbal2world() 之前调用 solve()，解出来的世界坐标是错的
// （相当于假设云台朝向世界 x 轴）。主程序里都是先 set 再 solve，所以没问题。
// ---------------------------------------------------------------------------
Solver::Solver(const std::string & config_path) : R_gimbal2world_(Eigen::Matrix3d::Identity())
{
  auto yaml = YAML::LoadFile(config_path);

  auto R_gimbal2imubody_data = yaml["R_gimbal2imubody"].as<std::vector<double>>();
  auto R_camera2gimbal_data = yaml["R_camera2gimbal"].as<std::vector<double>>();
  auto t_camera2gimbal_data = yaml["t_camera2gimbal"].as<std::vector<double>>();
  // 用 RowMajor 读 9 个数：yaml 里的顺序是行优先（跟人类写矩阵的习惯一致）。
  // 如果这里用默认的 ColMajor，矩阵会被转置——症状是「目标位置整体镜像」。
  R_gimbal2imubody_ = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>(R_gimbal2imubody_data.data());
  R_camera2gimbal_ = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>(R_camera2gimbal_data.data());
  t_camera2gimbal_ = Eigen::Matrix<double, 3, 1>(t_camera2gimbal_data.data());

  auto camera_matrix_data = yaml["camera_matrix"].as<std::vector<double>>();
  auto distort_coeffs_data = yaml["distort_coeffs"].as<std::vector<double>>();
  Eigen::Matrix<double, 3, 3, Eigen::RowMajor> camera_matrix(camera_matrix_data.data());
  Eigen::Matrix<double, 1, 5> distort_coeffs(distort_coeffs_data.data());
  // Eigen → cv::Mat。注意这里存的是 double 版的 Mat，
  // 而 solvePnP 内部会自己转成需要的类型，没问题。
  cv::eigen2cv(camera_matrix, camera_matrix_);
  cv::eigen2cv(distort_coeffs, distort_coeffs_);

  // compute_rotated_points(OBJECT_POINTS);
  // ↑ 旧设计的调用点，已废弃（而且类型也不匹配了，见上面的说明）
}

Eigen::Matrix3d Solver::R_gimbal2world() const { return R_gimbal2world_; }

// 和 auto_aim::Solver::set_R_gimbal2world 完全同构：
// 把「IMU 测得的绝对姿态」换算成「云台系 → 世界系」，中间用 R_gimbal2imubody 做基底变换。
// 这行公式的含义：先在云台系里换到 IMU 本体系，再施加 IMU 的绝对旋转，最后换回云台系。
void Solver::set_R_gimbal2world(const Eigen::Quaterniond & q)
{
  Eigen::Matrix3d R_imubody2imuabs = q.toRotationMatrix();
  R_gimbal2world_ = R_gimbal2imubody_.transpose() * R_imubody2imuabs * R_gimbal2imubody_;
}

// ---------------------------------------------------------------------------
// solve：一次 PnP，把像素坐标变成世界坐标
//
// ★ 这里有一个值得注意的设计取舍：只用 **4 个角点**，丢掉了中心点和圆心。
//
//   上面那段被注释掉的代码是旧方案：用 5 个扇叶的全部点 + 圆心一起解，
//   信息量更大但要求「同时看到多个扇叶」——大符通常只有 1 个亮着，做不到。
//
//   现在改成「4 个角点 + IPPE」。IPPE 是专门解**共面四边形**位姿的算法，
//   对「4 个点、同一个平面」这个场景是精确解（不是迭代近似），而且比
//   ITERATIVE 快得多。代价是必须恰好 4 个点、必须共面。
//
//   注意 image_points 里 push 了 r_center（变成 5 个点），但下面
//   image_points_fourth 只取前 4 个，所以 r_center 是**死数据**——
//   加进去又不用，纯属遗留。
// ---------------------------------------------------------------------------
void Solver::solve(std::optional<PowerRune> & ps) const
{
  if (!ps.has_value()) return;
  PowerRune & p = ps.value();
  // 旧方案：多扇叶 + 圆心一起解。保留下来是为了对照。
  // std::vector<cv::Point2f> image_points;
  // std::vector<cv::Point3f> object_points;
  // int i = 0;
  // for (auto & fanblade : p.fanblades) {
  //   if (fanblade.type != _unlight) {
  //     image_points.insert(image_points.end(), fanblade.points.begin(), fanblade.points.end());
  //     image_points.emplace_back(fanblade.center);
  //     object_points.insert(object_points.end(), OBJECT_POINTS[i].begin(), OBJECT_POINTS[i].end());
  //   }
  //   ++i;
  // }
  // image_points.emplace_back(p.r_center);  //r_center
  // object_points.emplace_back(cv::Point3f(0, 0, 0));
  std::vector<cv::Point2f> image_points = p.target().points;
  // image_points.emplace_back(p.target().center);
  image_points.emplace_back(p.r_center);

  std::vector<cv::Point2f> image_points_fourth(image_points.begin(), image_points.begin() + 4);
  std::vector<cv::Point3f> OBJECT_POINTS_FOURTH(OBJECT_POINTS.begin(), OBJECT_POINTS.begin() + 4);
  // useExtrinsicGuess = false，方法 = IPPE。
  //
  // 注意这个函数声明为 const，却往成员 rvec_/tvec_ 里写结果——之所以能编译，
  // 是因为 OpenCV 的 OutputArray 是 `const _OutputArray&`，它的构造函数
  // 接受 const 对象并在内部 const_cast 取地址。这是 OpenCV 的历史设计，
  // 也是「const 成员函数其实改了成员」的典型例子。
  // 换句话说：solve() 有副作用，不是真的 const。
  cv::solvePnP(
    OBJECT_POINTS_FOURTH, image_points_fourth, camera_matrix_, distort_coeffs_, rvec_, tvec_, false,
    cv::SOLVEPNP_IPPE);

  // PnP 结果：buff → camera
  Eigen::Vector3d t_buff2camera;
  cv::cv2eigen(tvec_, t_buff2camera);
  cv::Mat rmat;
  cv::Rodrigues(rvec_, rmat);
  Eigen::Matrix3d R_buff2camera;
  cv::cv2eigen(rmat, R_buff2camera);

  // ★ target 扇叶中心在 buff 坐标系里的位置：固定的 (0,0,0.7)。
  //   0.7 就是圆盘半径（硬编码，和 OBJECT_POINTS 里的尺寸同源）。
  //   之所以固定，是因为坐标系原点在圆盘中心、且 target 扇叶被约定在 +z 方向。
  Eigen::Vector3d blade_xyz_in_buff{{0, 0, 700e-3}};

  // buff -> camera
  // 注意 xyz_in_camera 是**圆盘中心**（因为 t_buff2camera 就是原点的平移）；
  // blade_xyz_in_camera 才是 target 扇叶中心。两者差一个 R*(0,0,0.7)。
  Eigen::Vector3d xyz_in_camera = t_buff2camera;
  Eigen::Vector3d blade_xyz_in_camera = R_buff2camera * blade_xyz_in_buff + t_buff2camera;

  // camera -> gimbal
  Eigen::Matrix3d R_buff2gimbal = R_camera2gimbal_ * R_buff2camera;
  Eigen::Vector3d xyz_in_gimbal = R_camera2gimbal_ * xyz_in_camera + t_camera2gimbal_;
  Eigen::Vector3d blade_xyz_in_gimbal = R_camera2gimbal_ * blade_xyz_in_camera + t_camera2gimbal_;

  /// gimbal -> world
  Eigen::Matrix3d R_buff2world = R_gimbal2world_ * R_buff2gimbal;

  // 注意这里**只乘了旋转，没有加平移**——因为世界坐标系的原点就是云台
  // （或者说是 IMU 所在位置）。这和 auto_aim::Solver 的处理方式一致：
  // 世界系原点是「云台位置」而不是「场地原点」，所以整个系统的坐标都是相对的。
  //
  // 后果：如果车在动，世界坐标会跟着漂。对打符影响不大（符是静止的、
  // 只打几秒），但对「记住某个位置稍后再打」这类需求就不行了。
  p.xyz_in_world = R_gimbal2world_ * xyz_in_gimbal;
  p.ypd_in_world = tools::xyz2ypd(p.xyz_in_world);

  p.blade_xyz_in_world = R_gimbal2world_ * blade_xyz_in_gimbal;
  p.blade_ypd_in_world = tools::xyz2ypd(p.blade_xyz_in_world);

  // 圆盘的姿态（欧拉角）。注意这是**坐标系**的朝向，不是「圆盘转了多少度」——
  // 因为坐标系跟着 target 转，所以 yaw 会随 target 切换跳变 72°。
  // 真正的旋转相位由 buff_predict 用扇叶角度自己算。
  p.ypr_in_world = tools::eulers(R_buff2world, 2, 1, 0);
}

// 调试用：把 buff 坐标系的点投影回像素
// 注意它用的是**成员** rvec_/tvec_，也就是最近一次 solve() 的结果。
// 所以调用前必须先 solve()，否则投影出来是上一帧甚至未初始化的结果。
cv::Point2f Solver::point_buff2pixel(cv::Point3f x)
{
  // buff坐标系(单位:m)到像素坐标系
  std::vector<cv::Point3d> world_points;
  std::vector<cv::Point2d> image_points;
  world_points.push_back(x);
  cv::projectPoints(world_points, rvec_, tvec_, camera_matrix_, distort_coeffs_, image_points);
  // 注意返回的是 image_points.back()，而输入只有 1 个点，所以就是第 0 个。
  // 如果 x 在相机背后，projectPoints 仍会返回坐标（可能是镜像的），
  // 这个函数没有做「是否在视野内」的判断。
  return image_points.back();
}

// xyz_in_world2xyz_in_pix
// 调试用重投影：给定「圆盘中心的世界坐标 + yaw + roll」，算出 7 个关键点应该在哪。
//
// 这个函数是验证解算精度的主力工具：把上一帧解出来的位姿重新投影，
// 和这一帧实际检测到的角点比对，差值就是解算误差。
std::vector<cv::Point2f> Solver::reproject_buff(
  const Eigen::Vector3d & xyz_in_world, double yaw, double row) const
{
  // 构造「buff → world」的旋转。注意 pitch 固定为 0——假设圆盘是竖直的
  // （只绕竖直轴转），这个假设在场地里成立。
  auto R_buff2world = tools::rotation_matrix(Eigen::Vector3d(yaw, 0.0, row));
  // clang-format on

  // get R_buff2camera t_buff2camera
  // 逆变换：world → gimbal → camera，两次转置 + 一次平移修正。
  // 注意平移那行是 R^T * (t_world - t_camera2gimbal)，顺序不能反。
  const Eigen::Vector3d & t_buff2world = xyz_in_world;
  Eigen::Matrix3d R_buff2camera =
    R_camera2gimbal_.transpose() * R_gimbal2world_.transpose() * R_buff2world;
  Eigen::Vector3d t_buff2camera =
    R_camera2gimbal_.transpose() * (R_gimbal2world_.transpose() * t_buff2world - t_camera2gimbal_);

  // get rvec tvec
  cv::Vec3d rvec;
  cv::Mat R_buff2camera_cv;
  cv::eigen2cv(R_buff2camera, R_buff2camera_cv);
  cv::Rodrigues(R_buff2camera_cv, rvec);
  cv::Vec3d tvec(t_buff2camera[0], t_buff2camera[1], t_buff2camera[2]);

  // reproject
  std::vector<cv::Point2f> image_points;
  cv::projectPoints(OBJECT_POINTS, rvec, tvec, camera_matrix_, distort_coeffs_, image_points);
  return image_points;
}
}  // namespace auto_buff
