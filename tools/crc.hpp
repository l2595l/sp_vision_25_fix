// ============================================================================
// crc.hpp —— CRC8 / CRC16 校验
//
// 串口和 CAN 的帧完整性都靠它。四个函数，差别只在「len 是否包含校验位」——
// 这是最容易用错的地方，所以作者在头文件里就写了注释。
//
//   get_crc8 (data, len)   len **不包含** crc8  →  返回算出来的校验值
//   check_crc8(data, len)  len **包含**  crc8  →  内部拿前面部分重算，和末尾比
//   get_crc16(data, len)   len **不包含** crc16 →  返回校验值
//   check_crc16(data, len) len **包含**  crc16  →  校验整帧
//
// 调用时的惯例（见 gimbal.cpp 的 send）：
//   tx_data_.crc16 = get_crc16(ptr, sizeof(tx_data_) - sizeof(crc16));  // 不含自身
// 接收时的惯例（见 gimbal.cpp 的 read_thread）：
//   check_crc16(ptr, sizeof(rx_data_));                                 // 含自身
// 两个 sizeof 差一个 crc16，正好对应上面的语义。
// ============================================================================

#ifndef TOOLS__CRC_HPP
#define TOOLS__CRC_HPP

#include <cstdint>

namespace tools
{
// len不包括crc8
uint8_t get_crc8(const uint8_t * data, uint16_t len);

// len包括crc8
bool check_crc8(const uint8_t * data, uint16_t len);

// len不包括crc16
// 注意 len 是 uint32_t（不是 uint16_t），因为 CAN 帧或串口大结构体可能超过 64KB？
// 其实最大也就 64 字节，用 uint32_t 只是沿袭了常见实现。
uint16_t get_crc16(const uint8_t * data, uint32_t len);

// len包括crc16
bool check_crc16(const uint8_t * data, uint32_t len);

}  // namespace tools

#endif  // TOOLS__CRC_HPP
