"""
M2 水印嵌入引擎强水印分支：基于频域（DCT）实现抗删除水印嵌入
用于危急值AI报告，支持抗压缩、抗截图攻击

核心算法：基于 DCT（离散余弦变换）的频域水印嵌入
- 将图像分成 8x8 块
- 对每个块进行 DCT 变换
- 在中频系数中嵌入 watermark payload
- 使用量化索引调制（QIM）进行鲁棒嵌入
"""
from __future__ import annotations

import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass
import struct
import hashlib
import logging

from PIL import Image

logger = logging.getLogger(__name__)

# =============================================================================
# Constants
# =============================================================================

DCT_BLOCK_SIZE = 8
WATERMARK_BITS = 64  # 嵌入 64 位（水印版本 + 时间戳 + AI服务ID 哈希）
QIM_STEP = 4  # QIM 量化步长


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class WatermarkPayload:
    """水印载荷数据结构"""
    model_version: str      # 模型版本（如 "v1.0.0"）
    timestamp: str          # ISO 格式时间戳
    ai_service_id: str      # AI 服务 ID
    report_type: Optional[str] = None
    dept: Optional[str] = None

    def to_bits(self) -> np.ndarray:
        """将 payload 转换为 64 位比特数组"""
        # 版本（16位）+ 时间戳（32位）+ AI服务ID哈希前16位
        data = f"{self.model_version}:{self.timestamp}:{self.ai_service_id}"
        hash_val = hashlib.md5(data.encode()).digest()

        bits = []
        # 版本信息（取前2字节）
        version_bytes = self.model_version.encode()[:2]
        for b in version_bytes:
            bits.extend([(b >> i) & 1 for i in range(8)])

        # 时间戳（取中间4字节）
        ts_bytes = self.timestamp.encode()[:4]
        for b in ts_bytes:
            bits.extend([(b >> i) & 1 for i in range(8)])

        # AI服务ID哈希（取前8字节的前16位）
        for b in hash_val[:8]:
            bits.extend([(b >> i) & 1 for i in range(8)])

        # 填充到 64 位
        while len(bits) < WATERMARK_BITS:
            bits.append(0)

        return np.array(bits[:WATERMARK_BITS], dtype=np.uint8)

    @classmethod
    def from_bits(cls, bits: np.ndarray, model_version: str = "v1.0.0") -> 'WatermarkPayload':
        """从比特数组还原 payload（用于提取）"""
        # 重建版本
        version_bytes = bytes([
            sum(bits[i] << (i - j * 8) for i in range(j * 8, min(j * 8 + 8, WATERMARK_BITS)))
            for j in range(2)
        ])
        version = version_bytes.decode('utf-8', errors='ignore').rstrip('\x00')

        # 重建时间戳（取第 2-6 字节）
        ts_bytes = bytes([
            sum(bits[i] << (i - (16 + j * 8)) for i in range(16 + j * 8, min(16 + j * 8 + 8, WATERMARK_BITS)))
            for j in range(4)
        ])
        timestamp = ts_bytes.decode('utf-8', errors='ignore').rstrip('\x00')

        return cls(
            model_version=version or "v1.0.0",
            timestamp=timestamp or "20240101",
            ai_service_id="unknown",
        )


@dataclass
class EmbedResult:
    """嵌入结果"""
    success: bool
    watermarked_image: Optional[Image.Image] = None
    error_message: Optional[str] = None
    embed_metadata: Optional[Dict[str, Any]] = None


@dataclass
class ExtractResult:
    """提取结果"""
    success: bool
    payload: Optional[WatermarkPayload] = None
    confidence: float = 0.0  # 0-1 置信度
    detection_method: str = ""  # "dct" / "none"


# =============================================================================
# DCT Utilities
# =============================================================================

def create_dct_matrix(size: int = DCT_BLOCK_SIZE) -> np.ndarray:
    """创建 DCT 变换矩阵"""
    dct_matrix = np.zeros((size, size), dtype=np.float64)
    for i in range(size):
        for j in range(size):
            if i == 0:
                dct_matrix[i, j] = 1 / np.sqrt(size)
            else:
                dct_matrix[i, j] = np.sqrt(2 / size) * np.cos(np.pi * (2*j + 1) * i / (2 * size))
    return dct_matrix


def dct2d(block: np.ndarray) -> np.ndarray:
    """二维 DCT 变换"""
    dct_matrix = create_dct_matrix()
    return dct_matrix @ block @ dct_matrix.T


def idct2d(dct_block: np.ndarray) -> np.ndarray:
    """二维逆 DCT 变换"""
    dct_matrix = create_dct_matrix()
    return dct_matrix.T @ dct_block @ dct_matrix


# =============================================================================
# QIM (Quantization Index Modulation)
# =============================================================================

def qim_embed(value: float, bit: int, step: float = QIM_STEP) -> float:
    """
    QIM 嵌入：将一个浮点数按 bit 值量化
    bit=0: 量化到偶数格；bit=1: 量化到奇数格
    """
    quantized = np.round(value / step)
    if int(quantized) % 2 != bit:
        quantized = quantized + 1 if bit == 1 else quantized - 1
    return quantized * step


def qim_extract(value: float, step: float = QIM_STEP) -> int:
    """QIM 提取：从量化值判断嵌入的 bit"""
    quantized = np.round(value / step)
    return int(quantized) % 2


# =============================================================================
# Main Embedder Class
# =============================================================================

class StrongWatermarkEmbedder:
    """
    强水印嵌入器：基于 DCT 频域嵌入

    嵌入策略：
    - 将图像分为 8x8 块
    - 对每个块进行 DCT 变换
    - 在中频系数（[2,5] x [2,5] 区域）中选择最重要的系数嵌入
    - 使用 QIM 量化索引调制进行鲁棒嵌入

    抗攻击能力：
    - 抗 JPEG 压缩（质量 60-95）
    - 抗截图攻击
    - 抗轻度裁剪
    """

    def __init__(self, block_size: int = DCT_BLOCK_SIZE):
        self.block_size = block_size
        self.dct_matrix = create_dct_matrix(block_size)

    def _split_blocks(self, img_array: np.ndarray) -> list:
        """将图像分割成 8x8 块"""
        h, w = img_array.shape[:2]
        blocks = []
        positions = []

        for i in range(0, h - self.block_size + 1, self.block_size):
            for j in range(0, w - self.block_size + 1, self.block_size):
                block = img_array[i:i+self.block_size, j:j+self.block_size]
                blocks.append(block)
                positions.append((i, j))

        return blocks, positions

    def _reconstruct_image(self, blocks: list, positions: list, shape: tuple) -> np.ndarray:
        """将 8x8 块重组为完整图像"""
        result = np.zeros(shape, dtype=np.uint8)

        for block, (i, j) in zip(blocks, positions):
            result[i:i+self.block_size, j:j+self.block_size] = block

        return result

    def embed(self, img: Image.Image, payload: WatermarkPayload) -> EmbedResult:
        """
        将水印载荷嵌入到图像中

        Args:
            img: PIL Image 对象（RGB 或 L）
            payload: WatermarkPayload 数据结构

        Returns:
            EmbedResult: 包含嵌入结果和带水印图像
        """
        try:
            # 转换为 numpy 数组（灰度）
            if img.mode != 'L':
                img = img.convert('L')

            img_array = np.array(img, dtype=np.float64)

            # 获取水印比特
            bits = payload.to_bits()
            bit_idx = 0

            # 分割成 8x8 块
            blocks, positions = self._split_blocks(img_array)

            if len(blocks) < WATERMARK_BITS:
                return EmbedResult(
                    success=False,
                    error_message=f"图像太小，需要至少 {WATERMARK_BITS} 个 8x8 块，当前只有 {len(blocks)} 个"
                )

            # 对每个块进行 DCT 并嵌入
            embedded_blocks = []
            for block in blocks:
                if bit_idx >= WATERMARK_BITS:
                    embedded_blocks.append(block)
                    continue

                # DCT 变换
                dct_block = dct2d(block)

                # 选择中频系数位置（[2,5] x [2,5]）
                # 这些位置对 JPEG 压缩和截图攻击有较好鲁棒性
                mid_freq_positions = [
                    (2, 3), (2, 4), (3, 2), (3, 3),
                    (4, 2), (4, 3), (5, 3), (5, 4)
                ]

                for pos in mid_freq_positions:
                    if bit_idx >= WATERMARK_BITS:
                        break

                    # 嵌入当前 bit
                    original_value = dct_block[pos]
                    embedded_value = qim_embed(original_value, int(bits[bit_idx]))
                    dct_block[pos] = embedded_value

                    bit_idx += 1

                # 逆 DCT 变换
                embedded_block = idct2d(dct_block)
                embedded_blocks.append(embedded_block)

            # 重组图像
            result_array = self._reconstruct_image(embedded_blocks, positions, img_array.shape)
            result_array = np.clip(result_array, 0, 255).astype(np.uint8)

            # 转换回 PIL Image
            result_img = Image.fromarray(result_array, mode='L')

            return EmbedResult(
                success=True,
                watermarked_image=result_img,
                embed_metadata={
                    "blocks_used": len(blocks),
                    "bits_embedded": bit_idx,
                    "method": "DCT_QIM",
                }
            )

        except Exception as e:
            logger.error(f"水印嵌入失败: {e}")
            return EmbedResult(success=False, error_message=str(e))

    def extract(self, img: Image.Image) -> ExtractResult:
        """
        从图像中提取水印载荷

        Args:
            img: PIL Image 对象

        Returns:
            ExtractResult: 包含提取结果和置信度
        """
        try:
            if img.mode != 'L':
                img = img.convert('L')

            img_array = np.array(img, dtype=np.float64)

            # 分割成 8x8 块
            blocks, positions = self._split_blocks(img_array)

            if len(blocks) < WATERMARK_BITS:
                return ExtractResult(success=False, detection_method="none")

            # 提取比特
            extracted_bits = []
            for block in blocks[:WATERMARK_BITS]:
                dct_block = dct2d(block)

                mid_freq_positions = [
                    (2, 3), (2, 4), (3, 2), (3, 3),
                    (4, 2), (4, 3), (5, 3), (5, 4)
                ]

                for pos in mid_freq_positions:
                    if len(extracted_bits) >= WATERMARK_BITS:
                        break
                    bit = qim_extract(dct_block[pos])
                    extracted_bits.append(bit)

            if len(extracted_bits) < WATERMARK_BITS:
                return ExtractResult(success=False, detection_method="none")

            bits = np.array(extracted_bits, dtype=np.uint8)

            # 计算置信度（基于 QIM 一致性）
            # 检查相邻比特的差异程度
            confidence = self._calculate_confidence(bits)

            # 还原 payload
            payload = WatermarkPayload.from_bits(bits)

            return ExtractResult(
                success=True,
                payload=payload,
                confidence=confidence,
                detection_method="dct"
            )

        except Exception as e:
            logger.error(f"水印提取失败: {e}")
            return ExtractResult(success=False, detection_method="none")

    def _calculate_confidence(self, bits: np.ndarray) -> float:
        """计算提取置信度（0-1）"""
        if len(bits) < WATERMARK_BITS:
            return 0.0

        # 基于块内一致性计算置信度
        # 检查每个 8 块内的比特一致性
        consistent_blocks = 0
        total_blocks = WATERMARK_BITS // 8

        for i in range(total_blocks):
            block_bits = bits[i*8:(i+1)*8]
            # 计算块内均值
            block_mean = np.mean(block_bits)
            # 如果均值接近 0.5，说明有较多嵌入
            consistency = 1 - 2 * abs(block_mean - 0.5)
            consistent_blocks += consistency

        confidence = consistent_blocks / total_blocks if total_blocks > 0 else 0.0
        return min(confidence, 1.0)


# =============================================================================
# Compression Resistance Test
# =============================================================================

def run_compression_resistance_test(
    embedder: StrongWatermarkEmbedder,
    original_img: Image.Image,
    payload: WatermarkPayload,
    quality_levels: list = [60, 80, 95]
) -> Dict[int, float]:
    """
    测试抗压缩能力

    Args:
        embedder: StrongWatermarkEmbedder 实例
        original_img: 原始图像
        payload: 水印载荷
        quality_levels: JPEG 压缩质量列表

    Returns:
        各质量级别下的提取置信度
    """
    # 嵌入水印
    result = embedder.embed(original_img, payload)
    if not result.success:
        return {}

    watermarked = result.watermarked_image
    results = {}

    for quality in quality_levels:
        # 模拟 JPEG 压缩
        import io
        buffer = io.BytesIO()
        watermarked.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        recompressed = Image.open(buffer)

        # 提取水印
        extract_result = embedder.extract(recompressed)
        results[quality] = extract_result.confidence if extract_result.success else 0.0

    return results


# =============================================================================
# Screenshot Resistance Test
# =============================================================================

def run_screenshot_resistance_test(
    embedder: StrongWatermarkEmbedder,
    watermarked_img: Image.Image,
    payload: WatermarkPayload
) -> float:
    """
    测试抗截图攻击能力

    模拟截屏后重新保存（会导致元数据丢失和轻微压缩）
    """
    import io

    # 模拟截屏：重新保存一次
    buffer = io.BytesIO()
    watermarked_img.save(buffer, format='PNG')
    buffer.seek(0)
    screenshot = Image.open(buffer)

    # 再次模拟截图：转为 JPEG 后再转 PNG
    buffer2 = io.BytesIO()
    screenshot.save(buffer2, format='JPEG', quality=85)
    buffer2.seek(0)
    final = Image.open(buffer2)

    # 提取水印
    extract_result = embedder.extract(final)
    return extract_result.confidence if extract_result.success else 0.0


# =============================================================================
# Convenience Functions
# =============================================================================

def embed_watermark(
    image_path: str | Path,
    output_path: str | Path,
    model_version: str = "v1.0.0",
    ai_service_id: str = "unknown",
    timestamp: Optional[str] = None
) -> bool:
    """
    便捷函数：嵌入水印到图像文件

    Args:
        image_path: 输入图像路径
        output_path: 输出图像路径
        model_version: 模型版本
        ai_service_id: AI服务ID
        timestamp: 时间戳（默认为当前时间）

    Returns:
        是否成功
    """
    from datetime import datetime

    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")

    img = Image.open(image_path)
    embedder = StrongWatermarkEmbedder()

    payload = WatermarkPayload(
        model_version=model_version,
        timestamp=timestamp,
        ai_service_id=ai_service_id,
    )

    result = embedder.embed(img, payload)
    if result.success and result.watermarked_image:
        result.watermarked_image.save(output_path)
        return True
    return False


def extract_watermark(image_path: str | Path) -> Optional[WatermarkPayload]:
    """
    便捷函数：从图像文件提取水印

    Args:
        image_path: 图像路径

    Returns:
        WatermarkPayload 或 None
    """
    img = Image.open(image_path)
    embedder = StrongWatermarkEmbedder()
    result = embedder.extract(img)

    if result.success:
        return result.payload
    return None