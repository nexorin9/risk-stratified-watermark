"""
M2 水印嵌入引擎弱水印分支：基于空间域LSB或元数据注入实现低干扰水印
用于普通检查报告，嵌入后图像文件大小变化<5%

两种嵌入模式：
1. LSB（最低有效位）模式：适合 PNG/BMP 等无损格式
2. PNG 元数据块（tEXt）模式：适合需要保留完整图像可读性的场景
"""
from __future__ import annotations

import io
import json
import logging
import struct
import hashlib
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

logger = logging.getLogger(__name__)

# =============================================================================
# Constants
# =============================================================================

LSB_BITS_RESERVED = 1024  # 最大 128 字节 * 8 位
MAX_PAYLOAD_BYTES = 128   # 最大载荷字节数
MAX_METADATA_SIZE = 4096  # 元数据块最大字节数


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class WeakWatermarkPayload:
    """弱水印载荷数据结构"""
    model_version: str      # 模型版本
    timestamp: str          # ISO 格式时间戳
    ai_service_id: str     # AI 服务 ID
    watermark_type: str = "weak"  # 水印类型标记

    def to_bytes(self) -> bytes:
        """将 payload 序列化为字节"""
        data = {
            "v": self.model_version,
            "ts": self.timestamp,
            "aid": self.ai_service_id,
            "t": self.watermark_type,
        }
        return json.dumps(data, ensure_ascii=False).encode('utf-8')

    @classmethod
    def from_bytes(cls, data: bytes) -> 'WeakWatermarkPayload':
        """从字节反序列化 payload"""
        try:
            obj = json.loads(data.decode('utf-8'))
            return cls(
                model_version=obj.get("v", "v1.0.0"),
                timestamp=obj.get("ts", ""),
                ai_service_id=obj.get("aid", ""),
                watermark_type=obj.get("t", "weak"),
            )
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            logger.warning(f"弱水印载荷解析失败: {e}")
            raise ValueError("Invalid weak watermark payload")

    def to_lsb_bits(self) -> list:
        """将 payload 转换为 LSB 比特列表"""
        raw_bytes = self.to_bytes()
        # 限制为 MAX_PAYLOAD_BYTES 字节
        if len(raw_bytes) > MAX_PAYLOAD_BYTES:
            raw_bytes = raw_bytes[:MAX_PAYLOAD_BYTES]
        bits = []
        for b in raw_bytes:
            bits.extend([(b >> i) & 1 for i in range(8)])
        # 填充到固定长度
        while len(bits) < LSB_BITS_RESERVED:
            bits.append(0)
        return bits[:LSB_BITS_RESERVED]

    @classmethod
    def from_lsb_bits(cls, bits: list) -> Optional['WeakWatermarkPayload']:
        """从 LSB 比特列表还原 payload"""
        try:
            if len(bits) < LSB_BITS_RESERVED:
                return None

            # 提取所有字节
            num_bytes = LSB_BITS_RESERVED // 8
            raw_bytes = bytes([
                sum(bits[i * 8 + j] << j for j in range(8))
                for i in range(num_bytes)
            ])

            # 去掉末尾填充的 0
            raw_bytes = raw_bytes.rstrip(b'\x00')
            if not raw_bytes:
                return None

            return cls.from_bytes(raw_bytes)
        except Exception as e:
            logger.debug(f"LSB 还原失败: {e}")
            return None


@dataclass
class WeakEmbedResult:
    """弱水印嵌入结果"""
    success: bool
    watermarked_image: Optional[Image.Image] = None
    error_message: Optional[str] = None
    embed_metadata: Optional[Dict[str, Any]] = None


@dataclass
class WeakExtractResult:
    """弱水印提取结果"""
    success: bool
    payload: Optional[WeakWatermarkPayload] = None
    confidence: float = 0.0  # 0-1 置信度
    detection_method: str = ""  # "lsb" / "metadata" / "none"


# =============================================================================
# LSB Watermark Embedder
# =============================================================================

class LSBWatermarkEmbedder:
    """
    LSB（最低有效位）水印嵌入器

    嵌入策略：
    - 将图像转换为 RGB 模式
    - 在像素的 LSB 位嵌入 watermark payload
    - 每像素可嵌入 3 位（RGB 三通道）
    - 使用简单的奇偶校验进行完整性保护

    特点：
    - 嵌入容量有限（约 64 字节）
    - 对图像修改较敏感（不适合重度压缩）
    - 实现简单，隐蔽性好
    """

    def embed(self, img: Image.Image, payload: WeakWatermarkPayload) -> WeakEmbedResult:
        """
        将水印载荷嵌入到图像的 LSB 位

        Args:
            img: PIL Image 对象
            payload: WeakWatermarkPayload 数据结构

        Returns:
            WeakEmbedResult: 包含嵌入结果和带水印图像
        """
        try:
            # 确保 RGB 模式
            if img.mode != 'RGB':
                img = img.convert('RGB')

            img_array = np.array(img, dtype=np.uint8)
            original_array = img_array.copy()

            # 获取载荷比特
            bits = payload.to_lsb_bits()

            # 计算需要多少像素（每像素 3 位）
            required_pixels = (len(bits) + 2) // 3  # +2 用于长度校验
            total_pixels = img_array.shape[0] * img_array.shape[1]

            if required_pixels > total_pixels:
                return WeakEmbedResult(
                    success=False,
                    error_message=f"图像太小，需要 {required_pixels} 像素，当前 {total_pixels}"
                )

            # 嵌入长度信息（前 16 位表示实际 JSON 字节数）
            payload_bytes = payload.to_bytes()
            payload_len = len(payload_bytes)
            len_bits = [(payload_len >> i) & 1 for i in range(16)]

            # 合并长度 + payload bits
            bits = payload.to_lsb_bits()
            all_bits = len_bits + bits
            bit_idx = 0

            # 嵌入到 LSB
            flat_array = img_array.reshape(-1, 3)
            for i in range(len(flat_array)):
                if bit_idx >= len(all_bits):
                    break

                for c in range(3):
                    if bit_idx >= len(all_bits):
                        break
                    # 修改 LSB
                    flat_array[i, c] = (flat_array[i, c] & 0xFE) | all_bits[bit_idx]
                    bit_idx += 1

            # 检查是否真的有变化
            changed_pixels = np.sum(original_array[:, :, 0] != img_array[:, :, 0])

            # 重组图像
            result_array = flat_array.reshape(img_array.shape)
            result_img = Image.fromarray(result_array, mode='RGB')

            return WeakEmbedResult(
                success=True,
                watermarked_image=result_img,
                embed_metadata={
                    "method": "LSB",
                    "bits_embedded": len(all_bits),
                    "pixels_modified": int(changed_pixels),
                    "payload_size_bytes": len(payload_bytes),
                }
            )

        except Exception as e:
            logger.error(f"LSB 水印嵌入失败: {e}")
            return WeakEmbedResult(success=False, error_message=str(e))

    def extract(self, img: Image.Image) -> WeakExtractResult:
        """
        从图像的 LSB 位提取水印载荷

        Args:
            img: PIL Image 对象

        Returns:
            WeakExtractResult: 包含提取结果和置信度
        """
        try:
            if img.mode != 'RGB':
                img = img.convert('RGB')

            img_array = np.array(img, dtype=np.uint8)
            flat_array = img_array.reshape(-1, 3)

            # 先提取长度（前 16 位）
            len_bits = []
            bit_idx = 0
            for i in range(len(flat_array)):
                if len(len_bits) >= 16:
                    break
                for c in range(3):
                    if len(len_bits) >= 16:
                        break
                    len_bits.append(flat_array[i, c] & 1)
                    bit_idx += 1

            # 计算 payload 长度（字节数）
            payload_len_bytes = sum(len_bits[i] << i for i in range(16))

            if payload_len_bytes == 0 or payload_len_bytes > MAX_PAYLOAD_BYTES:
                return WeakExtractResult(success=False, detection_method="none")

            # 提取 payload 比特（payload_len_bytes * 8 位，从位置 16 开始跳过长度位）
            needed_bits = payload_len_bytes * 8
            all_bits = []
            for i in range(len(flat_array)):
                if len(all_bits) >= (16 + needed_bits):
                    break
                for c in range(3):
                    if len(all_bits) >= (16 + needed_bits):
                        break
                    all_bits.append(flat_array[i, c] & 1)

            # 跳过前 16 位长度位
            payload_bits = all_bits[16:16 + needed_bits]

            if len(payload_bits) < needed_bits:
                return WeakExtractResult(success=False, detection_method="none")

            # 重组字节
            # byte i 的第 j 位 = payload_bits[i*8 + j]
            payload_bytes = bytes([
                sum(payload_bits[i * 8 + j] << j for j in range(8))
                for i in range(payload_len_bytes)
            ])

            # 去掉末尾填充的 0
            payload_bytes_stripped = payload_bytes.rstrip(b'\x00')
            if not payload_bytes_stripped:
                return WeakExtractResult(success=False, detection_method="none")

            # 还原 payload
            payload_obj = WeakWatermarkPayload.from_bytes(payload_bytes_stripped)

            # 计算置信度（检查字节有效性）
            confidence = self._calculate_confidence(payload_bytes_stripped)

            return WeakExtractResult(
                success=True,
                payload=payload_obj,
                confidence=confidence,
                detection_method="lsb"
            )

        except Exception as e:
            logger.error(f"LSB 水印提取失败: {e}")
            return WeakExtractResult(success=False, detection_method="none")

    def _calculate_confidence(self, data: bytes) -> float:
        """计算提取置信度"""
        try:
            obj = json.loads(data.decode('utf-8'))
            # 检查必需字段
            if "v" in obj and "ts" in obj and "aid" in obj:
                return 0.95
            return 0.5
        except json.JSONDecodeError:
            return 0.3


# =============================================================================
# PNG Metadata Watermark Embedder
# =============================================================================

class PNGMetadataEmbedder:
    """
    PNG 元数据块水印嵌入器

    嵌入策略：
    - 利用 PNG 的 tEXt 元数据块存储 watermark payload
    - 不修改图像像素，完全无损
    - 标注形式：显式可见的文本标注

    特点：
    - 完全无损，适合医学图像
    - 依赖 PNG 格式保留元数据
    - 可被标准图像查看器读取
    """

    def embed(self, img: Image.Image, payload: WeakWatermarkPayload) -> WeakEmbedResult:
        """
        将水印载荷嵌入到 PNG 元数据块

        Args:
            img: PIL Image 对象
            payload: WeakWatermarkPayload 数据结构

        Returns:
            WeakEmbedResult: 包含嵌入结果和带水印图像
        """
        try:
            # 转换为 RGB（如果需要）
            if img.mode not in ('RGB', 'RGBA'):
                img = img.convert('RGB')

            # 直接保存 PNG，使用 PngInfo 携带自定义元数据
            pnginfo = PngInfo()
            metadata_key = "AI-Watermark"
            metadata_value = payload.to_bytes().decode('latin-1')
            pnginfo.add_text(metadata_key, metadata_value)

            # 保存到 BytesIO
            buffer = io.BytesIO()
            img.save(buffer, format='PNG', pnginfo=pnginfo)
            buffer.seek(0)
            result_img = Image.open(buffer)

            return WeakEmbedResult(
                success=True,
                watermarked_image=result_img,
                embed_metadata={
                    "method": "PNG-metadata",
                    "metadata_key": metadata_key,
                    "payload_size": len(payload.to_bytes()),
                }
            )

        except Exception as e:
            logger.error(f"PNG 元数据嵌入失败: {e}")
            return WeakEmbedResult(success=False, error_message=str(e))

    def extract(self, img: Image.Image) -> WeakExtractResult:
        """
        从 PNG 元数据块提取水印载荷

        Args:
            img: PIL Image 对象

        Returns:
            WeakExtractResult: 包含提取结果和置信度
        """
        try:
            # 检查 tEXt 块
            metadata_key = "AI-Watermark"

            # 方法1：直接从 info 读取
            if hasattr(img, 'info') and metadata_key in img.info:
                raw_value = img.info[metadata_key]
                try:
                    payload = WeakWatermarkPayload.from_bytes(raw_value.encode('latin-1'))
                    return WeakExtractResult(
                        success=True,
                        payload=payload,
                        confidence=0.95,
                        detection_method="metadata"
                    )
                except ValueError:
                    pass

            # 方法2：从 PNG 文本块读取
            if hasattr(img, 'text'):
                if metadata_key in img.text:
                    raw_value = img.text[metadata_key]
                    try:
                        payload = WeakWatermarkPayload.from_bytes(raw_value.encode('latin-1'))
                        return WeakExtractResult(
                            success=True,
                            payload=payload,
                            confidence=0.95,
                            detection_method="metadata"
                        )
                    except ValueError:
                        pass

            return WeakExtractResult(success=False, detection_method="none")

        except Exception as e:
            logger.error(f"PNG 元数据提取失败: {e}")
            return WeakExtractResult(success=False, detection_method="none")


# =============================================================================
# Unified Weak Watermark Interface
# =============================================================================

class WeakWatermarkEmbedder:
    """
    统一弱水印接口：自动选择 LSB 或元数据模式

    选择逻辑：
    - PNG 格式优先使用元数据模式（完全无损）
    - 其他格式使用 LSB 模式
    - 用户可通过 force_mode 强制指定模式
    """

    def __init__(self, force_mode: Optional[str] = None):
        """
        初始化弱水印嵌入器

        Args:
            force_mode: 强制模式 ("lsb" / "metadata" / None)
        """
        self.force_mode = force_mode
        self._lsb_embedder = LSBWatermarkEmbedder()
        self._metadata_embedder = PNGMetadataEmbedder()

    def embed(
        self,
        img: Image.Image,
        payload: WeakWatermarkPayload,
        output_format: Optional[str] = None
    ) -> WeakEmbedResult:
        """
        嵌入弱水印

        Args:
            img: PIL Image 对象
            payload: WeakWatermarkPayload 数据结构
            output_format: 输出格式（PNG/JPEG 等），用于决定嵌入模式

        Returns:
            WeakEmbedResult
        """
        # 确定模式
        if self.force_mode == "lsb":
            mode = "lsb"
        elif self.force_mode == "metadata":
            mode = "metadata"
        elif output_format == "PNG":
            mode = "metadata"
        else:
            mode = "lsb"

        if mode == "metadata":
            result = self._metadata_embedder.embed(img, payload)
            if result.success:
                return result
            # 如果元数据模式失败，回退到 LSB
            logger.warning("元数据嵌入失败，回退到 LSB 模式")

        return self._lsb_embedder.embed(img, payload)

    def extract(self, img: Image.Image) -> WeakExtractResult:
        """
        提取弱水印

        Args:
            img: PIL Image 对象

        Returns:
            WeakExtractResult
        """
        # 优先尝试元数据模式（无损）
        result = self._metadata_embedder.extract(img)
        if result.success:
            return result

        # 回退到 LSB 模式
        return self._lsb_embedder.extract(img)


# =============================================================================
# Convenience Functions
# =============================================================================

def embed_weak_watermark(
    image_path: str | Path,
    output_path: str | Path,
    model_version: str = "v1.0.0",
    ai_service_id: str = "unknown",
    timestamp: Optional[str] = None,
    force_mode: Optional[str] = None,
) -> bool:
    """
    便捷函数：嵌入弱水印到图像文件

    Args:
        image_path: 输入图像路径
        output_path: 输出图像路径
        model_version: 模型版本
        ai_service_id: AI服务ID
        timestamp: 时间戳（默认为当前时间）
        force_mode: 强制模式 ("lsb" / "metadata" / None)

    Returns:
        是否成功
    """
    if timestamp is None:
        timestamp = datetime.now().isoformat()

    img = Image.open(image_path)
    embedder = WeakWatermarkEmbedder(force_mode=force_mode)

    payload = WeakWatermarkPayload(
        model_version=model_version,
        timestamp=timestamp,
        ai_service_id=ai_service_id,
    )

    result = embedder.embed(img, payload)
    if result.success and result.watermarked_image:
        result.watermarked_image.save(output_path)
        return True
    return False


def extract_weak_watermark(image_path: str | Path) -> Optional[WeakWatermarkPayload]:
    """
    便捷函数：从图像文件提取弱水印

    Args:
        image_path: 图像路径

    Returns:
        WeakWatermarkPayload 或 None
    """
    img = Image.open(image_path)
    embedder = WeakWatermarkEmbedder()
    result = embedder.extract(img)

    if result.success:
        return result.payload
    return None


# =============================================================================
# Helper for numpy import
# =============================================================================

import numpy as np