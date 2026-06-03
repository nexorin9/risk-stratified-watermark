"""
M3 检测 API：水印检测 REST API
POST /detect 端点：接收截图/PDF，检测水印类型并还原原始 AI 报告基本信息
"""
from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from datetime import datetime

from fastapi import FastAPI, HTTPException, UploadFile, File, Query
from fastapi.responses import JSONResponse
from PIL import Image
import pydantic

from src.watermark_core import StrongWatermarkEmbedder, WatermarkPayload, ExtractResult as StrongExtractResult
from src.watermark_weak import WeakWatermarkEmbedder, WeakWatermarkPayload, WeakExtractResult
from src.watermark_explicit import ExplicitWatermarkGenerator, ExplicitWatermarkPayload

logger = logging.getLogger(__name__)

# =============================================================================
# Pydantic Models
# =============================================================================

class DetectionResult(pydantic.BaseModel):
    """检测结果模型"""
    watermark_type: str  # strong / weak / explicit / none
    confidence: float = 0.0  # 0-1 置信度
    detection_method: str = ""  # dct / lsb / metadata / explicit / none
    payload: Optional[Dict[str, Any]] = None
    message: Optional[str] = None


class HealthResponse(pydantic.BaseModel):
    """健康检查响应"""
    status: str = "healthy"
    version: str = "1.0.0"


# =============================================================================
# Constants
# =============================================================================

ALLOWED_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif', '.pdf'}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB


# =============================================================================
# Image Preprocessor
# =============================================================================

class ImagePreprocessor:
    """
    图像预处理器
    支持 PNG/JPEG/BMP/TIFF 输入，自动规范化分辨率
    """

    @staticmethod
    def preprocess(file_content: bytes) -> List[Image.Image]:
        """
        预处理图像/截图

        Args:
            file_content: 文件字节内容

        Returns:
            预处理后的图像列表（PDF 时多页返回多张）
        """
        images = []

        try:
            img = Image.open(io.BytesIO(file_content))

            # 检查是否为 PDF
            if img.format == 'PDF' or isinstance(img, Image.Image) and hasattr(img, 'fp') and 'PDF' in str(type(img)):
                # PDF 处理：需要 pdf2image 或类似库
                # 这里做基础降级：如果无法处理 PDF，返回原始图片
                logger.warning("PDF 处理未完全实现，返回单张图像")
                images.append(img.convert('RGB'))
            else:
                # 普通图像：转换为 RGB
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                images.append(img)

        except Exception as e:
            logger.error(f"图像预处理失败: {e}")
            raise HTTPException(status_code=400, detail=f"无法预处理图像: {str(e)}")

        return images

    @staticmethod
    def normalize_resolution(img: Image.Image, max_size: int = 4096) -> Image.Image:
        """
        规范化分辨率（最长边不超过 max_size）

        Args:
            img: 输入图像
            max_size: 最长边像素数

        Returns:
            调整后的图像
        """
        if max(img.width, img.height) <= max_size:
            return img

        ratio = max_size / max(img.width, img.height)
        new_size = (int(img.width * ratio), int(img.height * ratio))
        return img.resize(new_size, Image.Resampling.LANCZOS)

    @staticmethod
    def estimate_blur_score(img: Image.Image) -> float:
        """
        估计图像模糊度评分（0-1，1=最清晰）

        使用拉普拉斯方差作为模糊度指标
        """
        import numpy as np

        try:
            # 转换为灰度
            gray = img.convert('L')
            img_array = __import__('numpy').array(gray, dtype=np.float64)

            # 拉普拉斯算子
            laplacian = np.array([
                [0, 1, 0],
                [1, -4, 1],
                [0, 1, 0]
            ])

            # 计算方差
            from scipy import signal
            if hasattr(__import__('scipy'), 'signal'):
                convolved = signal.convolve2d(img_array, laplacian, mode='same')
                variance = convolved.var()
            else:
                # 简单替代：无 scipy 时用原始方差
                variance = img_array.var()

            # 归一化到 0-1
            score = min(variance / 10000.0, 1.0)
            return max(0.0, score)

        except Exception as e:
            logger.debug(f"模糊度评估失败: {e}")
            return 0.5  # 默认中等清晰度


# =============================================================================
# Detection Logic
# =============================================================================

def detect_watermark(img: Image.Image) -> DetectionResult:
    """
    检测图像中的水印

    检测顺序：
    1. 频域检测强水印（DCT）
    2. 空间域检测弱水印（LSB）
    3. 元数据块检测弱水印（PNG metadata）
    4. 显式标注检测
    5. 无水印
    """
    # 1. 尝试频域检测强水印
    try:
        strong_embedder = StrongWatermarkEmbedder()
        strong_result = strong_embedder.extract(img)
        if strong_result.success and strong_result.confidence > 0.5:
            return DetectionResult(
                watermark_type="strong",
                confidence=strong_result.confidence,
                detection_method="dct",
                payload={
                    "model_version": strong_result.payload.model_version if strong_result.payload else None,
                    "timestamp": strong_result.payload.timestamp if strong_result.payload else None,
                    "ai_service_id": strong_result.payload.ai_service_id if strong_result.payload else None,
                }
            )
    except Exception as e:
        logger.debug(f"强水印检测失败: {e}")

    # 2. 尝试 LSB 检测弱水印
    try:
        weak_embedder = WeakWatermarkEmbedder()
        weak_result = weak_embedder.extract(img)
        if weak_result.success and weak_result.confidence > 0.5:
            return DetectionResult(
                watermark_type="weak",
                confidence=weak_result.confidence,
                detection_method=weak_result.detection_method,
                payload={
                    "model_version": weak_result.payload.model_version if weak_result.payload else None,
                    "timestamp": weak_result.payload.timestamp if weak_result.payload else None,
                    "ai_service_id": weak_result.payload.ai_service_id if weak_result.payload else None,
                }
            )
    except Exception as e:
        logger.debug(f"弱水印检测失败: {e}")

    # 3. 尝试显式标注检测（基于图像特征）
    try:
        # 检查图像角落是否有显式标注
        explicit_generator = ExplicitWatermarkGenerator()
        # 简单检测：检查四角区域是否有文字标注
        # 这里做基础实现，实际可以使用 OCR
        result = _detect_explicit_watermark(img)
        if result:
            return result
    except Exception as e:
        logger.debug(f"显式标注检测失败: {e}")

    # 4. 无水印
    return DetectionResult(
        watermark_type="none",
        confidence=0.0,
        detection_method="none",
        message="未检测到水印"
    )


def _detect_explicit_watermark(img: Image.Image) -> Optional[DetectionResult]:
    """
    尝试检测显式标注水印

    简化实现：检查图像特定区域是否包含高对比度区域
    完整实现需要 OCR，这里做基础特征检测
    """
    import numpy as np

    try:
        # 转换为数组
        img_array = np.array(img)

        # 检查右下角区域（默认显式标注位置）的特征
        h, w = img_array.shape[:2]

        # 定义右下角区域
        roi = img_array[int(h*0.8):, int(w*0.8):]

        # 检查该区域是否有高对比度（文字特征）
        if len(roi) > 0 and len(roi[0]) > 0:
            roi_gray = np.mean(roi, axis=2) if len(roi.shape) > 2 else roi
            contrast = roi_gray.std()

            # 如果对比度较高，可能有显式标注
            if contrast > 30:
                return DetectionResult(
                    watermark_type="explicit",
                    confidence=0.6,
                    detection_method="explicit",
                    message="检测到显式标注特征"
                )

    except Exception as e:
        logger.debug(f"显式标注特征检测失败: {e}")

    return None


# =============================================================================
# Routes
# =============================================================================

def create_detector_routes() -> list:
    """
    创建检测路由

    Returns:
        路由列表
    """

    async def detect_watermark_endpoint(
        file: UploadFile = File(..., description="待检测的图像/PDF 文件"),
    ) -> JSONResponse:
        """
        检测图像中的水印并还原信息

        - 接收截图/PDF 文件
        - 检测水印类型（strong/weak/explicit/none）
        - 还原嵌入的元数据
        - 返回检测结果
        """
        # 验证文件
        if file.filename is None:
            raise HTTPException(status_code=400, detail="文件名不能为空")

        ext = Path(file.filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=415,
                detail=f"不支持的文件格式：{ext}，支持格式：{ALLOWED_EXTENSIONS}"
            )

        # 读取文件
        try:
            content = await file.read()
            if len(content) > MAX_FILE_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail=f"文件大小超过 {MAX_FILE_SIZE // 1024 // 1024}MB 限制"
                )
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"文件读取失败: {e}")
            raise HTTPException(status_code=400, detail=f"无法读取文件: {str(e)}")

        # 预处理图像
        try:
            preprocessor = ImagePreprocessor()
            images = preprocessor.preprocess(content)

            if not images:
                raise HTTPException(status_code=400, detail="无法解析图像内容")

            # 对每张图像进行检测，取结果最好的
            results: List[DetectionResult] = []
            for img in images:
                # 规范化分辨率
                img = preprocessor.normalize_resolution(img)

                # 检测
                result = detect_watermark(img)
                results.append(result)

            # 取置信度最高的结果
            best_result = max(results, key=lambda r: r.confidence)

            logger.info(
                f"水印检测完成: {best_result.watermark_type}, "
                f"confidence={best_result.confidence:.2f}, file={file.filename}"
            )

            return JSONResponse(content=best_result.model_dump())

        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"水印检测异常: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"水印检测失败: {str(e)}")

    async def health_endpoint() -> Dict[str, str]:
        """健康检查端点"""
        return HealthResponse(status="ok").model_dump()

    async def ready_endpoint() -> Dict[str, Any]:
        """
        就绪检查端点
        目前总是返回就绪（水印模型是轻量级的）
        """
        return {
            "status": "ready",
            "model": "watermark-detector-v1",
        }

    return [
        ("/detect", detect_watermark_endpoint, ["POST"]),
        ("/health", health_endpoint, ["GET"]),
        ("/ready", ready_endpoint, ["GET"]),
    ]


# =============================================================================
# Standalone Detector Router
# =============================================================================

class DetectorRouter:
    """水印检测路由类"""

    def get_routes(self) -> list:
        return create_detector_routes()