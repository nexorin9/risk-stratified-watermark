"""
M2 API：水印嵌入 REST API
POST /embed 端点：接收 report_metadata 和 AI 报告文件，返回带水印报告
"""
from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime
from dataclasses import dataclass

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import Response
from PIL import Image
import pydantic

from src.watermark_core import StrongWatermarkEmbedder, WatermarkPayload, EmbedResult as StrongEmbedResult
from src.watermark_weak import WeakWatermarkEmbedder, WeakWatermarkPayload, WeakEmbedResult
from src.watermark_explicit import ExplicitWatermarkGenerator, ExplicitWatermarkPayload, ExplicitEmbedResult
from src.watermark_strategy_selector import WatermarkStrategySelector

logger = logging.getLogger(__name__)

# =============================================================================
# Pydantic Models
# =============================================================================

class EmbedMetadata(pydantic.BaseModel):
    """嵌入元数据模型"""
    report_type: Optional[str] = None
    dept: Optional[str] = None
    ai_service_id: Optional[str] = None
    model_version: str = "v1.0.0"
    timestamp: Optional[str] = None


class EmbedResponse(pydantic.BaseModel):
    """嵌入响应模型"""
    success: bool
    watermark_type: str
    message: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


# =============================================================================
# Helpers
# =============================================================================

ALLOWED_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif'}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB


def _validate_file(file: UploadFile) -> None:
    """验证文件类型和大小"""
    if file.filename is None:
        raise HTTPException(status_code=400, detail="文件名不能为空")

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"不支持的文件格式：{ext}，支持格式：{ALLOWED_EXTENSIONS}"
        )


async def _read_image_from_upload(file: UploadFile) -> Image.Image:
    """从上传文件读取 PIL Image"""
    try:
        content = await file.read()
        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(status_code=413, detail=f"文件大小超过 {MAX_FILE_SIZE // 1024 // 1024}MB 限制")

        img = Image.open(io.BytesIO(content))
        return img
    except Exception as e:
        logger.error(f"图像读取失败: {e}")
        raise HTTPException(status_code=400, detail=f"无法读取图像文件: {str(e)}")


def _build_watermark_payload(metadata: EmbedMetadata) -> tuple:
    """
    根据 metadata 构建水印载荷

    Returns:
        (strategy, payload) 元组
    """
    # 优先使用配置的 AI 服务 ID 进行策略路由
    selector = WatermarkStrategySelector("config.yaml")
    strategy_result = selector.route_strategy(
        report_type=metadata.report_type,
        dept=metadata.dept,
        ai_service_id=metadata.ai_service_id,
    )

    timestamp = metadata.timestamp or datetime.now().isoformat()

    return strategy_result.strategy, strategy_result.rule_id, WatermarkPayload(
        model_version=metadata.model_version,
        timestamp=timestamp,
        ai_service_id=metadata.ai_service_id or "unknown",
        report_type=metadata.report_type,
        dept=metadata.dept,
    )


# =============================================================================
# Routes Factory
# =============================================================================

def create_embed_routes(
    config_path: str | Path = "config.yaml",
    strategy_selector: Optional[WatermarkStrategySelector] = None,
) -> list:
    """
    创建嵌入路由

    Args:
        config_path: 配置文件路径
        strategy_selector: 策略选择器实例（可选）

    Returns:
        路由列表
    """
    # 延迟创建 selector（避免循环导入）
    _selector = strategy_selector

    def get_selector() -> WatermarkStrategySelector:
        nonlocal _selector
        if _selector is None:
            _selector = WatermarkStrategySelector(config_path)
        return _selector

    # =================================================================
    # POST /embed
    # =================================================================
    async def embed_report(
        file: UploadFile = File(..., description="AI 报告图像文件"),
        report_type: Optional[str] = Form(None, description="报告类型"),
        dept: Optional[str] = Form(None, description="科室"),
        ai_service_id: Optional[str] = Form(None, description="AI服务ID"),
        model_version: str = Form("v1.0.0", description="模型版本"),
        timestamp: Optional[str] = Form(None, description="时间戳"),
        strategy_override: Optional[str] = Form(None, description="强制水印策略：strong/weak/explicit"),
    ) -> Response:
        """
        嵌入水印到 AI 报告图像

        - 接收上传的 AI 报告图像
        - 根据 report_type × dept × ai_service_id 自动选择水印策略
        - 或通过 strategy_override 强制指定策略
        - 返回带水印的图像文件
        """
        # 验证文件
        _validate_file(file)

        # 构建 metadata
        metadata = EmbedMetadata(
            report_type=report_type,
            dept=dept,
            ai_service_id=ai_service_id,
            model_version=model_version,
            timestamp=timestamp or datetime.now().isoformat(),
        )

        # 读取图像
        img = await _read_image_from_upload(file)

        # 确定策略
        if strategy_override and strategy_override in ('strong', 'weak', 'explicit'):
            watermark_type = strategy_override
            rule_id = None
        else:
            selector = get_selector()
            strategy_result = selector.route_strategy(
                report_type=metadata.report_type,
                dept=metadata.dept,
                ai_service_id=metadata.ai_service_id,
            )
            watermark_type = strategy_result.strategy
            rule_id = strategy_result.rule_id

        # 构造 payload
        timestamp_str = metadata.timestamp or datetime.now().isoformat()
        payload = WatermarkPayload(
            model_version=metadata.model_version,
            timestamp=timestamp_str,
            ai_service_id=metadata.ai_service_id or "unknown",
            report_type=metadata.report_type,
            dept=metadata.dept,
        )

        # 根据策略执行嵌入
        try:
            if watermark_type == 'strong':
                embedder = StrongWatermarkEmbedder()
                result: StrongEmbedResult = embedder.embed(img, payload)
            elif watermark_type == 'explicit':
                embedder = ExplicitWatermarkGenerator()
                exp_payload = ExplicitWatermarkPayload(
                    model_version=metadata.model_version,
                    timestamp=timestamp_str,
                    ai_service_id=metadata.ai_service_id or "unknown",
                )
                result = embedder.embed(img, exp_payload)
            else:  # weak
                embedder = WeakWatermarkEmbedder()
                weak_payload = WeakWatermarkPayload(
                    model_version=metadata.model_version,
                    timestamp=timestamp_str,
                    ai_service_id=metadata.ai_service_id or "unknown",
                )
                result = embedder.embed(img, weak_payload)

            if not result.success:
                raise HTTPException(status_code=500, detail=result.error_message or "水印嵌入失败")

            # 保存到 BytesIO
            output = io.BytesIO()
            img_format = Path(file.filename or "output.png").suffix.lower()[1:]
            if img_format == 'jpg':
                img_format = 'jpeg'
            result.watermarked_image.save(output, format=img_format.upper())
            output.seek(0)

            # 确定输出格式
            ext = Path(file.filename or "output.png").suffix.lower()
            media_type_map = {
                '.png': 'image/png',
                '.jpg': 'image/jpeg',
                '.jpeg': 'image/jpeg',
                '.bmp': 'image/bmp',
                '.tiff': 'image/tiff',
                '.tif': 'image/tiff',
            }
            media_type = media_type_map.get(ext, 'image/png')

            logger.info(
                f"水印嵌入成功: {watermark_type}, file={file.filename}, "
                f"report_type={report_type}, dept={dept}"
            )

            return Response(
                content=output.getvalue(),
                media_type=media_type,
                headers={
                    "X-Watermark-Type": watermark_type,
                    "X-Rule-Id": str(rule_id) if rule_id else "",
                    "X-Content-Disposition": f'attachment; filename="watermarked{ext}"',
                }
            )

        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"水印嵌入异常: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"水印嵌入失败: {str(e)}")

    # =================================================================
    # GET /embed/formats (支持格式查询)
    # =================================================================
    async def get_supported_formats() -> Dict[str, Any]:
        """查询支持的图像格式"""
        return {
            "supported_formats": list(ALLOWED_EXTENSIONS),
            "max_file_size_mb": MAX_FILE_SIZE // 1024 // 1024,
            "watermark_types": ["strong", "weak", "explicit"],
        }

    return [
        ("/embed", embed_report, ["POST"]),
        ("/embed/formats", get_supported_formats, ["GET"]),
    ]


# =============================================================================
# Standalone Embed Router (for FastAPI inclusion)
# =============================================================================

class EmbedRouter:
    """
    水印嵌入路由类
    用于注册到 FastAPI 应用
    """

    def __init__(self, config_path: str | Path = "config.yaml"):
        self.config_path = Path(config_path)
        self._strategy_selector: Optional[WatermarkStrategySelector] = None

    @property
    def strategy_selector(self) -> WatermarkStrategySelector:
        if self._strategy_selector is None:
            self._strategy_selector = WatermarkStrategySelector(self.config_path)
        return self._strategy_selector

    def get_routes(self) -> list:
        """获取路由列表"""
        return create_embed_routes(
            config_path=self.config_path,
            strategy_selector=self.strategy_selector,
        )