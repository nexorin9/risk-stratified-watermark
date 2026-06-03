"""
M2 水印嵌入引擎显式标注分支：生成合规显式标注（文本水印/图标）
用于AI参与度低或水印不可行的场景

显式标注策略：
- 在图像四角或页眉页脚添加「AI参与」标注文字块
- 支持中英文字段（医院信息科可自定义）
- 文字采用半透明白底黑字，增加删除难度
- 抗删除设计：半透明背景 + 合理字体大小
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List
from dataclasses import dataclass
from datetime import datetime

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

# =============================================================================
# Constants
# =============================================================================

DEFAULT_TEXT_CN = "AI参与"
DEFAULT_TEXT_EN = "AI-Assisted"
DEFAULT_FONT_SIZE_RATIO = 0.04  # 字体大小为图像高度的 4%
MIN_FONT_SIZE = 12
MAX_FONT_SIZE = 72
BACKGROUND_OPACITY = 128  # 半透明背景 (0-255)
TEXT_COLOR = (0, 0, 0)  # 黑色文字
BACKGROUND_COLOR = (255, 255, 255)  # 白色背景


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class ExplicitWatermarkPayload:
    """显式标注载荷数据结构"""
    model_version: str
    timestamp: str
    ai_service_id: str
    watermark_type: str = "explicit"

    def to_dict(self) -> Dict[str, str]:
        return {
            "v": self.model_version,
            "ts": self.timestamp,
            "aid": self.ai_service_id,
            "t": self.watermark_type,
        }


@dataclass
class ExplicitEmbedResult:
    """显式标注嵌入结果"""
    success: bool
    watermarked_image: Optional[Image.Image] = None
    error_message: Optional[str] = None
    embed_metadata: Optional[Dict[str, Any]] = None


# =============================================================================
# Position Enum
# =============================================================================

class WatermarkPosition:
    """水印位置枚举"""
    TOP_LEFT = "top_left"
    TOP_RIGHT = "top_right"
    BOTTOM_LEFT = "bottom_left"
    BOTTOM_RIGHT = "bottom_right"
    HEADER = "header"
    FOOTER = "footer"
    ALL_CORNERS = "all_corners"


# =============================================================================
# Explicit Watermark Generator
# =============================================================================

class ExplicitWatermarkGenerator:
    """
    显式标注水印生成器

    嵌入策略：
    - 在图像指定位置添加文本标注框
    - 文本框采用半透明白底 + 黑字，提高可见性同时增加删除难度
    - 支持多种位置配置：四角、页眉、页脚

    配置参数：
    - text_cn: 中文标注文本
    - text_en: 英文标注文本
    - position: 标注位置
    - font_size: 字体大小（像素），默认按图像比例自动计算
    - background_opacity: 背景透明度 (0-255)
    """

    def __init__(
        self,
        text_cn: str = DEFAULT_TEXT_CN,
        text_en: str = DEFAULT_TEXT_EN,
        position: str = WatermarkPosition.BOTTOM_RIGHT,
        font_size: Optional[int] = None,
        background_opacity: int = BACKGROUND_OPACITY,
    ):
        self.text_cn = text_cn
        self.text_en = text_en
        self.position = position
        self.font_size = font_size
        self.background_opacity = background_opacity

    def _calculate_font_size(self, img: Image.Image) -> int:
        """根据图像大小计算字体大小"""
        if self.font_size is not None:
            return min(self.font_size, MAX_FONT_SIZE)

        h = img.height
        calculated = int(h * DEFAULT_FONT_SIZE_RATIO)
        return max(MIN_FONT_SIZE, min(calculated, MAX_FONT_SIZE))

    def _load_font(self, size: int) -> ImageFont.FreeTypeFont:
        """加载字体"""
        try:
            # 尝试使用系统字体
            return ImageFont.truetype("arial.ttf", size)
        except Exception:
            try:
                # 尝试中文字体
                return ImageFont.truetype("msyh.ttc", size)
            except Exception:
                # 回退到默认字体
                return ImageFont.load_default()

    def _get_text_extent(self, draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> Tuple[int, int]:
        """获取文本边界框大小"""
        try:
            left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
            return right - left, bottom - top
        except Exception:
            # 默认大小估算
            return len(text) * font.size // 2, font.size

    def _create_watermark_overlay(
        self,
        img: Image.Image,
        text_lines: List[str],
        position: str,
    ) -> Image.Image:
        """
        在图像上创建水印覆盖层

        Args:
            img: 原始图像
            text_lines: 文本行列表
            position: 位置标识

        Returns:
            带水印的图像副本
        """
        # 确保 RGB
        if img.mode != 'RGB':
            img = img.convert('RGB')

        result = img.copy()
        draw = ImageDraw.Draw(result)

        # 计算字体大小
        font_size = self._calculate_font_size(img)
        font = self._load_font(font_size)

        # 计算文本框大小
        line_heights = []
        line_widths = []
        for line in text_lines:
            w, h = self._get_text_extent(draw, line, font)
            line_widths.append(w)
            line_heights.append(h)

        max_width = max(line_widths) if line_widths else font_size * 4
        total_height = sum(line_heights) + (len(text_lines) - 1) * 4 if text_lines else font_size

        # 计算位置偏移
        padding = 8
        margin = max(font_size // 2, 10)

        # 根据位置确定文本框左上角
        if position == WatermarkPosition.TOP_LEFT:
            x = margin
            y = margin
        elif position == WatermarkPosition.TOP_RIGHT:
            x = img.width - max_width - margin - padding * 2
            y = margin
        elif position == WatermarkPosition.BOTTOM_LEFT:
            x = margin
            y = img.height - total_height - margin - padding * 2
        elif position == WatermarkPosition.BOTTOM_RIGHT:
            x = img.width - max_width - margin - padding * 2
            y = img.height - total_height - margin - padding * 2
        elif position == WatermarkPosition.HEADER:
            x = (img.width - max_width) // 2
            y = margin
        elif position == WatermarkPosition.FOOTER:
            x = (img.width - max_width) // 2
            y = img.height - total_height - margin - padding * 2
        else:
            # 默认右下角
            x = img.width - max_width - margin - padding * 2
            y = img.height - total_height - margin - padding * 2

        # 绘制半透明背景矩形
        bg_box = [
            (x - padding, y - padding),
            (x + max_width + padding, y + total_height + padding)
        ]

        # 创建半透明背景
        overlay = Image.new('RGBA', result.size, (255, 255, 255, 0))
        overlay_draw = ImageDraw.Draw(overlay)

        # 使用半透明白底
        bg_color = (*BACKGROUND_COLOR, self.background_opacity)
        overlay_draw.rectangle(bg_box, fill=bg_color)

        # 合成到原图
        if result.mode == 'RGB':
            result = result.convert('RGBA')
        result = Image.alpha_composite(result, overlay)
        result = result.convert('RGB')
        draw = ImageDraw.Draw(result)

        # 绘制文本
        current_y = y
        for line in text_lines:
            draw.text((x, current_y), line, font=font, fill=TEXT_COLOR)
            current_y += font_size + 4

        return result

    def embed(self, img: Image.Image, payload: ExplicitWatermarkPayload) -> ExplicitEmbedResult:
        """
        将显式标注嵌入到图像中

        Args:
            img: PIL Image 对象
            payload: ExplicitWatermarkPayload 数据结构

        Returns:
            ExplicitEmbedResult: 包含嵌入结果和带水印图像
        """
        try:
            # 准备文本内容
            text_lines = [
                f"{self.text_cn}",
                f"{self.text_en}",
                f"v{payload.model_version}",
                f"{payload.timestamp[:10]}",
            ]

            # 单位置嵌入
            if self.position != WatermarkPosition.ALL_CORNERS:
                result_img = self._create_watermark_overlay(img, text_lines, self.position)
            else:
                # 多位置嵌入：四角
                positions = [
                    WatermarkPosition.TOP_LEFT,
                    WatermarkPosition.TOP_RIGHT,
                    WatermarkPosition.BOTTOM_LEFT,
                    WatermarkPosition.BOTTOM_RIGHT,
                ]

                result_img = img.copy()
                if result_img.mode != 'RGB':
                    result_img = result_img.convert('RGB')

                for pos in positions:
                    result_img = self._create_watermark_overlay(result_img, text_lines, pos)

            return ExplicitEmbedResult(
                success=True,
                watermarked_image=result_img,
                embed_metadata={
                    "method": "explicit",
                    "position": self.position,
                    "text_cn": self.text_cn,
                    "text_en": self.text_en,
                    "payload": payload.to_dict(),
                }
            )

        except Exception as e:
            logger.error(f"显式标注嵌入失败: {e}")
            return ExplicitEmbedResult(success=False, error_message=str(e))

    def embed_with_custom_text(
        self,
        img: Image.Image,
        text_lines: List[str],
        position: Optional[str] = None,
    ) -> ExplicitEmbedResult:
        """
        使用自定义文本嵌入显式标注

        Args:
            img: PIL Image 对象
            text_lines: 自定义文本行列表
            position: 位置（默认使用 self.position）

        Returns:
            ExplicitEmbedResult
        """
        try:
            pos = position or self.position

            if pos != WatermarkPosition.ALL_CORNERS:
                result_img = self._create_watermark_overlay(img, text_lines, pos)
            else:
                positions = [
                    WatermarkPosition.TOP_LEFT,
                    WatermarkPosition.TOP_RIGHT,
                    WatermarkPosition.BOTTOM_LEFT,
                    WatermarkPosition.BOTTOM_RIGHT,
                ]

                result_img = img.copy()
                if result_img.mode != 'RGB':
                    result_img = result_img.convert('RGB')

                for p in positions:
                    result_img = self._create_watermark_overlay(result_img, text_lines, p)

            return ExplicitEmbedResult(
                success=True,
                watermarked_image=result_img,
                embed_metadata={
                    "method": "explicit",
                    "position": pos,
                    "custom_text": True,
                }
            )

        except Exception as e:
            logger.error(f"显式标注嵌入失败: {e}")
            return ExplicitEmbedResult(success=False, error_message=str(e))


# =============================================================================
# Convenience Functions
# =============================================================================

def embed_explicit_watermark(
    image_path: str | Path,
    output_path: str | Path,
    model_version: str = "v1.0.0",
    ai_service_id: str = "unknown",
    timestamp: Optional[str] = None,
    position: str = WatermarkPosition.BOTTOM_RIGHT,
    text_cn: str = DEFAULT_TEXT_CN,
    text_en: str = DEFAULT_TEXT_EN,
) -> bool:
    """
    便捷函数：嵌入显式标注水印到图像文件

    Args:
        image_path: 输入图像路径
        output_path: 输出图像路径
        model_version: 模型版本
        ai_service_id: AI服务ID
        timestamp: 时间戳（默认为当前时间）
        position: 标注位置
        text_cn: 中文标注文本
        text_en: 英文标注文本

    Returns:
        是否成功
    """
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")

    img = Image.open(image_path)
    generator = ExplicitWatermarkGenerator(
        text_cn=text_cn,
        text_en=text_en,
        position=position,
    )

    payload = ExplicitWatermarkPayload(
        model_version=model_version,
        timestamp=timestamp,
        ai_service_id=ai_service_id,
    )

    result = generator.embed(img, payload)
    if result.success and result.watermarked_image:
        result.watermarked_image.save(output_path)
        return True
    return False


# =============================================================================
# Exports
# =============================================================================

__all__ = [
    "ExplicitWatermarkGenerator",
    "ExplicitWatermarkPayload",
    "ExplicitEmbedResult",
    "WatermarkPosition",
    "embed_explicit_watermark",
    "DEFAULT_TEXT_CN",
    "DEFAULT_TEXT_EN",
]