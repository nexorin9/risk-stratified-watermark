"""
测试：显式标注水印生成器
"""
import pytest
import numpy as np
from PIL import Image, ImageDraw
from pathlib import Path

from src.watermark_explicit import (
    ExplicitWatermarkGenerator,
    ExplicitWatermarkPayload,
    WatermarkPosition,
    embed_explicit_watermark,
    DEFAULT_TEXT_CN,
    DEFAULT_TEXT_EN,
)


@pytest.fixture
def sample_image():
    """创建 256x256 测试图像（RGB）"""
    arr = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode='RGB')


@pytest.fixture
def sample_payload():
    """创建测试水印载荷"""
    return ExplicitWatermarkPayload(
        model_version="v1.0.0",
        timestamp="20240101120000",
        ai_service_id="CTBrain_Pneumonia",
    )


class TestExplicitWatermarkPayload:
    """显式标注载荷数据结构测试"""

    def test_to_dict(self, sample_payload):
        """测试 payload 转换为字典"""
        d = sample_payload.to_dict()
        assert isinstance(d, dict)
        assert d["v"] == "v1.0.0"
        assert d["aid"] == "CTBrain_Pneumonia"
        assert d["t"] == "explicit"


class TestExplicitWatermarkGenerator:
    """显式标注水印生成器测试"""

    def test_embed_bottom_right(self, sample_image, sample_payload):
        """右下角嵌入"""
        gen = ExplicitWatermarkGenerator(position=WatermarkPosition.BOTTOM_RIGHT)
        result = gen.embed(sample_image, sample_payload)

        assert result.success is True
        assert result.watermarked_image is not None
        assert result.watermarked_image.size == sample_image.size
        assert result.embed_metadata['method'] == "explicit"
        assert result.embed_metadata['position'] == WatermarkPosition.BOTTOM_RIGHT

    def test_embed_top_left(self, sample_image, sample_payload):
        """左上角嵌入"""
        gen = ExplicitWatermarkGenerator(position=WatermarkPosition.TOP_LEFT)
        result = gen.embed(sample_image, sample_payload)

        assert result.success is True
        assert result.watermarked_image.size == sample_image.size

    def test_embed_header(self, sample_image, sample_payload):
        """页眉位置嵌入"""
        gen = ExplicitWatermarkGenerator(position=WatermarkPosition.HEADER)
        result = gen.embed(sample_image, sample_payload)

        assert result.success is True
        assert result.watermarked_image.size == sample_image.size

    def test_embed_footer(self, sample_image, sample_payload):
        """页脚位置嵌入"""
        gen = ExplicitWatermarkGenerator(position=WatermarkPosition.FOOTER)
        result = gen.embed(sample_image, sample_payload)

        assert result.success is True
        assert result.watermarked_image.size == sample_image.size

    def test_embed_all_corners(self, sample_image, sample_payload):
        """四角嵌入"""
        gen = ExplicitWatermarkGenerator(position=WatermarkPosition.ALL_CORNERS)
        result = gen.embed(sample_image, sample_payload)

        assert result.success is True
        assert result.watermarked_image.size == sample_image.size
        assert result.embed_metadata['position'] == WatermarkPosition.ALL_CORNERS

    def test_custom_text(self, sample_image):
        """自定义文本嵌入"""
        gen = ExplicitWatermarkGenerator(
            text_cn="测试标注",
            text_en="Test Label",
            position=WatermarkPosition.TOP_RIGHT,
        )
        result = gen.embed_with_custom_text(
            sample_image,
            ["测试标注", "Test Label", "Custom Text"],
        )

        assert result.success is True
        assert result.watermarked_image is not None

    def test_custom_position(self, sample_image, sample_payload):
        """自定义位置覆盖"""
        gen = ExplicitWatermarkGenerator(position=WatermarkPosition.TOP_RIGHT)
        result = gen.embed_with_custom_text(
            sample_image,
            ["Custom"],
            position=WatermarkPosition.BOTTOM_LEFT,
        )

        assert result.success is True
        assert result.embed_metadata['position'] == WatermarkPosition.BOTTOM_LEFT

    def test_grayscale_conversion(self, sample_payload):
        """灰度图像自动转为 RGB"""
        gray_arr = np.random.randint(0, 256, (128, 128), dtype=np.uint8)
        gray_img = Image.fromarray(gray_arr, mode='L')

        gen = ExplicitWatermarkGenerator()
        result = gen.embed(gray_img, sample_payload)

        assert result.success is True
        assert result.watermarked_image.mode == 'RGB'

    def test_font_size_bounds(self, sample_image, sample_payload):
        """字体大小边界"""
        # 极小图像
        small_arr = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
        small_img = Image.fromarray(small_arr, mode='RGB')

        gen = ExplicitWatermarkGenerator()
        result = gen.embed(small_img, sample_payload)
        assert result.success is True

        # 极大图像
        large_arr = np.random.randint(0, 256, (2048, 2048, 3), dtype=np.uint8)
        large_img = Image.fromarray(large_arr, mode='RGB')

        result = gen.embed(large_img, sample_payload)
        assert result.success is True


class TestConvenienceFunction:
    """便捷函数测试"""

    def test_embed_explicit_watermark(self, tmp_path, sample_image, sample_payload):
        """embed_explicit_watermark 便捷函数"""
        input_path = tmp_path / "input.png"
        output_path = tmp_path / "output.png"

        sample_image.save(input_path)

        success = embed_explicit_watermark(
            input_path,
            output_path,
            model_version="v1.0.0",
            ai_service_id="CTBrain_Pneumonia",
        )

        assert success is True
        assert output_path.exists()

    def test_embed_with_position(self, tmp_path, sample_image, sample_payload):
        """指定位置嵌入"""
        input_path = tmp_path / "input.png"
        output_path = tmp_path / "output.png"

        sample_image.save(input_path)

        success = embed_explicit_watermark(
            input_path,
            output_path,
            model_version="v1.0.0",
            ai_service_id="CTBrain_Pneumonia",
            position=WatermarkPosition.TOP_LEFT,
        )

        assert success is True

    def test_embed_with_custom_text(self, tmp_path, sample_image):
        """自定义文本嵌入"""
        input_path = tmp_path / "input.png"
        output_path = tmp_path / "output.png"

        sample_image.save(input_path)

        # 使用便捷函数 + generator 实现自定义文本
        img = Image.open(input_path)
        gen = ExplicitWatermarkGenerator(
            text_cn="自定义",
            text_en="Custom",
            position=WatermarkPosition.BOTTOM_RIGHT,
        )
        result = gen.embed_with_custom_text(img, ["自定义", "Custom"])
        result.watermarked_image.save(output_path)

        assert output_path.exists()


class TestWatermarkVisibility:
    """水印可见性测试"""

    def test_watermark_is_visible(self, sample_image, sample_payload):
        """水印在图像上可见（像素有变化）"""
        gen = ExplicitWatermarkGenerator(position=WatermarkPosition.BOTTOM_RIGHT)
        result = gen.embed(sample_image, sample_payload)

        # 对比原始和带水印图像
        orig_arr = np.array(sample_image)
        wm_arr = np.array(result.watermarked_image)

        # 水印区域应有像素变化（不是所有像素都相同）
        diff = np.abs(orig_arr.astype(int) - wm_arr.astype(int)).sum()
        assert diff > 0, "水印图像应与原始图像有差异"

    def test_different_positions_produce_different_results(self, sample_image, sample_payload):
        """不同位置产生不同的嵌入结果"""
        gen1 = ExplicitWatermarkGenerator(position=WatermarkPosition.TOP_LEFT)
        gen2 = ExplicitWatermarkGenerator(position=WatermarkPosition.BOTTOM_RIGHT)

        result1 = gen1.embed(sample_image, sample_payload)
        result2 = gen2.embed(sample_image, sample_payload)

        arr1 = np.array(result1.watermarked_image)
        arr2 = np.array(result2.watermarked_image)

        # 四角时 TOP_LEFT 和 BOTTOM_RIGHT 结果不同
        assert not np.array_equal(arr1, arr2)


class TestEdgeCases:
    """边界情况测试"""

    def test_black_image(self, sample_payload):
        """全黑图像"""
        arr = np.zeros((128, 128, 3), dtype=np.uint8)
        img = Image.fromarray(arr, mode='RGB')

        gen = ExplicitWatermarkGenerator()
        result = gen.embed(img, sample_payload)

        assert result.success is True

    def test_white_image(self, sample_payload):
        """全白图像"""
        arr = np.ones((128, 128, 3), dtype=np.uint8) * 255
        img = Image.fromarray(arr, mode='RGB')

        gen = ExplicitWatermarkGenerator()
        result = gen.embed(img, sample_payload)

        assert result.success is True

    def test_very_long_text(self, sample_image, sample_payload):
        """超长文本"""
        long_text = "A" * 100
        gen = ExplicitWatermarkGenerator()
        result = gen.embed_with_custom_text(
            sample_image,
            [long_text],
        )

        # 应仍能处理
        assert result.success is True

    def test_multiline_text(self, sample_image, sample_payload):
        """多行文本"""
        gen = ExplicitWatermarkGenerator()
        result = gen.embed_with_custom_text(
            sample_image,
            ["Line 1", "Line 2", "Line 3"],
        )

        assert result.success is True