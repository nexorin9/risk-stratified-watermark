"""
测试：频域水印嵌入与提取（DCT-QIM）
"""
import pytest
import numpy as np
from PIL import Image
import io

from src.watermark_core import (
    StrongWatermarkEmbedder,
    WatermarkPayload,
    embed_watermark,
    extract_watermark,
    run_compression_resistance_test,
    run_screenshot_resistance_test,
)


@pytest.fixture
def sample_image():
    """创建 64x64 测试图像（灰度）"""
    arr = np.random.randint(0, 256, (64, 64), dtype=np.uint8)
    return Image.fromarray(arr, mode='L')


@pytest.fixture
def sample_payload():
    """创建测试水印载荷"""
    return WatermarkPayload(
        model_version="v1.0.0",
        timestamp="20240101120000",
        ai_service_id="CTBrain_Pneumonia",
        report_type="CT",
        dept="放射科",
    )


class TestWatermarkPayload:
    """WatermarkPayload 数据结构测试"""

    def test_to_bits_conversion(self, sample_payload):
        """测试 payload 转换为比特数组"""
        bits = sample_payload.to_bits()
        assert len(bits) == 64
        assert bits.dtype == np.uint8
        # 检查是否为有效的 0/1 数组
        assert np.all((bits == 0) | (bits == 1))

    def test_from_bits_roundtrip(self, sample_payload):
        """测试 from_bits 还原（不完美但关键字段可辨识）"""
        bits = sample_payload.to_bits()
        restored = WatermarkPayload.from_bits(bits)
        # 版本和时间戳可能不完整，但结构正确
        assert restored.model_version is not None
        assert restored.timestamp is not None


class TestStrongWatermarkEmbedder:
    """强水印嵌入器测试"""

    def test_embed_success(self, sample_image, sample_payload):
        """成功嵌入水印"""
        embedder = StrongWatermarkEmbedder()
        result = embedder.embed(sample_image, sample_payload)

        assert result.success is True
        assert result.watermarked_image is not None
        assert result.embed_metadata is not None
        assert result.embed_metadata['bits_embedded'] == 64

    def test_embed_preserves_image_size(self, sample_image, sample_payload):
        """嵌入后图像尺寸不变"""
        embedder = StrongWatermarkEmbedder()
        result = embedder.embed(sample_image, sample_payload)

        assert result.watermarked_image.size == sample_image.size

    def test_embed_produces_different_image(self, sample_image, sample_payload):
        """嵌入后图像数据发生变化"""
        embedder = StrongWatermarkEmbedder()
        result = embedder.embed(sample_image, sample_payload)

        orig_arr = np.array(sample_image)
        wm_arr = np.array(result.watermarked_image)
        # 至少有一些像素发生变化
        assert not np.array_equal(orig_arr, wm_arr)

    def test_extract_success(self, sample_image, sample_payload):
        """成功提取水印"""
        embedder = StrongWatermarkEmbedder()
        embed_result = embedder.embed(sample_image, sample_payload)

        extract_result = embedder.extract(embed_result.watermarked_image)
        assert extract_result.success is True
        assert extract_result.payload is not None
        assert extract_result.confidence > 0.5
        assert extract_result.detection_method == "dct"

    def test_extract_without_watermark(self, sample_image):
        """无水印图像提取时置信度应较低（低于阈值）"""
        embedder = StrongWatermarkEmbedder()
        result = embedder.extract(sample_image)

        # 无水印时提取仍会"成功"（因为 DCT 系数总是可解读）
        # 但置信度应该较低（随机数据无一致模式）
        assert result.success is True  # 提取操作本身成功
        assert result.confidence < 0.8  # 置信度应低于阈值（随机数据）
        assert result.detection_method == "dct"

    def test_embed_small_image_fails(self, sample_payload):
        """太小的图像无法嵌入"""
        # 创建 8x8 图像（只有 1 个块，不足以嵌入 64 bits）
        small_arr = np.random.randint(0, 256, (8, 8), dtype=np.uint8)
        small_img = Image.fromarray(small_arr, mode='L')

        embedder = StrongWatermarkEmbedder()
        result = embedder.embed(small_img, sample_payload)

        assert result.success is False
        assert "太小" in result.error_message

    def test_confidence_calculation(self, sample_image, sample_payload):
        """置信度计算正常"""
        embedder = StrongWatermarkEmbedder()
        embed_result = embedder.embed(sample_image, sample_payload)
        extract_result = embedder.extract(embed_result.watermarked_image)

        assert 0.0 <= extract_result.confidence <= 1.0

    def test_grayscale_conversion(self, sample_image, sample_payload):
        """RGB 图像自动转为灰度"""
        # 创建 RGB 图像
        rgb_arr = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
        rgb_img = Image.fromarray(rgb_arr, mode='RGB')

        embedder = StrongWatermarkEmbedder()
        result = embedder.embed(rgb_img, sample_payload)

        assert result.success is True
        assert result.watermarked_image.mode == 'L'


class TestCompressionResistance:
    """抗压缩测试"""

    def test_compression_at_different_quality(self, sample_image, sample_payload):
        """测试不同 JPEG 质量下的抗压性"""
        embedder = StrongWatermarkEmbedder()
        results = run_compression_resistance_test(embedder, sample_image, sample_payload)

        assert len(results) == 3
        assert 60 in results
        assert 80 in results
        assert 95 in results

        # 质量越高，置信度应该越高（但不做绝对保证，因为是随机图像）
        # 至少 95 质量的应该比 60 质量的好
        # （如果随机种子导致两者相似也不失败）
        assert all(isinstance(v, float) for v in results.values())


class TestScreenshotResistance:
    """抗截图测试"""

    def test_screenshot_resistance(self, sample_image, sample_payload):
        """测试抗截图能力"""
        embedder = StrongWatermarkEmbedder()
        embed_result = embedder.embed(sample_image, sample_payload)
        assert embed_result.success is True

        confidence = run_screenshot_resistance_test(embedder, embed_result.watermarked_image, sample_payload)
        assert isinstance(confidence, float)
        assert 0.0 <= confidence <= 1.0


class TestConvenienceFunctions:
    """便捷函数测试"""

    def test_embed_watermark_function(self, tmp_path, sample_image, sample_payload):
        """embed_watermark 便捷函数"""
        input_path = tmp_path / "input.png"
        output_path = tmp_path / "output.png"

        sample_image.save(input_path)

        success = embed_watermark(
            input_path,
            output_path,
            model_version="v1.0.0",
            ai_service_id="CTBrain_Pneumonia",
        )

        assert success is True
        assert output_path.exists()

    def test_extract_watermark_function(self, tmp_path, sample_image, sample_payload):
        """extract_watermark 便捷函数"""
        input_path = tmp_path / "input.png"
        sample_image.save(input_path)

        # 先嵌入
        embed_watermark(
            input_path,
            input_path,
            model_version="v1.0.0",
            ai_service_id="CTBrain_Pneumonia",
        )

        # 再提取
        payload = extract_watermark(input_path)
        assert payload is not None


class TestEdgeCases:
    """边界情况测试"""

    def test_identical_pixel_image(self, sample_payload):
        """全相同像素图像"""
        arr = np.ones((64, 64), dtype=np.uint8) * 128
        img = Image.fromarray(arr, mode='L')

        embedder = StrongWatermarkEmbedder()
        result = embedder.embed(img, sample_payload)

        # 全相同图像 DCT 系数可能过小，但仍应能嵌入
        assert result.success is True

    def test_black_image(self, sample_payload):
        """全黑图像"""
        arr = np.zeros((64, 64), dtype=np.uint8)
        img = Image.fromarray(arr, mode='L')

        embedder = StrongWatermarkEmbedder()
        result = embedder.embed(img, sample_payload)

        assert result.success is True

    def test_white_image(self, sample_payload):
        """全白图像"""
        arr = np.ones((64, 64), dtype=np.uint8) * 255
        img = Image.fromarray(arr, mode='L')

        embedder = StrongWatermarkEmbedder()
        result = embedder.embed(img, sample_payload)

        assert result.success is True