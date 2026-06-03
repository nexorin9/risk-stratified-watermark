"""
测试：弱水印嵌入与提取（LSB + PNG元数据）
"""
import pytest
import numpy as np
from PIL import Image
import io
import tempfile
from pathlib import Path

from src.watermark_weak import (
    WeakWatermarkEmbedder,
    WeakWatermarkPayload,
    LSBWatermarkEmbedder,
    PNGMetadataEmbedder,
    embed_weak_watermark,
    extract_weak_watermark,
)


@pytest.fixture
def sample_image():
    """创建 64x64 测试图像（RGB）"""
    arr = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode='RGB')


@pytest.fixture
def sample_payload():
    """创建测试水印载荷"""
    return WeakWatermarkPayload(
        model_version="v1.0.0",
        timestamp="20240101120000",
        ai_service_id="CTBrain_Pneumonia",
    )


class TestWeakWatermarkPayload:
    """WeakWatermarkPayload 数据结构测试"""

    def test_to_bytes_conversion(self, sample_payload):
        """测试 payload 转换为字节"""
        data = sample_payload.to_bytes()
        assert isinstance(data, bytes)
        assert len(data) > 0
        # 验证可以 JSON 解析
        import json
        obj = json.loads(data.decode('utf-8'))
        assert obj["v"] == "v1.0.0"
        assert obj["aid"] == "CTBrain_Pneumonia"

    def test_from_bytes_roundtrip(self, sample_payload):
        """测试字节来回转换"""
        data = sample_payload.to_bytes()
        restored = WeakWatermarkPayload.from_bytes(data)
        assert restored.model_version == sample_payload.model_version
        assert restored.timestamp == sample_payload.timestamp
        assert restored.ai_service_id == sample_payload.ai_service_id

    def test_to_lsb_bits(self, sample_payload):
        """测试 LSB 比特转换"""
        bits = sample_payload.to_lsb_bits()
        assert len(bits) == 1024  # LSB_BITS_RESERVED
        assert all(b in (0, 1) for b in bits)

    def test_from_lsb_bits_roundtrip(self, sample_payload):
        """测试 LSB 比特来回转换"""
        bits = sample_payload.to_lsb_bits()
        restored = WeakWatermarkPayload.from_lsb_bits(bits)
        assert restored is not None
        assert restored.ai_service_id == sample_payload.ai_service_id


class TestLSBWatermarkEmbedder:
    """LSB 水印嵌入器测试"""

    def test_embed_success(self, sample_image, sample_payload):
        """成功嵌入 LSB 水印"""
        embedder = LSBWatermarkEmbedder()
        result = embedder.embed(sample_image, sample_payload)

        assert result.success is True
        assert result.watermarked_image is not None
        assert result.embed_metadata['method'] == "LSB"
        assert result.embed_metadata['bits_embedded'] > 0

    def test_embed_preserves_image_size(self, sample_image, sample_payload):
        """嵌入后图像尺寸不变"""
        embedder = LSBWatermarkEmbedder()
        result = embedder.embed(sample_image, sample_payload)

        assert result.watermarked_image.size == sample_image.size

    def test_embed_produces_slight_changes(self, sample_image, sample_payload):
        """嵌入后图像数据发生轻微变化"""
        embedder = LSBWatermarkEmbedder()
        result = embedder.embed(sample_image, sample_payload)

        orig_arr = np.array(sample_image)
        wm_arr = np.array(result.watermarked_image)
        # LSB 只改 1 位，像素变化数量应该有限
        changed_pixels = np.sum(orig_arr[:, :, 0] != wm_arr[:, :, 0])
        total_pixels = orig_arr.shape[0] * orig_arr.shape[1]
        # 变化像素不超过 20%（LSB 嵌入的特性）
        assert changed_pixels < total_pixels * 0.2

    def test_extract_success(self, sample_image, sample_payload):
        """成功提取 LSB 水印"""
        embedder = LSBWatermarkEmbedder()
        embed_result = embedder.embed(sample_image, sample_payload)

        extract_result = embedder.extract(embed_result.watermarked_image)
        assert extract_result.success is True
        assert extract_result.payload is not None
        assert extract_result.confidence > 0.5
        assert extract_result.detection_method == "lsb"

    def test_extract_without_watermark(self, sample_image):
        """无水印图像提取时失败"""
        embedder = LSBWatermarkEmbedder()
        result = embedder.extract(sample_image)

        # 无水印时应返回失败或低置信度
        assert result.success is False or result.confidence < 0.5

    def test_grayscale_conversion(self, sample_payload):
        """灰度图像自动转为 RGB"""
        # 创建灰度图像
        gray_arr = np.random.randint(0, 256, (64, 64), dtype=np.uint8)
        gray_img = Image.fromarray(gray_arr, mode='L')

        embedder = LSBWatermarkEmbedder()
        result = embedder.embed(gray_img, sample_payload)

        assert result.success is True
        assert result.watermarked_image.mode == 'RGB'


class TestPNGMetadataEmbedder:
    """PNG 元数据嵌入器测试"""

    def test_embed_success(self, sample_payload):
        """成功嵌入 PNG 元数据"""
        # 创建 RGB PNG 图像
        arr = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
        img = Image.fromarray(arr, mode='RGB')

        embedder = PNGMetadataEmbedder()
        result = embedder.embed(img, sample_payload)

        assert result.success is True
        assert result.watermarked_image is not None
        assert result.embed_metadata['method'] == "PNG-metadata"

    def test_extract_success(self, sample_payload):
        """成功提取 PNG 元数据"""
        # 创建 RGB PNG 图像
        arr = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
        img = Image.fromarray(arr, mode='RGB')

        embedder = PNGMetadataEmbedder()
        embed_result = embedder.embed(img, sample_payload)

        extract_result = embedder.extract(embed_result.watermarked_image)
        assert extract_result.success is True
        assert extract_result.payload is not None
        assert extract_result.detection_method == "metadata"

    def test_extract_without_watermark(self, sample_payload):
        """无水印 PNG 提取时失败"""
        # 创建无元数据的 PNG
        arr = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
        img = Image.fromarray(arr, mode='RGB')

        embedder = PNGMetadataEmbedder()
        result = embedder.extract(img)

        assert result.success is False

    def test_metadata_preserves_image_exactly(self, sample_payload):
        """PNG 元数据嵌入完全保留原始图像"""
        arr = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
        img = Image.fromarray(arr, mode='RGB')

        embedder = PNGMetadataEmbedder()
        result = embedder.embed(img, sample_payload)

        # 对比原始图像和带水印图像的像素值
        orig_arr = np.array(img)
        wm_arr = np.array(result.watermarked_image)
        # PNG 元数据不修改像素
        assert np.array_equal(orig_arr, wm_arr)


class TestWeakWatermarkEmbedder:
    """统一弱水印接口测试"""

    def test_auto_select_lsb_for_jpeg(self, sample_image, sample_payload):
        """JPEG 格式自动选择 LSB 模式"""
        embedder = WeakWatermarkEmbedder()
        result = embedder.embed(sample_image, sample_payload, output_format="JPEG")

        assert result.success is True
        assert result.watermarked_image is not None

    def test_auto_select_metadata_for_png(self, sample_payload):
        """PNG 格式自动选择元数据模式"""
        arr = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
        img = Image.fromarray(arr, mode='RGB')

        embedder = WeakWatermarkEmbedder()
        result = embedder.embed(img, sample_payload, output_format="PNG")

        assert result.success is True
        assert result.embed_metadata['method'] == "PNG-metadata"

    def test_force_lsb_mode(self, sample_image, sample_payload):
        """强制 LSB 模式"""
        embedder = WeakWatermarkEmbedder(force_mode="lsb")
        result = embedder.embed(sample_image, sample_payload)

        assert result.success is True
        assert result.embed_metadata['method'] == "LSB"

    def test_extract_auto_detects_method(self, sample_payload):
        """提取时自动检测嵌入方法"""
        arr = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
        img = Image.fromarray(arr, mode='RGB')

        embedder = WeakWatermarkEmbedder()
        embed_result = embedder.embed(img, sample_payload)

        extract_result = embedder.extract(embed_result.watermarked_image)
        assert extract_result.success is True


class TestConvenienceFunctions:
    """便捷函数测试"""

    def test_embed_weak_watermark_function(self, tmp_path, sample_image, sample_payload):
        """embed_weak_watermark 便捷函数"""
        input_path = tmp_path / "input.png"
        output_path = tmp_path / "output.png"

        sample_image.save(input_path)

        success = embed_weak_watermark(
            input_path,
            output_path,
            model_version="v1.0.0",
            ai_service_id="CTBrain_Pneumonia",
        )

        assert success is True
        assert output_path.exists()

    def test_extract_weak_watermark_function(self, tmp_path, sample_image, sample_payload):
        """extract_weak_watermark 便捷函数"""
        input_path = tmp_path / "input.png"
        sample_image.save(input_path)

        # 先嵌入
        embed_weak_watermark(
            input_path,
            input_path,
            model_version="v1.0.0",
            ai_service_id="CTBrain_Pneumonia",
        )

        # 再提取
        payload = extract_weak_watermark(input_path)
        assert payload is not None
        assert payload.ai_service_id == "CTBrain_Pneumonia"


class TestFileSizeConstraint:
    """文件大小变化约束测试"""

    def test_lsb_file_size_change_within_5_percent(self, tmp_path, sample_payload):
        """LSB 嵌入后图像文件大小变化 <5%"""
        # 创建较大图像以便测量文件大小
        arr = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)
        img = Image.fromarray(arr, mode='RGB')

        # 保存原始图像
        input_path = tmp_path / "input.png"
        img.save(input_path, format='PNG')
        original_size = input_path.stat().st_size

        # 嵌入水印
        embedder = WeakWatermarkEmbedder(force_mode="lsb")
        result = embedder.embed(img, sample_payload)

        output_path = tmp_path / "output.png"
        result.watermarked_image.save(output_path, format='PNG')
        watermarked_size = output_path.stat().st_size

        # 验证文件大小变化 <5%
        size_change_ratio = abs(watermarked_size - original_size) / original_size
        assert size_change_ratio < 0.05, f"文件大小变化 {size_change_ratio:.2%} 超过 5% 限制"


class TestEdgeCases:
    """边界情况测试"""

    def test_black_image(self, sample_payload):
        """全黑图像"""
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        img = Image.fromarray(arr, mode='RGB')

        embedder = LSBWatermarkEmbedder()
        result = embedder.embed(img, sample_payload)

        assert result.success is True

    def test_white_image(self, sample_payload):
        """全白图像"""
        arr = np.ones((64, 64, 3), dtype=np.uint8) * 255
        img = Image.fromarray(arr, mode='RGB')

        embedder = LSBWatermarkEmbedder()
        result = embedder.embed(img, sample_payload)

        assert result.success is True

    def test_identical_pixel_image(self, sample_payload):
        """全相同像素图像"""
        arr = np.ones((64, 64, 3), dtype=np.uint8) * 128
        img = Image.fromarray(arr, mode='RGB')

        embedder = LSBWatermarkEmbedder()
        result = embedder.embed(img, sample_payload)

        assert result.success is True