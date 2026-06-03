"""
测试：水印鲁棒性边界测试模块
"""
import pytest
import numpy as np
from PIL import Image
import io
import json
from pathlib import Path

from src.robustness_test import (
    AttackSimulator,
    AttackType,
    AttackResult,
    RobustnessTestRunner,
    RobustnessReport,
    generate_html_heatmap_report,
    run_robustness_test,
)
from src.watermark_core import StrongWatermarkEmbedder, WatermarkPayload
from src.detector_routes import detect_watermark


@pytest.fixture
def sample_image():
    """创建 256x256 测试图像（灰度）"""
    arr = np.random.randint(0, 256, (256, 256), dtype=np.uint8)
    return Image.fromarray(arr, mode='L')


@pytest.fixture
def sample_rgb_image():
    """创建 256x256 测试图像（RGB）"""
    arr = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode='RGB')


@pytest.fixture
def sample_payload():
    """创建测试水印载荷"""
    return WatermarkPayload(
        model_version="v1.0.0",
        timestamp="20240101120000",
        ai_service_id="CTBrain_Pneumonia",
    )


class TestAttackSimulator:
    """AttackSimulator 攻击模拟器测试"""

    def test_screenshot_attack(self, sample_image):
        """测试截图攻击"""
        result = AttackSimulator.screenshot_attack(sample_image, times=1)
        assert result is not None
        assert result.size == sample_image.size

    def test_screenshot_attack_twice(self, sample_image):
        """测试多次截图攻击"""
        result = AttackSimulator.screenshot_attack(sample_image, times=2)
        assert result is not None
        assert result.size == sample_image.size

    def test_jpeg_compression_attack(self, sample_image):
        """测试 JPEG 压缩攻击"""
        for quality in [60, 75, 85, 95]:
            result = AttackSimulator.jpeg_compression_attack(sample_image, quality=quality)
            assert result is not None
            assert result.size == sample_image.size

    def test_crop_attack(self, sample_image):
        """测试裁剪攻击"""
        result = AttackSimulator.crop_attack(sample_image, crop_ratio=0.1)
        # 裁剪后尺寸变小
        assert result.width < sample_image.width
        assert result.height < sample_image.height

    def test_rescale_attack_downscale(self, sample_image):
        """测试缩小攻击"""
        result = AttackSimulator.rescale_attack(sample_image, scale_factor=0.5)
        assert result is not None

    def test_rescale_attack_upscale(self, sample_image):
        """测试放大攻击"""
        result = AttackSimulator.rescale_attack(sample_image, scale_factor=1.5)
        assert result is not None

    def test_rotation_attack(self, sample_image):
        """测试旋转攻击"""
        result = AttackSimulator.rotation_attack(sample_image, angle=5)
        assert result is not None

    def test_noise_attack(self, sample_rgb_image):
        """测试噪声攻击"""
        result = AttackSimulator.noise_attack(sample_rgb_image, noise_level=0.05)
        assert result is not None

    def test_apply_attack_unknown_type(self, sample_image):
        """测试未知攻击类型返回原图"""
        result = AttackSimulator.apply_attack(sample_image, "unknown_attack", {})
        assert result == sample_image


class TestRobustnessTestRunner:
    """RobustnessTestRunner 测试"""

    def test_run_single_attack_test(self, sample_image, sample_payload):
        """测试单次攻击测试"""
        embedder = StrongWatermarkEmbedder()

        def detector(img):
            from src.detector_routes import detect_watermark
            return detect_watermark(img)

        runner = RobustnessTestRunner(embedder, detector)

        result = runner.run_single_attack_test(
            sample_image,
            sample_payload,
            AttackType.JPEG_COMPRESSION,
            {"quality": 80}
        )

        assert isinstance(result, AttackResult)
        assert result.attack_type == AttackType.JPEG_COMPRESSION
        assert "quality" in result.attack_params

    def test_run_robustness_suite(self, sample_image, sample_payload):
        """测试完整鲁棒性测试套件"""
        embedder = StrongWatermarkEmbedder()

        def detector(img):
            from src.detector_routes import detect_watermark
            return detect_watermark(img)

        runner = RobustnessTestRunner(embedder, detector)

        # 使用简化攻击配置加快测试
        attack_configs = {
            AttackType.JPEG_COMPRESSION: [
                {"quality": 80},
                {"quality": 95},
            ],
        }

        results = runner.run_robustness_suite(
            [sample_image],
            [sample_payload],
            attack_configs=attack_configs
        )

        assert len(results) > 0
        assert all(isinstance(r, AttackResult) for r in results)

    def test_generate_robustness_report(self, sample_image, sample_payload):
        """测试鲁棒性报告生成"""
        embedder = StrongWatermarkEmbedder()

        def detector(img):
            from src.detector_routes import detect_watermark
            return detect_watermark(img)

        runner = RobustnessTestRunner(embedder, detector)

        results = []
        for _ in range(5):
            result = runner.run_single_attack_test(
                sample_image,
                sample_payload,
                AttackType.JPEG_COMPRESSION,
                {"quality": 85}
            )
            results.append(result)

        report = runner.generate_robustness_report(results)

        assert isinstance(report, RobustnessReport)
        assert report.total_tests == 5
        assert report.detection_rate >= 0.0
        assert report.overall_confidence_avg >= 0.0


class TestHTMLReportGeneration:
    """HTML 报告生成测试"""

    def test_generate_html_heatmap_report(self, tmp_path):
        """测试 HTML 热力图报告生成"""
        # 创建模拟报告数据
        attack_results = [
            AttackResult(
                attack_type=AttackType.JPEG_COMPRESSION,
                attack_params={"quality": 80},
                detection_success=True,
                confidence=0.85,
                watermark_type_detected="strong"
            ),
            AttackResult(
                attack_type=AttackType.SCREENSHOT,
                attack_params={"times": 1},
                detection_success=False,
                confidence=0.3,
                watermark_type_detected="none"
            ),
        ]

        report = RobustnessReport(
            test_timestamp="2024-01-01T12:00:00",
            total_tests=2,
            successful_detections=1,
            detection_rate=0.5,
            attack_results=attack_results,
            weak_attack_types=[AttackType.SCREENSHOT],
            overall_confidence_avg=0.575,
            recommendations=["建议增强截图攻击抗性"]
        )

        output_path = tmp_path / "test_report.html"
        generate_html_heatmap_report(report, output_path)

        assert output_path.exists()

        # 验证 HTML 内容
        content = output_path.read_text(encoding='utf-8')
        assert "水印鲁棒性测试报告" in content
        assert "攻击类型 × 检测率热力图" in content
        assert "50.0%" in content  # 检测率


class TestConvenienceFunction:
    """便捷函数测试"""

    def test_run_robustness_test(self, sample_image, sample_payload):
        """测试 run_robustness_test 便捷函数"""
        embedder = StrongWatermarkEmbedder()

        def detector(img):
            from src.detector_routes import detect_watermark
            return detect_watermark(img)

        report = run_robustness_test(
            [sample_image],
            embedder,
            detector,
            payloads=[sample_payload]
        )

        assert isinstance(report, RobustnessReport)
        assert report.total_tests > 0

    def test_run_robustness_test_without_payloads(self, sample_image):
        """测试自动生成载荷"""
        embedder = StrongWatermarkEmbedder()

        def detector(img):
            from src.detector_routes import detect_watermark
            return detect_watermark(img)

        report = run_robustness_test(
            [sample_image],
            embedder,
            detector
        )

        assert isinstance(report, RobustnessReport)


class TestAttackResult:
    """AttackResult 数据类测试"""

    def test_attack_result_creation(self):
        """测试 AttackResult 创建"""
        result = AttackResult(
            attack_type=AttackType.JPEG_COMPRESSION,
            attack_params={"quality": 80},
            detection_success=True,
            confidence=0.9,
            watermark_type_detected="strong"
        )

        assert result.attack_type == AttackType.JPEG_COMPRESSION
        assert result.detection_success is True
        assert result.confidence == 0.9
        assert result.watermark_type_detected == "strong"

    def test_attack_result_with_error(self):
        """测试带错误信息的 AttackResult"""
        result = AttackResult(
            attack_type=AttackType.SCREENSHOT,
            attack_params={},
            detection_success=False,
            confidence=0.0,
            error_message="Test error"
        )

        assert result.detection_success is False
        assert result.error_message == "Test error"