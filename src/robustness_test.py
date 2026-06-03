"""
M3+M2 联动：水印鲁棒性测试工具
模拟截图、重压缩、重新编辑等攻击，量化检测成功率边界
为信息科提供「可接受风险敞口」评估依据
"""
from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import base64

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


# =============================================================================
# Attack Types
# =============================================================================

class AttackType:
    """攻击类型枚举"""
    SCREENSHOT = "screenshot"
    JPEG_COMPRESSION = "jpeg_compression"
    CROP = "crop"
    RESCALE = "rescale"
    ROTATION = "rotation"
    NOISE = "noise"


# =============================================================================
# Attack Result
# =============================================================================

@dataclass
class AttackResult:
    """单次攻击测试结果"""
    attack_type: str
    attack_params: Dict[str, Any]
    detection_success: bool
    confidence: float
    watermark_type_detected: Optional[str] = None
    payload_recovered: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None


@dataclass
class RobustnessReport:
    """鲁棒性测试报告"""
    test_timestamp: str
    total_tests: int
    successful_detections: int
    detection_rate: float  # 0-1
    attack_results: List[AttackResult]
    weak_attack_types: List[str]  # 检测率 < 90% 的攻击类型
    overall_confidence_avg: float
    recommendations: List[str]


# =============================================================================
# Attack Simulator
# =============================================================================

class AttackSimulator:
    """
    攻击模拟器：模拟各种攻击场景

    支持的攻击类型：
    - screenshot: 截图攻击（模拟截屏后重新保存）
    - jpeg_compression: JPEG 压缩攻击（不同质量因子）
    - crop: 裁剪攻击
    - rescale: 缩放攻击
    - rotation: 旋转攻击
    - noise: 噪声攻击
    """

    @staticmethod
    def screenshot_attack(img: Image.Image, times: int = 2, jpeg_quality: int = 85) -> Image.Image:
        """
        模拟截图攻击

        Args:
            img: 输入图像
            times: 截图次数（每次模拟一次截屏+保存）
            jpeg_quality: 中间 JPEG 保存质量

        Returns:
            攻击后的图像
        """
        result = img
        for _ in range(times):
            buffer = io.BytesIO()
            # 模拟截图后通常保存为 PNG 或高画质 JPEG
            result.save(buffer, format='PNG')
            buffer.seek(0)
            result = Image.open(buffer)

            # 再次模拟截图（通常会被压缩）
            buffer2 = io.BytesIO()
            result.save(buffer2, format='JPEG', quality=jpeg_quality)
            buffer2.seek(0)
            result = Image.open(buffer2)

        return result

    @staticmethod
    def jpeg_compression_attack(img: Image.Image, quality: int) -> Image.Image:
        """
        模拟 JPEG 压缩攻击

        Args:
            img: 输入图像
            quality: JPEG 质量因子（1-100）

        Returns:
            攻击后的图像
        """
        buffer = io.BytesIO()
        img.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        return Image.open(buffer)

    @staticmethod
    def crop_attack(img: Image.Image, crop_ratio: float = 0.1) -> Image.Image:
        """
        模拟裁剪攻击

        Args:
            img: 输入图像
            crop_ratio: 裁剪比例（从每边裁剪的比例）

        Returns:
            攻击后的图像（裁剪后不填充）
        """
        w, h = img.size
        left = int(w * crop_ratio)
        top = int(h * crop_ratio)
        right = int(w * (1 - crop_ratio))
        bottom = int(h * (1 - crop_ratio))
        return img.crop((left, top, right, bottom))

    @staticmethod
    def rescale_attack(img: Image.Image, scale_factor: float) -> Image.Image:
        """
        模拟缩放攻击

        Args:
            img: 输入图像
            scale_factor: 缩放因子（<1 缩小，>1 放大）

        Returns:
            攻击后的图像
        """
        w, h = img.size
        new_size = (int(w * scale_factor), int(h * scale_factor))
        resized = img.resize(new_size, Image.Resampling.LANCZOS)
        # 恢复到原始尺寸
        return resized.resize((w, h), Image.Resampling.LANCZOS)

    @staticmethod
    def rotation_attack(img: Image.Image, angle: float) -> Image.Image:
        """
        模拟旋转攻击

        Args:
            img: 输入图像
            angle: 旋转角度（度）

        Returns:
            攻击后的图像
        """
        # 根据图像模式设置合适的 fillcolor
        fillcolor = 255 if img.mode == 'L' else (255, 255, 255)
        return img.rotate(angle, expand=True, fillcolor=fillcolor)

    @staticmethod
    def noise_attack(img: Image.Image, noise_level: float = 0.05) -> Image.Image:
        """
        模拟噪声攻击

        Args:
            img: 输入图像
            noise_level: 噪声水平（0-1）

        Returns:
            攻击后的图像
        """
        if img.mode != 'RGB':
            img = img.convert('RGB')

        img_array = np.array(img, dtype=np.float64)
        noise = np.random.randn(*img_array.shape) * noise_level * 255
        noisy_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(noisy_array)

    @classmethod
    def apply_attack(
        cls,
        img: Image.Image,
        attack_type: str,
        params: Optional[Dict[str, Any]] = None
    ) -> Image.Image:
        """
        应用指定类型的攻击

        Args:
            img: 输入图像
            attack_type: 攻击类型
            params: 攻击参数

        Returns:
            攻击后的图像
        """
        params = params or {}

        if attack_type == AttackType.SCREENSHOT:
            times = params.get('times', 2)
            quality = params.get('jpeg_quality', 85)
            return cls.screenshot_attack(img, times=times, jpeg_quality=quality)

        elif attack_type == AttackType.JPEG_COMPRESSION:
            quality = params.get('quality', 80)
            return cls.jpeg_compression_attack(img, quality=quality)

        elif attack_type == AttackType.CROP:
            ratio = params.get('crop_ratio', 0.1)
            return cls.crop_attack(img, crop_ratio=ratio)

        elif attack_type == AttackType.RESCALE:
            scale = params.get('scale_factor', 0.8)
            return cls.rescale_attack(img, scale_factor=scale)

        elif attack_type == AttackType.ROTATION:
            angle = params.get('angle', 5)
            return cls.rotation_attack(img, angle=angle)

        elif attack_type == AttackType.NOISE:
            level = params.get('noise_level', 0.05)
            return cls.noise_attack(img, noise_level=level)

        else:
            logger.warning(f"未知的攻击类型: {attack_type}，返回原图")
            return img


# =============================================================================
# Robustness Test Runner
# =============================================================================

class RobustnessTestRunner:
    """
    鲁棒性测试运行器

    输入带水印测试集，自动执行多种攻击并记录检测成功率
    生成攻击类型 × 检测结果矩阵
    """

    def __init__(
        self,
        embedder: Any,  # StrongWatermarkEmbedder
        detector_func: callable  # 检测函数 (img) -> DetectionResult
    ):
        """
        初始化鲁棒性测试运行器

        Args:
            embedder: 水印嵌入器实例
            detector_func: 检测函数，接收 PIL Image，返回 DetectionResult
        """
        self.embedder = embedder
        self.detector_func = detector_func

    def run_single_attack_test(
        self,
        img: Image.Image,
        payload: Any,
        attack_type: str,
        attack_params: Optional[Dict[str, Any]] = None
    ) -> AttackResult:
        """
        运行单次攻击测试

        Args:
            img: 原始图像（未嵌入水印）
            payload: 水印载荷
            attack_type: 攻击类型
            attack_params: 攻击参数

        Returns:
            AttackResult
        """
        try:
            # 嵌入水印
            embed_result = self.embedder.embed(img, payload)
            if not embed_result.success:
                return AttackResult(
                    attack_type=attack_type,
                    attack_params=attack_params or {},
                    detection_success=False,
                    confidence=0.0,
                    error_message=embed_result.error_message
                )

            watermarked = embed_result.watermarked_image

            # 应用攻击
            attacked = AttackSimulator.apply_attack(watermarked, attack_type, attack_params)

            # 检测水印
            detection = self.detector_func(attacked)

            return AttackResult(
                attack_type=attack_type,
                attack_params=attack_params or {},
                detection_success=detection.watermark_type != "none" and detection.confidence > 0.5,
                confidence=detection.confidence,
                watermark_type_detected=detection.watermark_type,
                payload_recovered=detection.payload
            )

        except Exception as e:
            logger.error(f"攻击测试失败: {e}")
            return AttackResult(
                attack_type=attack_type,
                attack_params=attack_params or {},
                detection_success=False,
                confidence=0.0,
                error_message=str(e)
            )

    def run_robustness_suite(
        self,
        test_images: List[Image.Image],
        payloads: List[Any],
        attack_configs: Optional[Dict[str, List[Dict[str, Any]]]] = None
    ) -> List[AttackResult]:
        """
        运行完整鲁棒性测试套件

        Args:
            test_images: 测试图像列表
            payloads: 水印载荷列表（与 test_images 一一对应）
            attack_configs: 攻击配置，格式如：
                {
                    "screenshot": [{"times": 1}, {"times": 2}],
                    "jpeg_compression": [{"quality": 60}, {"quality": 80}, {"quality": 95}]
                }

        Returns:
            所有攻击测试结果
        """
        # 默认攻击配置
        if attack_configs is None:
            attack_configs = {
                AttackType.SCREENSHOT: [
                    {"times": 1, "jpeg_quality": 85},
                    {"times": 2, "jpeg_quality": 85},
                ],
                AttackType.JPEG_COMPRESSION: [
                    {"quality": 60},
                    {"quality": 75},
                    {"quality": 85},
                    {"quality": 95},
                ],
                AttackType.CROP: [
                    {"crop_ratio": 0.05},
                    {"crop_ratio": 0.1},
                    {"crop_ratio": 0.15},
                ],
                AttackType.RESCALE: [
                    {"scale_factor": 0.5},
                    {"scale_factor": 0.8},
                    {"scale_factor": 1.2},
                    {"scale_factor": 1.5},
                ],
                AttackType.ROTATION: [
                    {"angle": 2},
                    {"angle": 5},
                    {"angle": 10},
                ],
                AttackType.NOISE: [
                    {"noise_level": 0.02},
                    {"noise_level": 0.05},
                    {"noise_level": 0.1},
                ],
            }

        all_results = []

        for img_idx, (img, payload) in enumerate(zip(test_images, payloads)):
            logger.info(f"测试图像 {img_idx + 1}/{len(test_images)}")

            for attack_type, param_list in attack_configs.items():
                for params in param_list:
                    result = self.run_single_attack_test(img, payload, attack_type, params)
                    all_results.append(result)

        return all_results

    def generate_robustness_report(
        self,
        attack_results: List[AttackResult],
        output_path: Optional[Path] = None
    ) -> RobustnessReport:
        """
        生成鲁棒性报告

        Args:
            attack_results: 所有攻击测试结果
            output_path: 可选，报告输出路径（JSON）

        Returns:
            RobustnessReport
        """
        total = len(attack_results)
        successful = sum(1 for r in attack_results if r.detection_success)
        detection_rate = successful / total if total > 0 else 0.0

        # 按攻击类型计算检测率
        attack_type_stats: Dict[str, Dict[str, Any]] = {}
        for result in attack_results:
            at = result.attack_type
            if at not in attack_type_stats:
                attack_type_stats[at] = {"total": 0, "successful": 0, "confidences": []}

            attack_type_stats[at]["total"] += 1
            if result.detection_success:
                attack_type_stats[at]["successful"] += 1
            attack_type_stats[at]["confidences"].append(result.confidence)

        # 找出检测率 < 90% 的攻击类型
        weak_types = []
        for at, stats in attack_type_stats.items():
            rate = stats["successful"] / stats["total"] if stats["total"] > 0 else 0.0
            if rate < 0.9:
                weak_types.append(at)

        # 计算平均置信度
        all_confidences = [r.confidence for r in attack_results]
        avg_confidence = sum(all_confidences) / len(all_confidences) if all_confidences else 0.0

        # 生成建议
        recommendations = []
        if weak_types:
            recommendations.append(f"以下攻击类型检测率低于 90%：{', '.join(weak_types)}")
            recommendations.append("建议：对这些攻击类型考虑增强水印强度或采用多重水印策略")

        if detection_rate < 0.9:
            recommendations.append(f"当前整体检测率为 {detection_rate:.1%}，建议优化水印嵌入算法")
        else:
            recommendations.append(f"整体检测率 {detection_rate:.1%}，达到可接受水平")

        report = RobustnessReport(
            test_timestamp=datetime.now().isoformat(),
            total_tests=total,
            successful_detections=successful,
            detection_rate=detection_rate,
            attack_results=attack_results,
            weak_attack_types=weak_types,
            overall_confidence_avg=avg_confidence,
            recommendations=recommendations
        )

        # 保存到文件
        if output_path:
            self._save_report_json(report, output_path)

        return report

    def _save_report_json(self, report: RobustnessReport, path: Path) -> None:
        """保存报告为 JSON 格式"""
        report_dict = {
            "test_timestamp": report.test_timestamp,
            "total_tests": report.total_tests,
            "successful_detections": report.successful_detections,
            "detection_rate": report.detection_rate,
            "weak_attack_types": report.weak_attack_types,
            "overall_confidence_avg": report.overall_confidence_avg,
            "recommendations": report.recommendations,
            "attack_summary": self._summarize_attack_results(report.attack_results),
        }

        with open(path, 'w', encoding='utf-8') as f:
            json.dump(report_dict, f, ensure_ascii=False, indent=2)

        logger.info(f"鲁棒性报告已保存到: {path}")

    def _summarize_attack_results(self, results: List[AttackResult]) -> Dict[str, Any]:
        """汇总攻击结果"""
        summary = {}
        for result in results:
            at = result.attack_type
            if at not in summary:
                summary[at] = {"count": 0, "success_count": 0, "avg_confidence": 0.0}

            summary[at]["count"] += 1
            if result.detection_success:
                summary[at]["success_count"] += 1

        # 计算平均置信度
        for at in summary:
            confs = [r.confidence for r in results if r.attack_type == at]
            summary[at]["avg_confidence"] = sum(confs) / len(confs) if confs else 0.0
            summary[at]["detection_rate"] = summary[at]["success_count"] / summary[at]["count"] if summary[at]["count"] > 0 else 0.0

        return summary


# =============================================================================
# HTML Report Generator
# =============================================================================

def generate_html_heatmap_report(report: RobustnessReport, output_path: Path) -> None:
    """
    生成 HTML 可视化报告（攻击类型 × 检测率热力图）

    Args:
        report: RobustnessReport 实例
        output_path: 输出 HTML 文件路径
    """
    # 构建热力图数据
    attack_types = list(set(r.attack_type for r in report.attack_results))
    attack_types.sort()

    # 统计数据
    heatmap_data = {}
    for at in attack_types:
        type_results = [r for r in report.attack_results if r.attack_type == at]
        total = len(type_results)
        successful = sum(1 for r in type_results if r.detection_success)
        rate = successful / total if total > 0 else 0.0
        avg_conf = sum(r.confidence for r in type_results) / total if total > 0 else 0.0
        heatmap_data[at] = {
            "detection_rate": rate,
            "avg_confidence": avg_conf,
            "total": total,
            "successful": successful
        }

    # 生成 HTML
    html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>水印鲁棒性测试报告</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        h1 {{ color: #333; }}
        .summary {{ background: #f5f5f5; padding: 15px; border-radius: 8px; margin: 20px 0; }}
        .summary-item {{ display: inline-block; margin: 10px 20px; }}
        .summary-value {{ font-size: 24px; font-weight: bold; color: #2196F3; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 12px; text-align: center; }}
        th {{ background-color: #4CAF50; color: white; }}
        .heatmap-cell {{ font-weight: bold; }}
        .recommendations {{ background: #fff3cd; padding: 15px; border-radius: 8px; margin: 20px 0; }}
        .recommendations li {{ margin: 5px 0; }}
    </style>
</head>
<body>
    <h1>水印鲁棒性测试报告</h1>
    <p>测试时间: {report.test_timestamp}</p>

    <div class="summary">
        <div class="summary-item">
            <div>总测试数</div>
            <div class="summary-value">{report.total_tests}</div>
        </div>
        <div class="summary-item">
            <div>成功检测</div>
            <div class="summary-value">{report.successful_detections}</div>
        </div>
        <div class="summary-item">
            <div>整体检测率</div>
            <div class="summary-value">{report.detection_rate:.1%}</div>
        </div>
        <div class="summary-item">
            <div>平均置信度</div>
            <div class="summary-value">{report.overall_confidence_avg:.2f}</div>
        </div>
    </div>

    <h2>攻击类型 × 检测率热力图</h2>
    <table>
        <tr>
            <th>攻击类型</th>
            <th>测试次数</th>
            <th>成功次数</th>
            <th>检测率</th>
            <th>平均置信度</th>
            <th>风险等级</th>
        </tr>
"""

    for at, data in sorted(heatmap_data.items(), key=lambda x: x[1]["detection_rate"]):
        rate = data["detection_rate"]
        # 风险等级颜色
        if rate >= 0.9:
            risk_color = "#4CAF50"  # 绿色
            risk_level = "低风险"
        elif rate >= 0.7:
            risk_color = "#FFC107"  # 黄色
            risk_level = "中风险"
        else:
            risk_color = "#F44336"  # 红色
            risk_level = "高风险"

        html_content += f"""        <tr>
            <td>{at}</td>
            <td>{data["total"]}</td>
            <td>{data["successful"]}</td>
            <td class="heatmap-cell" style="background-color: {risk_color}; color: white;">
                {rate:.1%}
            </td>
            <td>{data["avg_confidence"]:.2f}</td>
            <td>{risk_level}</td>
        </tr>
"""

    html_content += """    </table>

    <h2>风险敞口分析</h2>
    <div class="recommendations">
        <h3>建议措施</h3>
        <ul>
"""

    for rec in report.recommendations:
        html_content += f"            <li>{rec}</li>\n"

    html_content += """        </ul>
    </div>

    <h2>详细测试结果</h2>
    <table>
        <tr>
            <th>攻击类型</th>
            <th>攻击参数</th>
            <th>检测成功</th>
            <th>置信度</th>
            <th>检测到水印类型</th>
        </tr>
"""

    for result in report.attack_results:
        params_str = ", ".join(f"{k}={v}" for k, v in result.attack_params.items())
        html_content += f"""        <tr>
            <td>{result.attack_type}</td>
            <td>{params_str or "-"}</td>
            <td>{"是" if result.detection_success else "否"}</td>
            <td>{result.confidence:.2f}</td>
            <td>{result.watermark_type_detected or "-"}</td>
        </tr>
"""

    html_content += """    </table>
</body>
</html>"""

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

    logger.info(f"HTML 热力图报告已保存到: {output_path}")


# =============================================================================
# Convenience Functions
# =============================================================================

def run_robustness_test(
    test_images: List[Image.Image],
    embedder: Any,
    detector_func: callable,
    payloads: Optional[List[Any]] = None,
    output_dir: Optional[Path] = None
) -> RobustnessReport:
    """
    便捷函数：运行完整鲁棒性测试

    Args:
        test_images: 测试图像列表
        embedder: 水印嵌入器
        detector_func: 检测函数
        payloads: 水印载荷列表（如果为 None，使用默认载荷）
        output_dir: 输出目录（如果为 None，不保存报告）

    Returns:
        RobustnessReport
    """
    from src.watermark_core import WatermarkPayload
    from datetime import datetime

    # 生成默认载荷
    if payloads is None:
        payloads = [
            WatermarkPayload(
                model_version="v1.0.0",
                timestamp=datetime.now().strftime("%Y%m%d%H%M%S"),
                ai_service_id=f"test_service_{i}",
            )
            for i in range(len(test_images))
        ]

    runner = RobustnessTestRunner(embedder, detector_func)
    results = runner.run_robustness_suite(test_images, payloads)

    # 保存报告
    output_path = None
    html_path = None
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "robustness_report.json"
        html_path = output_dir / "robustness_report.html"

    report = runner.generate_robustness_report(results, output_path)

    # 生成 HTML 报告
    if html_path:
        generate_html_heatmap_report(report, html_path)

    return report