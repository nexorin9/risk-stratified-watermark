"""
测试水印嵌入 CLI 命令
"""
import io
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image
from typer.testing import CliRunner

from src.watermark_cli import embed_app

# ---- Fixtures ----

@pytest.fixture
def temp_image_dir(tmp_path):
    """创建临时图像目录"""
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    img = Image.new('RGB', (200, 200), color='blue')
    img.save(img_dir / "test_report.png")
    return img_dir


@pytest.fixture
def temp_metadata_dir(tmp_path):
    """创建临时元数据目录"""
    meta_dir = tmp_path / "metadata"
    meta_dir.mkdir()
    metadata = {
        "report_type": "CT",
        "dept": "放射科",
        "ai_service_id": "ct_lung_ai_v1",
        "model_version": "v1.0.0",
        "timestamp": "2026-06-03T10:00:00",
    }
    with open(meta_dir / "test_report.json", 'w', encoding='utf-8') as f:
        json.dump(metadata, f)
    return meta_dir


@pytest.fixture
def temp_output_dir(tmp_path):
    """创建临时输出目录"""
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    return out_dir


@pytest.fixture
def runner():
    return CliRunner()


# ---- Tests ----

def test_embed_single_success(runner, temp_image_dir, temp_metadata_dir, temp_output_dir, monkeypatch):
    """测试单张图像嵌入水印成功"""
    input_path = temp_image_dir / "test_report.png"
    output_path = temp_output_dir / "test_report_watermarked.png"
    metadata_path = temp_metadata_dir / "test_report.json"

    # 模拟配置路径
    monkeypatch.setattr('src.watermark_cli._resolve_config', lambda ctx: Path('config.yaml'))

    result = runner.invoke(
        embed_app,
        [
            "single",
            "--input", str(input_path),
            "--output", str(output_path),
            "--report-metadata", str(metadata_path),
            "--strategy", "weak",  # 强制 weak 避免规则依赖
        ]
    )

    assert result.exit_code == 0, f"CLI failed: {result.output}\n{result.exception}"
    assert output_path.exists(), f"Output file not created: {result.output}"


def test_embed_single_invalid_strategy(runner, temp_image_dir, temp_metadata_dir, temp_output_dir):
    """测试无效策略被拒绝"""
    input_path = temp_image_dir / "test_report.png"
    output_path = temp_output_dir / "test_report_watermarked.png"
    metadata_path = temp_metadata_dir / "test_report.json"

    result = runner.invoke(
        embed_app,
        [
            "single",
            "--input", str(input_path),
            "--output", str(output_path),
            "--report-metadata", str(metadata_path),
            "--strategy", "invalid_strategy",
        ]
    )

    assert result.exit_code != 0


def test_embed_batch_success(runner, temp_image_dir, temp_metadata_dir, temp_output_dir, monkeypatch):
    """测试批量嵌入"""
    # 创建多张测试图像
    for i in range(3):
        img = Image.new('RGB', (200, 200), color='green')
        img.save(temp_image_dir / f"report_{i}.png")
        # 对应元数据
        metadata = {
            "report_type": "MRI",
            "dept": "放射科",
            "ai_service_id": "mri_brain_v1",
        }
        with open(temp_metadata_dir / f"report_{i}.json", 'w', encoding='utf-8') as f:
            json.dump(metadata, f)

    monkeypatch.setattr('src.watermark_cli._resolve_config', lambda ctx: Path('config.yaml'))

    result = runner.invoke(
        embed_app,
        [
            "batch",
            "--input-dir", str(temp_image_dir),
            "--output-dir", str(temp_output_dir),
            "--report-metadata-dir", str(temp_metadata_dir),
            "--hide-progress",
        ]
    )

    assert result.exit_code == 0, f"Batch embed failed: {result.output}\n{result.exception}"
    # 检查输出文件数量（report_0.png, report_1.png, report_2.png）
    output_files = list(temp_output_dir.glob("report_*.png"))
    assert len(output_files) == 3, f"Expected 3 batch output files, got {len(output_files)}: {output_files}"


def test_embed_batch_nonexistent_input_dir(runner, tmp_path):
    """测试不存在的输入目录"""
    result = runner.invoke(
        embed_app,
        [
            "batch",
            "--input-dir", str(tmp_path / "nonexistent"),
            "--output-dir", str(tmp_path / "output"),
            "--report-metadata-dir", str(tmp_path / "metadata"),
        ]
    )
    assert result.exit_code != 0