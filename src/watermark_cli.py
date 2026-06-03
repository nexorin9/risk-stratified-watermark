"""
M2 CLI：水印嵌入 Typer 命令行工具
支持单张和批量嵌入水印到 AI 报告图像
"""
from __future__ import annotations

import json
import io
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any

import typer
import yaml
from PIL import Image
from tqdm import tqdm

# ---- local imports ----
from src.rule_engine import RuleLoader
from src.watermark_core import StrongWatermarkEmbedder, WatermarkPayload
from src.watermark_weak import WeakWatermarkEmbedder, WeakWatermarkPayload
from src.watermark_explicit import ExplicitWatermarkGenerator, ExplicitWatermarkPayload
from src.watermark_strategy_selector import WatermarkStrategySelector


# =============================================================================
# App
# =============================================================================

embed_app = typer.Typer(
    name="embed",
    help="水印嵌入 CLI",
    add_completion=False,
)


# =============================================================================
# Helpers
# =============================================================================

def _resolve_config(ctx: typer.Context) -> Path:
    """从 ctx.obj 或默认位置解析 config.yaml 路径"""
    cfg_path = ctx.params.get('config') or ctx.obj and ctx.obj.get('config')
    if cfg_path:
        return Path(cfg_path)
    return Path(__file__).parent.parent / "config.yaml"


def _load_report_metadata(metadata_path: Path) -> Dict[str, Any]:
    """加载报告元数据 JSON 文件"""
    with open(metadata_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def _load_report_metadata_dir(metadata_dir: Path) -> Dict[str, Dict[str, Any]]:
    """加载报告元数据目录，返回 filename -> metadata 映射"""
    result = {}
    for fp in metadata_dir.iterdir():
        if fp.suffix.lower() in ('.json',):
            try:
                with open(fp, 'r', encoding='utf-8') as f:
                    result[fp.name] = json.load(f)
            except Exception:
                pass
    return result


def _get_strategy_for_metadata(
    metadata: Dict[str, Any],
    config_path: Path,
    override_strategy: Optional[str] = None,
) -> str:
    """根据元数据获取水印策略"""
    if override_strategy:
        return override_strategy

    selector = WatermarkStrategySelector(config_path)
    result = selector.route_from_metadata(metadata)
    return result.strategy


def _embed_single_image(
    input_path: Path,
    output_path: Path,
    metadata: Dict[str, Any],
    config_path: Path,
    strategy_override: Optional[str] = None,
) -> bool:
    """单张图像嵌入水印"""
    # 读取图像
    img = Image.open(input_path)

    # 确定策略
    strategy = _get_strategy_for_metadata(metadata, config_path, strategy_override)

    # 构造 payload
    timestamp = metadata.get('timestamp') or datetime.now().isoformat()
    model_version = metadata.get('model_version', 'v1.0.0')
    ai_service_id = metadata.get('ai_service_id', 'unknown')

    # 根据策略选择嵌入器
    if strategy == 'strong':
        embedder = StrongWatermarkEmbedder()
        payload = WatermarkPayload(
            model_version=model_version,
            timestamp=timestamp,
            ai_service_id=ai_service_id,
            report_type=metadata.get('report_type'),
            dept=metadata.get('dept'),
        )
        result = embedder.embed(img, payload)

    elif strategy == 'explicit':
        embedder = ExplicitWatermarkGenerator()
        payload = ExplicitWatermarkPayload(
            model_version=model_version,
            timestamp=timestamp,
            ai_service_id=ai_service_id,
        )
        result = embedder.embed(img, payload)

    else:  # weak
        embedder = WeakWatermarkEmbedder()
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


def _embed_batch_images(
    input_dir: Path,
    output_dir: Path,
    metadata_dir: Path,
    config_path: Path,
    strategy_override: Optional[str] = None,
    show_progress: bool = True,
) -> tuple:
    """批量嵌入图像水印"""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载元数据映射
    metadata_map = _load_report_metadata_dir(metadata_dir)

    # 获取所有图像文件
    image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif'}
    image_files = [
        f for f in input_dir.iterdir()
        if f.suffix.lower() in image_extensions
    ]

    success_count = 0
    fail_count = 0

    iterator = tqdm(image_files, desc="嵌入进度") if show_progress else image_files
    for img_path in iterator:
        # 获取对应元数据
        metadata = metadata_map.get(img_path.name + '.json', {})
        # 也尝试不带扩展名的 key
        if not metadata:
            stem = img_path.stem
            for k, v in metadata_map.items():
                if Path(k).stem == stem:
                    metadata = v
                    break

        out_path = output_dir / img_path.name
        try:
            ok = _embed_single_image(
                img_path, out_path, metadata, config_path, strategy_override
            )
            if ok:
                success_count += 1
            else:
                fail_count += 1
        except Exception as e:
            fail_count += 1

    return success_count, fail_count


# =============================================================================
# Commands
# =============================================================================

@embed_app.command("single")
def embed_single(
    ctx: typer.Context,
    input: Path = typer.Option(..., "--input", "-i", help="输入图像路径"),
    output: Path = typer.Option(..., "--output", "-o", help="输出图像路径"),
    report_metadata: Path = typer.Option(..., "--report-metadata", "-m", help="报告元数据 JSON 文件路径"),
    strategy: Optional[str] = typer.Option(None, "--strategy", "-s", help="强制水印策略：strong/weak/explicit"),
):
    """
    单张图像嵌入水印

    根据 report_metadata.json 中的信息自动选择水印策略，或通过 --strategy 强制指定
    """
    config_path = _resolve_config(ctx)

    # 加载元数据
    metadata = _load_report_metadata(report_metadata)

    # 验证策略
    if strategy and strategy not in ('strong', 'weak', 'explicit'):
        typer.secho(f"策略须为 strong/weak/explicit 之一：{strategy}", fg=typer.colors.RED)
        raise typer.Exit(1)

    # 执行嵌入
    try:
        ok = _embed_single_image(input, output, metadata, config_path, strategy)
        if ok:
            typer.secho(f"水印嵌入成功：{output}", fg=typer.colors.GREEN)
        else:
            typer.secho("水印嵌入失败", fg=typer.colors.RED)
            raise typer.Exit(1)
    except Exception as e:
        typer.secho(f"嵌入失败：{e}", fg=typer.colors.RED)
        raise typer.Exit(1)


@embed_app.command("batch")
def embed_batch(
    ctx: typer.Context,
    input_dir: Path = typer.Option(..., "--input-dir", "-i", help="输入文件夹路径"),
    output_dir: Path = typer.Option(..., "--output-dir", "-o", help="输出文件夹路径"),
    report_metadata_dir: Path = typer.Option(..., "--report-metadata-dir", "-m", help="元数据 JSON 文件夹路径"),
    strategy: Optional[str] = typer.Option(None, "--strategy", "-s", help="强制水印策略：strong/weak/explicit"),
    hide_progress: bool = typer.Option(False, "--hide-progress", help="隐藏进度条"),
):
    """
    批量嵌入水印到文件夹中的所有图像

    元数据文件夹中的 JSON 文件名须与对应图像文件名匹配（不含扩展名）
    """
    config_path = _resolve_config(ctx)

    if not input_dir.exists():
        typer.secho(f"输入目录不存在：{input_dir}", fg=typer.colors.RED)
        raise typer.Exit(1)

    if not report_metadata_dir.exists():
        typer.secho(f"元数据目录不存在：{report_metadata_dir}", fg=typer.colors.RED)
        raise typer.Exit(1)

    # 验证策略
    if strategy and strategy not in ('strong', 'weak', 'explicit'):
        typer.secho(f"策略须为 strong/weak/explicit 之一：{strategy}", fg=typer.colors.RED)
        raise typer.Exit(1)

    # 执行批量嵌入
    try:
        success, fail = _embed_batch_images(
            input_dir, output_dir, report_metadata_dir, config_path, strategy,
            show_progress=not hide_progress,
        )
        typer.secho(
            f"批量嵌入完成：成功 {success}，失败 {fail}",
            fg=typer.colors.GREEN if fail == 0 else typer.colors.YELLOW,
        )
    except Exception as e:
        typer.secho(f"批量嵌入失败：{e}", fg=typer.colors.RED)
        raise typer.Exit(1)


# =============================================================================
# Entry point
# =============================================================================

def main():
    embed_app()


if __name__ == "__main__":
    main()