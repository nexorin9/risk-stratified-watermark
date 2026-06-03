"""
M4 CLI：举证包 Typer 命令行工具
支持信息科通过命令行生成举证包、查询记录、验证完整性、导出格式转换
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import typer
from tabulate import tabulate

# ---- local imports ----
from src.evidence_packer import (
    EvidencePacker,
    EvidencePack,
    generate_evidence_pack,
    verify_evidence_pack,
    PDFRenderer,
)
from src.evidence_exporter import (
    JSONExporter,
    export_evidence_pack_to_json,
    load_evidence_pack_from_json,
)

# =============================================================================
# App
# =============================================================================

evidence_app = typer.Typer(
    name="evidence",
    help="举证包管理 CLI",
    add_completion=False,
)

# ---- Config ----

def _resolve_log_dir(ctx: typer.Context) -> Path:
    """从 ctx.obj 或默认位置解析日志目录"""
    log_dir = ctx.params.get('log_dir') or ctx.obj and ctx.obj.get('log_dir')
    if log_dir:
        return Path(log_dir)
    return Path(__file__).parent.parent / "logs"


# =============================================================================
# Helpers
# =============================================================================

def _parse_datetime(dt_str: str) -> datetime:
    """解析 ISO 格式时间字符串"""
    dt_str = dt_str.strip()
    # 支持多种格式
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(dt_str, fmt)
        except ValueError:
            continue
    # 尝试 ISO 格式
    return datetime.fromisoformat(dt_str.replace('Z', '+00:00'))


def _format_datetime(dt: datetime) -> str:
    """格式化时间为 ISO 字符串"""
    return dt.strftime("%Y-%m-%dT%H:%M:%S")


def _print_chain_summary(chains, detailed: bool = False):
    """打印时间戳链摘要"""
    if not chains:
        typer.echo("无时间戳链记录")
        return

    if detailed:
        headers = ["链ID", "报告ID", "起始时间", "结束时间", "节点数", "签名状态"]
        rows = []
        for c in chains:
            rows.append([
                c.chain_id[:16],
                (c.report_id or "无")[:20],
                (c.start_time or "-")[:19],
                (c.end_time or "-")[:19],
                str(len(c.nodes)),
                "已签名" if c.signature else "未签名",
            ])
        typer.echo(tabulate(rows, headers=headers, tablefmt="grid"))
    else:
        typer.echo(f"共 {len(chains)} 条时间戳链")


def _print_verification_report(result: dict):
    """打印验证报告"""
    typer.echo("\n=== 验证报告 ===")
    typer.echo(f"验证结果：{'通过' if result['valid'] else '失败'}")

    if not result['valid']:
        for issue in result.get('issues', []):
            typer.secho(f"  - {issue}", fg=typer.colors.RED)

    typer.echo(f"\n时间戳链数量：{result.get('chain_count', 0)}")
    typer.echo(f"签名验证：{'通过' if result.get('signature_valid') else '失败'}")

    gap_report = result.get('gap_report', {})
    if gap_report:
        typer.secho("\n断链详情：", fg=typer.colors.YELLOW)
        for chain_id, gaps in gap_report.items():
            typer.echo(f"  链 {chain_id[:16]}：{len(gaps)} 处断链")
            for g in gaps[:3]:  # 最多显示3处
                typer.echo(f"    - 间隔 {g.get('gap_minutes', 0):.1f} 分钟")


# =============================================================================
# Commands
# =============================================================================

@evidence_app.command("generate")
def evidence_generate(
    ctx: typer.Context,
    start_time: str = typer.Option(
        ..., "--start-time", "-s",
        help="查询起始时间（ISO 格式，如 2024-01-01T00:00:00）"
    ),
    end_time: str = typer.Option(
        ..., "--end-time", "-e",
        help="查询结束时间（ISO 格式，如 2024-01-31T23:59:59）"
    ),
    dept: Optional[str] = typer.Option(
        None, "--dept", "-d",
        help="科室（可选，不提供则查询所有科室）"
    ),
    output: Path = typer.Option(
        ..., "--output", "-o",
        help="输出文件路径（支持 .pdf 或 .json）"
    ),
    format: str = typer.Option(
        "auto", "--format", "-f",
        help="输出格式：pdf/json/auto（根据 output 扩展名自动判断）"
    ),
    secret_key: Optional[str] = typer.Option(
        None, "--secret-key", "-k",
        help="签名密钥（可选）"
    ),
    max_gap_minutes: int = typer.Option(
        30, "--max-gap", "-g",
        help="允许的最大时间间隔（分钟），超过视为断链"
    ),
    log_dir: Optional[Path] = typer.Option(
        None, "--log-dir", "-l",
        help="审计日志目录（默认使用项目 logs/ 目录）"
    ),
):
    """
    生成举证包（PDF 或 JSON 格式）

    根据时间范围和科室查询审计日志，生成结构化举证包
    """
    log_dir = _resolve_log_dir(ctx)

    # 解析时间
    try:
        start_dt = _parse_datetime(start_time)
        end_dt = _parse_datetime(end_time)
    except Exception as e:
        typer.secho(f"时间格式错误：{e}", fg=typer.colors.RED)
        raise typer.Exit(1)

    typer.echo(f"正在生成举证包...")
    typer.echo(f"  时间范围：{_format_datetime(start_dt)} ~ {_format_datetime(end_dt)}")
    typer.echo(f"  科室：{dept or '全部'}")
    typer.echo(f"  日志目录：{log_dir}")

    # 生成举证包
    try:
        packer = EvidencePacker(log_dir=log_dir, secret_key=secret_key or "default-evidence-secret-key")
        evidence_pack = packer.generate_evidence_pack(
            start_time=_format_datetime(start_dt),
            end_time=_format_datetime(end_dt),
            dept=dept,
            max_gap_minutes=max_gap_minutes,
        )
    except Exception as e:
        typer.secho(f"生成举证包失败：{e}", fg=typer.colors.RED)
        raise typer.Exit(1)

    # 确定输出格式
    if format == "auto":
        fmt = output.suffix.lower().lstrip('.')
    else:
        fmt = format.lower()

    # 保存
    try:
        if fmt == "pdf":
            renderer = PDFRenderer(evidence_pack, secret_key=secret_key or "default-evidence-secret-key")
            renderer.render(output)
            typer.secho(f"PDF 举证包已生成：{output}", fg=typer.colors.GREEN)
        elif fmt == "json":
            exporter = JSONExporter(evidence_pack)
            exporter.export_to_file(output)
            typer.secho(f"JSON 举证包已生成：{output}", fg=typer.colors.GREEN)
        else:
            typer.secho(f"不支持的格式：{fmt}（支持 pdf/json）", fg=typer.colors.RED)
            raise typer.Exit(1)

        # 打印摘要
        typer.echo(f"\n举证包摘要：")
        typer.echo(f"  举证包ID：{evidence_pack.pack_id}")
        typer.echo(f"  时间戳链数量：{len(evidence_pack.chains)}")
        typer.echo(f"  总记录数：{evidence_pack.metadata.get('total_records', 0)}")

    except Exception as e:
        typer.secho(f"保存举证包失败：{e}", fg=typer.colors.RED)
        raise typer.Exit(1)


@evidence_app.command("query")
def evidence_query(
    ctx: typer.Context,
    start_time: str = typer.Option(
        ..., "--start-time", "-s",
        help="查询起始时间（ISO 格式）"
    ),
    end_time: str = typer.Option(
        ..., "--end-time", "-e",
        help="查询结束时间（ISO 格式）"
    ),
    dept: Optional[str] = typer.Option(
        None, "--dept", "-d",
        help="科室过滤（可选）"
    ),
    report_id: Optional[str] = typer.Option(
        None, "--report-id", "-r",
        help="报告ID过滤（可选）"
    ),
    detailed: bool = typer.Option(
        False, "--detailed", "-v",
        help="显示详细信息"
    ),
    limit: int = typer.Option(
        100, "--limit", "-l",
        help="返回记录数限制"
    ),
    log_dir: Optional[Path] = typer.Option(
        None, "--log-dir", "-l",
        help="审计日志目录（默认使用项目 logs/ 目录）"
    ),
):
    """
    查询指定时间范围内的 AI 参与记录摘要（不生成完整举证包）
    """
    log_dir = _resolve_log_dir(ctx)

    # 解析时间
    try:
        start_dt = _parse_datetime(start_time)
        end_dt = _parse_datetime(end_time)
    except Exception as e:
        typer.secho(f"时间格式错误：{e}", fg=typer.colors.RED)
        raise typer.Exit(1)

    typer.echo(f"查询审计记录...")
    typer.echo(f"  时间范围：{_format_datetime(start_dt)} ~ {_format_datetime(end_dt)}")
    typer.echo(f"  科室：{dept or '全部'}")
    typer.echo(f"  报告ID：{report_id or '全部'}")

    # 查询
    try:
        from src.evidence_packer import AuditLogQuery
        query = AuditLogQuery(log_dir)
        records = query.query(
            start_time=_format_datetime(start_dt),
            end_time=_format_datetime(end_dt),
            dept=dept,
            report_id=report_id,
            limit=limit,
        )
    except Exception as e:
        typer.secho(f"查询失败：{e}", fg=typer.colors.RED)
        raise typer.Exit(1)

    typer.echo(f"\n查询到 {len(records)} 条记录")

    if not records:
        typer.echo("无匹配记录")
        return

    # 按报告ID分组统计
    from collections import defaultdict
    chains_summary = defaultdict(list)

    for rec in records:
        rid = rec.get('report_id') or '无报告ID'
        chains_summary[rid].append(rec)

    # 打印摘要表
    typer.echo("\n=== 按报告ID统计 ===")
    headers = ["报告ID", "事件数", "首事件时间", "末事件时间", "事件类型"]
    rows = []
    for rid, recs in sorted(chains_summary.items()):
        recs.sort(key=lambda r: r.get('timestamp', ''))
        event_types = list(set(r.get('event_type', '') for r in recs))
        rows.append([
            (rid or '无')[:30],
            str(len(recs)),
            (recs[0].get('timestamp', '') or '')[:19],
            (recs[-1].get('timestamp', '') or '')[:19],
            ', '.join(sorted(event_types))[:40],
        ])

    typer.echo(tabulate(rows, headers=headers, tablefmt="grid"))

    # 详细信息
    if detailed and records:
        typer.echo("\n=== 最新记录详情 ===")
        recent = sorted(records, key=lambda r: r.get('timestamp', ''), reverse=True)[:10]
        for r in recent:
            typer.echo(f"\n  [{r.get('timestamp', '')[:19]}] {r.get('event_type', '')}")
            typer.echo(f"    报告ID：{r.get('report_id', '无')}")
            typer.echo(f"    科室：{r.get('dept', '无')} | AI服务：{r.get('ai_service_id', '无')}")
            typer.echo(f"    操作：{r.get('action', '')}")
            typer.echo(f"    结果：{r.get('result', '')}")


@evidence_app.command("verify")
def evidence_verify(
    ctx: typer.Context,
    input: Path = typer.Option(
        ..., "--input", "-i",
        help="举证包文件路径（.json）"
    ),
    secret_key: Optional[str] = typer.Option(
        None, "--secret-key", "-k",
        help="签名密钥（需与生成时一致）"
    ),
    max_gap_minutes: int = typer.Option(
        30, "--max-gap", "-g",
        help="允许的最大时间间隔（分钟）"
    ),
    log_dir: Optional[Path] = typer.Option(
        None, "--log-dir", "-l",
        help="审计日志目录（默认使用项目 logs/ 目录）"
    ),
):
    """
    验证已有举证包的完整性（校验 HMAC 签名、检测断链）
    """
    log_dir = _resolve_log_dir(ctx)

    if not input.exists():
        typer.secho(f"文件不存在：{input}", fg=typer.colors.RED)
        raise typer.Exit(1)

    typer.echo(f"正在验证举证包：{input}")

    # 加载
    try:
        pack = load_evidence_pack_from_json(input)
    except Exception as e:
        typer.secho(f"加载举证包失败：{e}", fg=typer.colors.RED)
        raise typer.Exit(1)

    typer.echo(f"举证包ID：{pack.pack_id}")
    typer.echo(f"时间戳链数量：{len(pack.chains)}")

    # 验证
    try:
        packer = EvidencePacker(log_dir=log_dir, secret_key=secret_key or "default-evidence-secret-key")
        result = packer.verify_evidence_pack(pack, max_gap_minutes=max_gap_minutes)
    except Exception as e:
        typer.secho(f"验证失败：{e}", fg=typer.colors.RED)
        raise typer.Exit(1)

    # 打印报告
    _print_verification_report(result)


@evidence_app.command("export")
def evidence_export(
    ctx: typer.Context,
    input: Path = typer.Option(
        ..., "--input", "-i",
        help="输入举证包文件路径（.json）"
    ),
    output: Path = typer.Option(
        ..., "--output", "-o",
        help="输出文件路径"
    ),
    format: str = typer.Option(
        ..., "--format", "-f",
        help="目标格式：pdf/json"
    ),
    include_attachments: bool = typer.Option(
        False, "--include-attachments", "-a",
        help="是否包含附件（base64 编码的原始报告截图）"
    ),
    attachment_dir: Optional[Path] = typer.Option(
        None, "--attachment-dir",
        help="附件目录（当 include-attachments 时需要）"
    ),
):
    """
    将已有举证包在不同格式（PDF/JSON）之间转换
    """
    if not input.exists():
        typer.secho(f"文件不存在：{input}", fg=typer.colors.RED)
        raise typer.Exit(1)

    if format not in ('pdf', 'json'):
        typer.secho(f"不支持的格式：{format}（支持 pdf/json）", fg=typer.colors.RED)
        raise typer.Exit(1)

    # 加载
    try:
        pack = load_evidence_pack_from_json(input)
    except Exception as e:
        typer.secho(f"加载举证包失败：{e}", fg=typer.colors.RED)
        raise typer.Exit(1)

    typer.echo(f"正在转换举证包格式...")
    typer.echo(f"  输入：{input}")
    typer.echo(f"  输出：{output}")
    typer.echo(f"  格式：{format}")

    # 导出
    try:
        if format == "pdf":
            renderer = PDFRenderer(pack)
            renderer.render(output)
            typer.secho(f"PDF 导出成功：{output}", fg=typer.colors.GREEN)
        else:  # json
            exporter = JSONExporter(pack)
            exporter.export_to_file(
                output,
                include_attachments=include_attachments,
                attachment_dir=attachment_dir,
            )
            typer.secho(f"JSON 导出成功：{output}", fg=typer.colors.GREEN)

        typer.echo(f"\n导出摘要：")
        typer.echo(f"  举证包ID：{pack.pack_id}")
        typer.echo(f"  时间戳链数量：{len(pack.chains)}")
        typer.echo(f"  包含附件：{'是' if include_attachments else '否'}")

    except Exception as e:
        typer.secho(f"导出失败：{e}", fg=typer.colors.RED)
        raise typer.Exit(1)


# =============================================================================
# Entry point
# =============================================================================

def main():
    evidence_app()


if __name__ == "__main__":
    main()