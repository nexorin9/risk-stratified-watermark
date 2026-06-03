"""
M1 CLI：风险分级规则 Typer 命令行工具
支持增删改查风险分级规则，无需修改 YAML 文件即可管理规则
"""
from __future__ import annotations

import sys
import yaml
import typer
from pathlib import Path
from typing import Optional, List
from datetime import datetime

# ---- local imports ----
from src.rule_engine import (
    RiskRuleSchema,
    RuleLoader,
    RuleValidationError,
    RuleStateMachine,
    RuleState,
)

# =============================================================================
# App
# =============================================================================

app = typer.Typer(
    name="risk-rules",
    help="风险分级规则管理 CLI",
    add_completion=False,
)

# ---- Config path resolver ----
def _resolve_config(ctx: typer.Context) -> Path:
    """从 ctx.obj 或默认位置解析 config.yaml 路径"""
    cfg_path = ctx.params.get('config') or ctx.obj and ctx.obj.get('config')
    if cfg_path:
        return Path(cfg_path)
    # 默认在项目根目录的 config.yaml
    return Path(__file__).parent.parent / "config.yaml"


# =============================================================================
# 数据模型（用于 CLI 输出）
# =============================================================================

class RuleDisplay:
    """规则格式化显示"""
    HEADER = f"{'rule_id':<14} {'report_type':<8} {'dept':<10} {'ai_service_id':<22} {'strength':<10} {'priority':<8} {'state':<10}"
    SEP = "-" * 90

    @classmethod
    def format_single(cls, rule: RiskRuleSchema, state: str = "ACTIVE") -> str:
        return (
            f"{rule.rule_id:<14} "
            f"{rule.report_type:<8} "
            f"{rule.dept:<10} "
            f"{rule.ai_service_id:<22} "
            f"{rule.watermark_strength:<10} "
            f"{rule.priority:<8} "
            f"{state:<10}"
        )

    @classmethod
    def print_header(cls):
        typer.echo(cls.HEADER)
        typer.echo(cls.SEP)

    @classmethod
    def print_rule(cls, rule: RiskRuleSchema, state: str = "ACTIVE"):
        typer.echo(cls.format_single(rule, state))


# =============================================================================
# Commands
# =============================================================================

@app.command("add-rule")
def add_rule(
    ctx: typer.Context,
    report_type: str = typer.Option(..., "--report-type", "-rt", help="报告类型：CT/MRI/XRAY/超声/病理/检验/内镜/其他"),
    dept: str = typer.Option(..., "--dept", "-d", help="科室编码"),
    ai_service_id: str = typer.Option(..., "--ai-service-id", "-ai", help="AI服务ID"),
    strength: str = typer.Option(..., "--strength", "-s", help="水印强度：strong/weak/explicit"),
    rule_id: str = typer.Option(None, "--rule-id", "-id", help="规则ID（自动生成若未提供）"),
    priority: int = typer.Option(0, "--priority", "-p", help="优先级"),
):
    """
    添加新规则到 config.yaml
    """
    config_path = _resolve_config(ctx)

    # 生成 rule_id
    if rule_id is None:
        rule_id = f"rul_{datetime.now().strftime('%Y%m%d%H%M%S')}"

    # 构造规则
    try:
        rule = RiskRuleSchema(
            rule_id=rule_id,
            report_type=report_type,
            dept=dept,
            ai_service_id=ai_service_id,
            watermark_strength=strength,
            priority=priority,
        )
    except Exception as e:
        typer.secho(f"规则格式错误：{e}", fg=typer.colors.RED)
        raise typer.Exit(1)

    # 加载现有规则
    if config_path.exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            raw = yaml.safe_load(f) or {}
    else:
        raw = {}

    rules_list = raw.get('risk_rules', [])

    # 检查 rule_id 是否已存在
    if any(r.get('rule_id') == rule_id for r in rules_list):
        typer.secho(f"规则ID {rule_id} 已存在，请使用 update-rule 更新", fg=typer.colors.YELLOW)
        raise typer.Exit(1)

    # 添加规则
    rules_list.append(rule.model_dump())

    # 写回文件
    raw['risk_rules'] = rules_list
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(raw, f, allow_unicode=True, default_flow_style=False)

    typer.secho(f"规则已添加：{rule_id}", fg=typer.colors.GREEN)


@app.command("list-rules")
def list_rules(
    ctx: typer.Context,
    report_type: Optional[str] = typer.Option(None, "--report-type", "-rt", help="按报告类型过滤"),
    dept: Optional[str] = typer.Option(None, "--dept", "-d", help="按科室过滤"),
    show_all: bool = typer.Option(False, "--all", "-a", help="显示所有状态（包括停用）"),
):
    """
    列出当前所有生效规则
    """
    config_path = _resolve_config(ctx)

    if not config_path.exists():
        typer.secho("配置文件不存在", fg=typer.colors.RED)
        raise typer.Exit(1)

    try:
        loader = RuleLoader(config_path)
        rules = loader.load()
    except Exception as e:
        typer.secho(f"加载规则失败：{e}", fg=typer.colors.RED)
        raise typer.Exit(1)

    # 状态机
    sm = RuleStateMachine(config_path)

    # 过滤
    filtered = loader.query(report_type=report_type, dept=dept)

    RuleDisplay.print_header()
    for rule in filtered:
        state = sm.get_state(rule.rule_id)
        if not show_all and state == RuleState.SUPERSEDED:
            continue
        RuleDisplay.print_rule(rule, state.value)

    typer.echo(f"\n共 {len(filtered)} 条规则")


@app.command("update-rule")
def update_rule(
    ctx: typer.Context,
    rule_id: str = typer.Option(..., "--rule-id", "-id", help="要更新的规则ID"),
    report_type: Optional[str] = typer.Option(None, "--report-type", "-rt", help="报告类型"),
    dept: Optional[str] = typer.Option(None, "--dept", help="科室"),
    ai_service_id: Optional[str] = typer.Option(None, "--ai-service-id", "-ai", help="AI服务ID"),
    strength: Optional[str] = typer.Option(None, "--strength", "-s", help="水印强度"),
    priority: Optional[int] = typer.Option(None, "--priority", "-p", help="优先级"),
):
    """
    根据 rule_id 更新规则字段
    """
    config_path = _resolve_config(ctx)

    if not config_path.exists():
        typer.secho("配置文件不存在", fg=typer.colors.RED)
        raise typer.Exit(1)

    with open(config_path, 'r', encoding='utf-8') as f:
        raw = yaml.safe_load(f) or {}

    rules_list = raw.get('risk_rules', [])
    found = False
    for i, r in enumerate(rules_list):
        if r.get('rule_id') == rule_id:
            found = True
            if report_type is not None:
                r['report_type'] = report_type
            if dept is not None:
                r['dept'] = dept
            if ai_service_id is not None:
                r['ai_service_id'] = ai_service_id
            if strength is not None:
                if strength not in ('strong', 'weak', 'explicit'):
                    typer.secho(f"strength 须为 strong/weak/explicit 之一：{strength}", fg=typer.colors.RED)
                    raise typer.Exit(1)
                r['watermark_strength'] = strength
            if priority is not None:
                r['priority'] = priority
            break

    if not found:
        typer.secho(f"未找到规则ID：{rule_id}", fg=typer.colors.RED)
        raise typer.Exit(1)

    raw['risk_rules'] = rules_list
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(raw, f, allow_unicode=True, default_flow_style=False)

    typer.secho(f"规则已更新：{rule_id}", fg=typer.colors.GREEN)


@app.command("delete-rule")
def delete_rule(
    ctx: typer.Context,
    rule_id: str = typer.Option(..., "--rule-id", "-id", help="要删除的规则ID"),
):
    """
    根据 rule_id 删除规则（软删除，更新状态为 SUPERSEDED）
    """
    config_path = _resolve_config(ctx)

    sm = RuleStateMachine(config_path)
    state = sm.get_state(rule_id)

    if state == RuleState.SUPERSEDED:
        typer.secho(f"规则 {rule_id} 已处于停用状态", fg=typer.colors.YELLOW)
        raise typer.Exit(0)

    sm.deactivate_rule(rule_id)
    typer.secho(f"规则已停用：{rule_id}", fg=typer.colors.GREEN)


@app.command("validate-rules")
def validate_rules(
    ctx: typer.Context,
):
    """
    校验所有规则格式并报告冲突
    """
    config_path = _resolve_config(ctx)

    if not config_path.exists():
        typer.secho("配置文件不存在", fg=typer.colors.RED)
        raise typer.Exit(1)

    try:
        loader = RuleLoader(config_path)
        rules = loader.load()
        result = loader.validate()
    except Exception as e:
        typer.secho(f"加载规则失败：{e}", fg=typer.colors.RED)
        raise typer.Exit(1)

    # 基本校验
    if result['valid']:
        typer.secho("规则格式校验通过", fg=typer.colors.GREEN)
    else:
        typer.secho("规则格式校验失败：", fg=typer.colors.RED)
        for err in result['errors']:
            typer.echo(f"  - {err}")
        raise typer.Exit(1)

    # 冲突检测
    sm = RuleStateMachine(config_path)
    conflicts = sm.detect_conflicts(rules)

    if not conflicts:
        typer.secho("规则冲突检测通过（无冲突）", fg=typer.colors.GREEN)
    else:
        typer.secho(f"检测到 {len(conflicts)} 个冲突：", fg=typer.colors.YELLOW)
        for c in conflicts:
            typer.echo(f"  - {c['description']}")
            typer.echo(f"    涉及规则：{c['rule_ids']}")


# =============================================================================
# Entry point
# =============================================================================

def main():
    app()

if __name__ == "__main__":
    main()