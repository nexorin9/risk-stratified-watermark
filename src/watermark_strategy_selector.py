"""
M1+M2 联动核心：水印策略选择器
根据 report_type × dept × ai_service_id 三维匹配结果，
由规则引擎返回的水印策略（strong/weak/explicit）决定调用哪种嵌入方法。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from datetime import datetime

from src.rule_engine import RuleLoader, RiskRuleSchema, RuleStateMachine, RuleState

logger = logging.getLogger(__name__)


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class StrategyResult:
    """策略路由结果"""
    strategy: str           # strong / weak / explicit
    rule_id: Optional[str]  # 匹配的规则ID（未匹配时为 None）
    version: int            # 规则版本（未匹配时为 0）
    match_type: str         # exact / partial / default


# =============================================================================
# Strategy Selector
# =============================================================================

class WatermarkStrategySelector:
    """
    水印策略选择器：根据 report_metadata 三维匹配结果决定水印强度

    匹配逻辑：
    1. 精确匹配：report_type + dept + ai_service_id 三者同时匹配
    2. 部分匹配：report_type + dept 匹配，ai_service_id 为通配符 "*"
    3. 默认回退：config.yaml 中的 default_strategy / default_strength

    输出：
    - strategy: strong / weak / explicit
    - rule_id: 匹配的规则ID（精确匹配时）
    - version: 规则版本号
    - match_type: exact / partial / default
    """

    def __init__(
        self,
        config_path: str | Path,
        rule_loader: Optional[RuleLoader] = None,
        rule_state_machine: Optional[RuleStateMachine] = None,
    ):
        self.config_path = Path(config_path)
        self._rule_loader = rule_loader or RuleLoader(config_path)
        self._rule_state_machine = rule_state_machine or RuleStateMachine(config_path)
        self._default_strategy: str = "weak"
        self._audit_log_path: Optional[Path] = None
        self._load_defaults()

    def _load_defaults(self) -> None:
        """从 config.yaml 加载默认策略"""
        import yaml
        if self.config_path.exists():
            with open(self.config_path, 'r', encoding='utf-8') as f:
                raw = yaml.safe_load(f) or {}
            self._default_strategy = raw.get('default_strategy', 'weak')
        logger.info(f"默认策略已加载: {self._default_strategy}")

    def _match_rule(
        self,
        rules: List[RiskRuleSchema],
        report_type: Optional[str],
        dept: Optional[str],
        ai_service_id: Optional[str],
    ) -> Optional[RiskRuleSchema]:
        """
        匹配规则：优先精确匹配，其次部分匹配

        精确匹配：三者同时不为 None 且完全相等
        部分匹配：report_type + dept 匹配，ai_service_id 为 "*"
        """
        # 先尝试精确匹配
        for rule in rules:
            match = True
            if report_type is not None and rule.report_type != report_type and rule.report_type != "*":
                match = False
            if dept is not None and rule.dept != dept and rule.dept != "*":
                match = False
            if ai_service_id is not None and rule.ai_service_id != ai_service_id and rule.ai_service_id != "*":
                match = False

            if match:
                # 精确匹配：三个字段都非通配符且相等
                exact = (
                    (report_type is None or rule.report_type == report_type or rule.report_type == "*")
                    and (dept is None or rule.dept == dept or rule.dept == "*")
                    and (ai_service_id is None or rule.ai_service_id == ai_service_id or rule.ai_service_id == "*")
                )
                return rule

        # 部分匹配：report_type + dept 匹配，ai_service_id 为 "*"
        for rule in rules:
            if rule.ai_service_id == "*":
                if report_type is not None and rule.report_type != report_type and rule.report_type != "*":
                    continue
                if dept is not None and rule.dept != dept and rule.dept != "*":
                    continue
                return rule

        return None

    def route_strategy(
        self,
        report_type: Optional[str] = None,
        dept: Optional[str] = None,
        ai_service_id: Optional[str] = None,
    ) -> StrategyResult:
        """
        路由策略：根据 report_metadata 路由到最优匹配规则

        Args:
            report_type: 报告类型（如 CT/MRI/XRAY/超声/病理/检验/内镜/其他）
            dept: 科室编码
            ai_service_id: AI服务ID

        Returns:
            StrategyResult: 包含 strategy, rule_id, version, match_type
        """
        # 加载当前生效规则
        try:
            rules = self._rule_loader.load()
        except Exception as e:
            logger.warning(f"加载规则失败，使用默认策略: {e}")
            return StrategyResult(
                strategy=self._default_strategy,
                rule_id=None,
                version=0,
                match_type="default"
            )

        # 过滤 ACTIVE 状态规则
        active_rules = self._rule_state_machine.get_active_rules(rules)

        # 匹配规则
        matched_rule = self._match_rule(active_rules, report_type, dept, ai_service_id)

        if matched_rule is None:
            # 无匹配，回退到默认策略
            logger.info(
                f"未匹配到规则，回退到默认策略: "
                f"report_type={report_type}, dept={dept}, ai_service_id={ai_service_id}"
            )
            self._audit_strategy_selection(
                strategy=self._default_strategy,
                rule_id=None,
                version=0,
                match_type="default",
                report_type=report_type,
                dept=dept,
                ai_service_id=ai_service_id,
            )
            return StrategyResult(
                strategy=self._default_strategy,
                rule_id=None,
                version=0,
                match_type="default"
            )

        # 获取规则版本
        version = self._rule_state_machine.get_version(matched_rule.rule_id)
        state = self._rule_state_machine.get_state(matched_rule.rule_id)

        # 判断匹配类型
        is_exact = (
            (report_type is not None and matched_rule.report_type == report_type)
            and (dept is not None and matched_rule.dept == dept)
            and (ai_service_id is not None and matched_rule.ai_service_id == ai_service_id)
        )
        match_type = "exact" if is_exact else "partial"

        strategy = matched_rule.watermark_strength

        logger.info(
            f"策略路由完成: [{match_type}] "
            f"report_type={report_type}, dept={dept}, ai_service_id={ai_service_id} → "
            f"strategy={strategy}, rule_id={matched_rule.rule_id}, version={version}"
        )

        # 记录到审计日志
        self._audit_strategy_selection(
            strategy=strategy,
            rule_id=matched_rule.rule_id,
            version=version,
            match_type=match_type,
            report_type=report_type,
            dept=dept,
            ai_service_id=ai_service_id,
        )

        return StrategyResult(
            strategy=strategy,
            rule_id=matched_rule.rule_id,
            version=version,
            match_type=match_type,
        )

    def route_from_metadata(self, metadata: Dict[str, Any]) -> StrategyResult:
        """
        从 metadata 字典路由策略

        Args:
            metadata: 包含 report_type/dept/ai_service_id 的字典

        Returns:
            StrategyResult
        """
        return self.route_strategy(
            report_type=metadata.get("report_type"),
            dept=metadata.get("dept"),
            ai_service_id=metadata.get("ai_service_id"),
        )

    def _audit_strategy_selection(
        self,
        strategy: str,
        rule_id: Optional[str],
        version: int,
        match_type: str,
        report_type: Optional[str],
        dept: Optional[str],
        ai_service_id: Optional[str],
    ) -> None:
        """
        记录策略选择到审计日志（JSONL 格式）

        这里使用 logging + JSON 格式记录，后续将由 M5 审计日志层接管。
        """
        import json

        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "event_type": "STRATEGY_ROUTED",
            "report_type": report_type,
            "dept": dept,
            "ai_service_id": ai_service_id,
            "strategy": strategy,
            "rule_id": rule_id,
            "version": version,
            "match_type": match_type,
        }

        # 使用标准 logging（后续 M5 审计日志层会替换为真正的 JSONL 写入器）
        logger.info(f"策略选择审计: {json.dumps(log_entry, ensure_ascii=False)}")

    def set_audit_log_path(self, path: str | Path) -> None:
        """设置审计日志路径（后续由 M5 审计日志层调用）"""
        self._audit_log_path = Path(path)

    @property
    def default_strategy(self) -> str:
        """获取默认策略"""
        return self._default_strategy