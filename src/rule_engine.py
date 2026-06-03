"""
M1 规则配置层核心：风险分级规则 JSON Schema 与规则解析器
"""
from __future__ import annotations

import json
import yaml
from enum import Enum
from pathlib import Path
from typing import List, Optional, Dict, Any, Set
from datetime import datetime

from pydantic import BaseModel, Field, field_validator
from pydantic_core import PydanticCustomError


# =============================================================================
# Pydantic Models
# =============================================================================

class RiskRuleSchema(BaseModel):
    """风险分级规则数据模型"""
    rule_id: str = Field(..., description="规则唯一标识，格式：rul_xxxx")
    report_type: str = Field(..., description="报告类型：CT/MRI/XRAY/超声/病理/检验/内镜/其他")
    dept: str = Field(..., description="科室编码，如：放射科/心内科/ICU/急诊/神外")
    ai_service_id: str = Field(..., description="AI服务ID，如：CTBrain_Pneumonia/MRI_Liver_Nodule")
    watermark_strength: str = Field(..., description="水印强度：strong（抗删除）/ weak（低干扰）/ explicit（显式标注）")
    priority: int = Field(default=0, description="规则优先级，数值越大优先级越高")

    @field_validator('watermark_strength')
    @classmethod
    def validate_strength(cls, v: str) -> str:
        allowed = ('strong', 'weak', 'explicit')
        if v not in allowed:
            raise ValueError(f"watermark_strength 须为 {allowed} 之一，实际：{v}")
        return v

    @field_validator('report_type')
    @classmethod
    def validate_report_type(cls, v: str) -> str:
        allowed = ('CT', 'MRI', 'XRAY', '超声', '病理', '检验', '内镜', '其他')
        if v not in allowed:
            raise ValueError(f"report_type 须为 {allowed} 之一，实际：{v}")
        return v

    class Config:
        json_schema_extra = {
            "example": {
                "rule_id": "rul_0001",
                "report_type": "CT",
                "dept": "放射科",
                "ai_service_id": "CTBrain_Pneumonia",
                "watermark_strength": "strong",
                "priority": 10
            }
        }


# =============================================================================
# Rule Loader
# =============================================================================

class RuleValidationError(Exception):
    """规则格式校验异常"""
    pass


class RuleLoader:
    """规则加载器：从 config.yaml 加载规则列表并解析为 RiskRule 对象"""

    def __init__(self, config_path: str | Path):
        self.config_path = Path(config_path)
        self._rules: List[RiskRuleSchema] = []
        self._loaded_at: Optional[float] = None

    def load(self) -> List[RiskRuleSchema]:
        """从 config.yaml 加载规则列表"""
        if not self.config_path.exists():
            raise FileNotFoundError(f"配置文件不存在：{self.config_path}")

        with open(self.config_path, 'r', encoding='utf-8') as f:
            raw = yaml.safe_load(f)

        if not raw:
            raise RuleValidationError("配置文件为空")

        rules_data = raw.get('risk_rules', [])
        if not isinstance(rules_data, list):
            raise RuleValidationError("risk_rules 须为列表")

        # 校验每条规则格式
        validated_rules: List[RiskRuleSchema] = []
        for idx, item in enumerate(rules_data):
            try:
                rule = RiskRuleSchema(**item)
                validated_rules.append(rule)
            except Exception as e:
                raise RuleValidationError(f"规则[{idx}] 格式错误：{e}")

        self._rules = validated_rules
        return self._rules

    def reload(self) -> List[RiskRuleSchema]:
        """重新加载规则（用于热更新）"""
        self._rules = []
        return self.load()

    @property
    def rules(self) -> List[RiskRuleSchema]:
        """返回当前已加载的规则列表"""
        return self._rules

    def query(
        self,
        report_type: Optional[str] = None,
        dept: Optional[str] = None,
        ai_service_id: Optional[str] = None
    ) -> List[RiskRuleSchema]:
        """
        查询匹配指定条件的规则

        匹配逻辑：同时满足 report_type、dept、ai_service_id 的规则；
        若某条件为 None，则该条件不参与过滤（返回所有满足其他条件的规则）。
        """
        results = self._rules

        if report_type is not None:
            results = [r for r in results if r.report_type == report_type]
        if dept is not None:
            results = [r for r in results if r.dept == dept]
        if ai_service_id is not None:
            results = [r for r in results if r.ai_service_id == ai_service_id]

        # 按优先级降序排列
        results.sort(key=lambda r: r.priority, reverse=True)
        return results

    def get_by_rule_id(self, rule_id: str) -> Optional[RiskRuleSchema]:
        """根据 rule_id 精确查找单条规则"""
        for rule in self._rules:
            if rule.rule_id == rule_id:
                return rule
        return None

    def validate(self) -> Dict[str, Any]:
        """
        校验所有规则格式，返回校验结果
        返回：{valid: bool, errors: List[str], warnings: List[str]}
        """
        errors: List[str] = []
        warnings: List[str] = []

        # 1. 检查 rule_id 唯一性
        rule_ids = [r.rule_id for r in self._rules]
        duplicates = [rid for rid in rule_ids if rule_ids.count(rid) > 1]
        if duplicates:
            errors.append(f"rule_id 重复：{set(duplicates)}")

        # 2. 检查必要字段
        for idx, rule in enumerate(self._rules):
            if not rule.rule_id:
                errors.append(f"规则[{idx}] rule_id 为空")
            if not rule.report_type:
                errors.append(f"规则[{idx}] report_type 为空")
            if not rule.dept:
                errors.append(f"规则[{idx}] dept 为空")

        # 3. 检查 watermark_strength 有效值
        for idx, rule in enumerate(self._rules):
            if rule.watermark_strength not in ('strong', 'weak', 'explicit'):
                errors.append(f"规则[{idx}] watermark_strength 无效：{rule.watermark_strength}")

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings
        }


# =============================================================================
# Rule State Machine
# =============================================================================

class RuleState(str, Enum):
    """规则生命周期状态"""
    DRAFT = "DRAFT"       # 草稿态
    ACTIVE = "ACTIVE"     # 生效态
    SUPERSEDED = "SUPERSEDED"  # 被替代态（软删除）


class RuleHistoryEntry(BaseModel):
    """规则状态变更记录条目"""
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    from_state: Optional[RuleState] = None
    to_state: RuleState
    rule_id: str
    note: str = ""


class RuleStateMachine:
    """
    规则引擎状态机：维护规则生命周期状态（DRAFT → ACTIVE → SUPERSEDED）
    + 冲突检测（同一 report_type × dept 出现多条强水印规则）
    + 版本管理（每次规则变更生成新版本号，旧版本归档）
    """

    def __init__(self, config_path: str | Path):
        self.config_path = Path(config_path)
        self._state: Dict[str, RuleState] = {}  # rule_id → state
        self._versions: Dict[str, int] = {}     # rule_id → version
        self._history: List[RuleHistoryEntry] = []  # 变更历史
        self._load_state()

    def _load_state(self):
        """从配置文件加载状态（如果存在）"""
        state_file = self.config_path.with_suffix('.state.json')
        if state_file.exists():
            try:
                with open(state_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self._state = {k: RuleState(v) for k, v in data.get('state', {}).items()}
                    self._versions = data.get('versions', {})
                    hist_data = data.get('history', [])
                    self._history = [RuleHistoryEntry(**h) for h in hist_data]
            except Exception:
                pass  # 如果状态文件损坏，忽略

    def _save_state(self):
        """保存状态到文件"""
        state_file = self.config_path.with_suffix('.state.json')
        data = {
            'state': {k: v.value for k, v in self._state.items()},
            'versions': self._versions,
            'history': [h.model_dump() for h in self._history]
        }
        with open(state_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _ensure_rule_state(self, rule_id: str, default_state: RuleState = RuleState.ACTIVE):
        """确保规则状态已初始化"""
        if rule_id not in self._state:
            self._state[rule_id] = default_state
        if rule_id not in self._versions:
            self._versions[rule_id] = 1  # 初始版本为1

    def activate_rule(self, rule_id: str) -> bool:
        """
        激活规则：从 DRAFT → ACTIVE（首次激活），后续重复调用则跳过
        """
        self._ensure_rule_state(rule_id, RuleState.DRAFT)
        old_state = self._state[rule_id]

        if old_state == RuleState.ACTIVE:
            return True  # 已处于 ACTIVE 状态，无需重复记录

        new_state = RuleState.ACTIVE
        self._state[rule_id] = new_state
        # 版本号：初始化为1，激活时+1变成2
        if self._versions[rule_id] == 1:
            self._versions[rule_id] = 2
        else:
            self._versions[rule_id] += 1
        self._history.append(RuleHistoryEntry(
            from_state=old_state,
            to_state=new_state,
            rule_id=rule_id,
            note=f"规则激活"
        ))
        self._save_state()
        return True

    def deactivate_rule(self, rule_id: str) -> bool:
        """
        停用规则：软删除，更新状态为 SUPERSEDED
        """
        self._ensure_rule_state(rule_id)
        old_state = self._state[rule_id]
        new_state = RuleState.SUPERSEDED

        self._state[rule_id] = new_state
        self._versions[rule_id] += 1
        self._history.append(RuleHistoryEntry(
            from_state=old_state,
            to_state=new_state,
            rule_id=rule_id,
            note=f"规则停用/软删除"
        ))
        self._save_state()
        return True

    def get_state(self, rule_id: str) -> RuleState:
        """获取指定规则的状态"""
        self._ensure_rule_state(rule_id)
        return self._state[rule_id]

    def get_version(self, rule_id: str) -> int:
        """获取指定规则的版本号"""
        self._ensure_rule_state(rule_id)
        return self._versions[rule_id]

    def get_active_rules(self, rules: List[RiskRuleSchema]) -> List[RiskRuleSchema]:
        """过滤出当前处于 ACTIVE 状态的规则"""
        return [
            r for r in rules
            if self._state.get(r.rule_id, RuleState.ACTIVE) == RuleState.ACTIVE
        ]

    def detect_conflicts(self, rules: List[RiskRuleSchema]) -> List[Dict[str, Any]]:
        """
        检测规则冲突：同一 report_type × dept 出现多条强水印规则
        返回冲突列表，每条冲突包含 rule_ids 和冲突描述
        """
        conflicts = []
        strong_rules = [r for r in rules if r.watermark_strength == 'strong']

        # 按 (report_type, dept) 分组
        from collections import defaultdict
        grouped: Dict[str, List[RiskRuleSchema]] = defaultdict(list)
        for rule in strong_rules:
            key = (rule.report_type, rule.dept)
            grouped[key].append(rule)

        for (report_type, dept), rules_in_group in grouped.items():
            if len(rules_in_group) > 1:
                rule_ids = [r.rule_id for r in rules_in_group]
                conflicts.append({
                    "report_type": report_type,
                    "dept": dept,
                    "rule_ids": rule_ids,
                    "description": f"同一 report_type={report_type} × dept={dept} 存在 {len(rule_ids)} 条强水印规则，可能产生冲突"
                })

        return conflicts

    def get_history(self, rule_id: Optional[str] = None) -> List[RuleHistoryEntry]:
        """获取规则变更历史，可按 rule_id 过滤"""
        if rule_id is None:
            return self._history
        return [h for h in self._history if h.rule_id == rule_id]