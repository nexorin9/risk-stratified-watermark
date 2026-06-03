"""
M1 规则配置层测试：规则引擎 JSON Schema 与规则解析
"""
import pytest
import tempfile
import yaml
from pathlib import Path

from src.rule_engine import (
    RiskRuleSchema,
    RuleLoader,
    RuleValidationError,
    RuleStateMachine,
    RuleState,
    RuleHistoryEntry
)


@pytest.fixture
def sample_config():
    """样例配置文件"""
    return {
        'risk_rules': [
            {
                'rule_id': 'rul_0001',
                'report_type': 'CT',
                'dept': '放射科',
                'ai_service_id': 'CTBrain_Pneumonia',
                'watermark_strength': 'strong',
                'priority': 10
            },
            {
                'rule_id': 'rul_0002',
                'report_type': 'MRI',
                'dept': '神外',
                'ai_service_id': 'MRI_Liver_Nodule',
                'watermark_strength': 'weak',
                'priority': 5
            },
            {
                'rule_id': 'rul_0003',
                'report_type': 'XRAY',
                'dept': '急诊',
                'ai_service_id': 'XRAY_Chest',
                'watermark_strength': 'explicit',
                'priority': 3
            }
        ]
    }


@pytest.fixture
def config_file(sample_config, tmp_path):
    """创建临时配置文件"""
    f = tmp_path / 'config.yaml'
    with open(f, 'w', encoding='utf-8') as fp:
        yaml.dump(sample_config, fp)
    return f


class TestRiskRuleSchema:
    """RiskRuleSchema 数据模型测试"""

    def test_valid_rule(self):
        """合法规则可通过校验"""
        rule = RiskRuleSchema(
            rule_id='rul_001',
            report_type='CT',
            dept='放射科',
            ai_service_id='CTBrain_Pneumonia',
            watermark_strength='strong',
            priority=10
        )
        assert rule.rule_id == 'rul_001'
        assert rule.watermark_strength == 'strong'

    def test_invalid_strength_rejected(self):
        """无效 watermark_strength 须被拒绝"""
        with pytest.raises(ValueError, match='watermark_strength 须为'):
            RiskRuleSchema(
                rule_id='rul_001',
                report_type='CT',
                dept='放射科',
                ai_service_id='CTBrain_Pneumonia',
                watermark_strength='invalid_strength',
                priority=10
            )

    def test_invalid_report_type_rejected(self):
        """无效 report_type 须被拒绝"""
        with pytest.raises(ValueError, match='report_type 须为'):
            RiskRuleSchema(
                rule_id='rul_001',
                report_type='INVALID',
                dept='放射科',
                ai_service_id='CTBrain_Pneumonia',
                watermark_strength='strong',
                priority=10
            )


class TestRuleLoader:
    """RuleLoader 规则加载器测试"""

    def test_load_success(self, config_file):
        """成功加载配置文件"""
        loader = RuleLoader(config_file)
        rules = loader.load()
        assert len(rules) == 3
        assert rules[0].rule_id == 'rul_0001'
        assert rules[0].watermark_strength == 'strong'

    def test_load_file_not_found(self, tmp_path):
        """文件不存在时抛出 FileNotFoundError"""
        loader = RuleLoader(tmp_path / 'nonexistent.yaml')
        with pytest.raises(FileNotFoundError):
            loader.load()

    def test_query_by_report_type(self, config_file):
        """按 report_type 查询规则"""
        loader = RuleLoader(config_file)
        loader.load()
        results = loader.query(report_type='CT')
        assert len(results) == 1
        assert results[0].dept == '放射科'

    def test_query_by_dept(self, config_file):
        """按 dept 查询规则"""
        loader = RuleLoader(config_file)
        loader.load()
        results = loader.query(dept='神外')
        assert len(results) == 1
        assert results[0].report_type == 'MRI'

    def test_query_by_ai_service_id(self, config_file):
        """按 ai_service_id 查询规则"""
        loader = RuleLoader(config_file)
        loader.load()
        results = loader.query(ai_service_id='XRAY_Chest')
        assert len(results) == 1
        assert results[0].dept == '急诊'

    def test_query_all_when_no_filter(self, config_file):
        """无过滤条件时返回全部规则"""
        loader = RuleLoader(config_file)
        loader.load()
        results = loader.query()
        assert len(results) == 3

    def test_query_returns_sorted_by_priority(self, config_file):
        """查询结果按优先级降序排列"""
        loader = RuleLoader(config_file)
        loader.load()
        results = loader.query()
        priorities = [r.priority for r in results]
        assert priorities == sorted(priorities, reverse=True)

    def test_get_by_rule_id(self, config_file):
        """根据 rule_id 精确查找"""
        loader = RuleLoader(config_file)
        loader.load()
        rule = loader.get_by_rule_id('rul_0002')
        assert rule is not None
        assert rule.report_type == 'MRI'

    def test_get_by_rule_id_not_found(self, config_file):
        """rule_id 不存在时返回 None"""
        loader = RuleLoader(config_file)
        loader.load()
        rule = loader.get_by_rule_id('rul_nonexistent')
        assert rule is None

    def test_validate_no_errors_on_valid_rules(self, config_file):
        """合法规则集通过校验"""
        loader = RuleLoader(config_file)
        loader.load()
        result = loader.validate()
        assert result['valid'] is True
        assert len(result['errors']) == 0

    def test_validate_detects_duplicate_rule_ids(self, tmp_path):
        """校验规则 ID 重复"""
        config = {
            'risk_rules': [
                {
                    'rule_id': 'rul_001',
                    'report_type': 'CT',
                    'dept': '放射科',
                    'ai_service_id': 'CTBrain_Pneumonia',
                    'watermark_strength': 'strong',
                    'priority': 10
                },
                {
                    'rule_id': 'rul_001',  # 重复
                    'report_type': 'MRI',
                    'dept': '神外',
                    'ai_service_id': 'MRI_Liver_Nodule',
                    'watermark_strength': 'weak',
                    'priority': 5
                }
            ]
        }
        f = tmp_path / 'config.yaml'
        with open(f, 'w', encoding='utf-8') as fp:
            yaml.dump(config, fp)
        loader = RuleLoader(f)
        loader.load()
        result = loader.validate()
        assert result['valid'] is False
        assert any('rule_id 重复' in e for e in result['errors'])

    def test_reload_refreshes_rules(self, config_file):
        """reload() 重新加载规则"""
        loader = RuleLoader(config_file)
        rules_first = loader.load()
        rules_second = loader.reload()
        assert len(rules_first) == len(rules_second)
        assert rules_first[0].rule_id == rules_second[0].rule_id


class TestRuleStateMachine:
    """RuleStateMachine 规则状态机测试"""

    def test_activate_rule(self, tmp_path):
        """激活规则：DRAFT → ACTIVE"""
        config_file = tmp_path / 'config.yaml'
        config_file.write_text('risk_rules: []', encoding='utf-8')
        sm = RuleStateMachine(config_file)
        sm.activate_rule('rul_test001')
        assert sm.get_state('rul_test001') == RuleState.ACTIVE
        # 版本号：初始化为1（草稿），激活后变为2（生效态）
        assert sm.get_version('rul_test001') == 2

    def test_deactivate_rule(self, tmp_path):
        """停用规则：软删除状态为 SUPERSEDED"""
        config_file = tmp_path / 'config.yaml'
        config_file.write_text('risk_rules: []', encoding='utf-8')
        sm = RuleStateMachine(config_file)
        sm.activate_rule('rul_test001')
        sm.deactivate_rule('rul_test001')
        assert sm.get_state('rul_test001') == RuleState.SUPERSEDED

    def test_state_transition_adds_history(self, tmp_path):
        """状态变更时记录历史"""
        config_file = tmp_path / 'config.yaml'
        config_file.write_text('risk_rules: []', encoding='utf-8')
        sm = RuleStateMachine(config_file)
        sm.activate_rule('rul_test001')
        history = sm.get_history('rul_test001')
        assert len(history) == 1
        assert history[0].to_state == RuleState.ACTIVE

    def test_detect_conflict_no_duplicates(self, config_file):
        """无冲突时检测通过"""
        sm = RuleStateMachine(config_file)
        loader = RuleLoader(config_file)
        rules = loader.load()
        conflicts = sm.detect_conflicts(rules)
        assert len(conflicts) == 0

    def test_detect_conflict_finds_duplicates(self, tmp_path):
        """同一 report_type × dept 多条强水印规则时检测到冲突"""
        config = {
            'risk_rules': [
                {
                    'rule_id': 'rul_conflict1',
                    'report_type': 'CT',
                    'dept': '放射科',
                    'ai_service_id': 'CTBrain_Pneumonia',
                    'watermark_strength': 'strong',
                    'priority': 10
                },
                {
                    'rule_id': 'rul_conflict2',
                    'report_type': 'CT',
                    'dept': '放射科',
                    'ai_service_id': 'CTBrain_Tumor',
                    'watermark_strength': 'strong',
                    'priority': 8
                }
            ]
        }
        f = tmp_path / 'conflict.yaml'
        import yaml
        with open(f, 'w', encoding='utf-8') as fp:
            yaml.dump(config, fp)
        sm = RuleStateMachine(f)
        loader = RuleLoader(f)
        rules = loader.load()
        conflicts = sm.detect_conflicts(rules)
        assert len(conflicts) == 1
        assert conflicts[0]['report_type'] == 'CT'
        assert conflicts[0]['dept'] == '放射科'
        assert len(conflicts[0]['rule_ids']) == 2

    def test_get_active_rules(self, config_file):
        """get_active_rules 过滤 ACTIVE 状态规则"""
        sm = RuleStateMachine(config_file)
        loader = RuleLoader(config_file)
        rules = loader.load()
        # 默认所有规则都处于 ACTIVE 状态
        active = sm.get_active_rules(rules)
        assert len(active) == 3
        # 停用一条规则后验证
        sm.deactivate_rule('rul_0002')
        active = sm.get_active_rules(rules)
        assert len(active) == 2
        assert all(r.rule_id != 'rul_0002' for r in active)