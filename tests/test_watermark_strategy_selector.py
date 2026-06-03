"""
测试：水印策略选择器
"""
import pytest
from pathlib import Path
import tempfile
import yaml

from src.watermark_strategy_selector import WatermarkStrategySelector, StrategyResult


@pytest.fixture
def temp_config():
    """创建临时配置文件"""
    rules = [
        {
            "rule_id": "rul_0001",
            "report_type": "CT",
            "dept": "放射科",
            "ai_service_id": "CTBrain_Pneumonia",
            "watermark_strength": "strong",
            "priority": 10
        },
        {
            "rule_id": "rul_0002",
            "report_type": "MRI",
            "dept": "放射科",
            "ai_service_id": "*",
            "watermark_strength": "weak",
            "priority": 8
        },
        {
            "rule_id": "rul_0003",
            "report_type": "超声",
            "dept": "超声科",
            "ai_service_id": "Ultrasound_Heart",
            "watermark_strength": "explicit",
            "priority": 5
        },
    ]

    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False, encoding='utf-8') as f:
        yaml.dump({
            "default_strategy": "weak",
            "default_strength": "weak",
            "risk_rules": rules
        }, f)
        config_path = f.name

    yield config_path

    Path(config_path).unlink(missing_ok=True)


def test_route_strategy_exact_match(temp_config):
    """测试精确匹配"""
    selector = WatermarkStrategySelector(temp_config)

    # 精确匹配 rul_0001
    result = selector.route_strategy(
        report_type="CT",
        dept="放射科",
        ai_service_id="CTBrain_Pneumonia"
    )
    assert result.strategy == "strong"
    assert result.rule_id == "rul_0001"
    assert result.match_type == "exact"
    assert result.version >= 1


def test_route_strategy_partial_match(temp_config):
    """测试部分匹配（ai_service_id 为 *）"""
    selector = WatermarkStrategySelector(temp_config)

    # 部分匹配 rul_0002（CT + 放射科，但 ai_service_id 为 *）
    result = selector.route_strategy(
        report_type="MRI",
        dept="放射科",
        ai_service_id="MRI_Liver_Nodule"  # 不匹配 rul_0002 的 ai_service_id，但 rul_0002 的 ai_service_id 是 *
    )
    assert result.strategy == "weak"
    assert result.rule_id == "rul_0002"


def test_route_strategy_no_match(temp_config):
    """测试无匹配，回退到默认策略"""
    selector = WatermarkStrategySelector(temp_config)

    # 无匹配，回退到 default_strategy = "weak"
    result = selector.route_strategy(
        report_type="XRAY",
        dept="急诊科",
        ai_service_id="XRAY_Chest"
    )
    assert result.strategy == "weak"
    assert result.rule_id is None
    assert result.match_type == "default"


def test_route_from_metadata(temp_config):
    """测试从 metadata 字典路由"""
    selector = WatermarkStrategySelector(temp_config)

    metadata = {
        "report_type": "超声",
        "dept": "超声科",
        "ai_service_id": "Ultrasound_Heart"
    }
    result = selector.route_from_metadata(metadata)
    assert result.strategy == "explicit"
    assert result.rule_id == "rul_0003"


def test_default_strategy(temp_config):
    """测试获取默认策略"""
    selector = WatermarkStrategySelector(temp_config)
    assert selector.default_strategy == "weak"