"""
M1 热更新机制集成测试：FileWatcher + HotReloadEngine + RuleChangeEventBus
"""
import os
import time
import tempfile
import threading
from pathlib import Path
import yaml

import pytest

from rule_engine import RuleLoader, RuleStateMachine
from hot_reload import (
    FileWatcher,
    RuleChangeEventBus,
    RuleChangeEvent,
    RuleChangeEventType,
    HotReloadEngine,
    init_hot_reload_engine,
    shutdown_hot_reload_engine,
    get_hot_reload_engine,
)


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def temp_config_file(tmp_path):
    """创建临时配置文件"""
    config_path = tmp_path / "test_config.yaml"
    initial_rules = [
        {
            "rule_id": "rul_test_001",
            "report_type": "CT",
            "dept": "放射科",
            "ai_service_id": "CTBrain_Pneumonia",
            "watermark_strength": "strong",
            "priority": 10
        }
    ]
    config_data = {"risk_rules": initial_rules}
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config_data, f)
    yield config_path


@pytest.fixture
def rule_loader(temp_config_file):
    """创建 RuleLoader 实例"""
    loader = RuleLoader(temp_config_file)
    loader.load()
    return loader


@pytest.fixture
def rule_state_machine(temp_config_file):
    """创建 RuleStateMachine 实例"""
    return RuleStateMachine(temp_config_file)


# =============================================================================
# RuleChangeEventBus Tests
# =============================================================================

def test_event_bus_singleton():
    """测试事件总线单例模式"""
    bus1 = RuleChangeEventBus()
    bus2 = RuleChangeEventBus()
    assert bus1 is bus2, "RuleChangeEventBus 应该是单例"


def test_event_bus_subscribe_unsubscribe():
    """测试事件订阅与取消"""
    received_events: list = []

    def callback(event: RuleChangeEvent):
        received_events.append(event)

    bus = RuleChangeEventBus()
    bus.subscribe("test_module", callback)

    # 发布事件
    event = RuleChangeEvent(event_type=RuleChangeEventType.FILE_MODIFIED)
    bus.publish(event)

    assert len(received_events) == 1
    assert received_events[0].event_type == RuleChangeEventType.FILE_MODIFIED

    # 取消订阅
    bus.unsubscribe("test_module", callback)
    bus.publish(event)
    assert len(received_events) == 1, "取消订阅后不应再收到事件"


def test_event_bus_unsubscribe_all():
    """测试取消模块所有订阅"""
    received_events: list = []

    def callback1(event: RuleChangeEvent):
        received_events.append(event)

    bus = RuleChangeEventBus()
    bus.subscribe("test_module", callback1)
    bus.unsubscribe_all("test_module")

    bus.publish(RuleChangeEvent(event_type=RuleChangeEventType.FILE_MODIFIED))
    assert len(received_events) == 0


# =============================================================================
# FileWatcher Tests
# =============================================================================

def test_file_watcher_detects_modification(temp_config_file):
    """测试 FileWatcher 能检测到文件修改"""
    callback_count = []

    def on_modified():
        callback_count.append(1)

    watcher = FileWatcher(temp_config_file, poll_interval=0.5)
    watcher.on_modified(on_modified)
    watcher.start()

    try:
        # 等待初始扫描完成
        time.sleep(1.0)

        # 修改文件
        with open(temp_config_file, 'a', encoding='utf-8') as f:
            f.write("# 追加一行注释\n")

        # 等待 watcher 检测到变化
        time.sleep(3.0)

        assert len(callback_count) >= 1, f"FileWatcher 应检测到文件修改，实际触发 {len(callback_count)} 次"
    finally:
        watcher.stop()


def test_file_watcher_start_stop():
    """测试 FileWatcher 启动/停止"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        temp_path = f.name

    try:
        watcher = FileWatcher(temp_path, poll_interval=0.5)
        assert not watcher.is_running

        watcher.start()
        assert watcher.is_running

        watcher.stop()
        assert not watcher.is_running
    finally:
        os.unlink(temp_path)


# =============================================================================
# HotReloadEngine Tests
# =============================================================================

def test_hot_reload_engine_reload(temp_config_file, rule_loader, rule_state_machine):
    """测试热更新引擎手动触发重新加载"""
    engine = HotReloadEngine(
        config_path=temp_config_file,
        rule_loader=rule_loader,
        rule_state_machine=rule_state_machine,
        poll_interval=0.5
    )

    # 初始应加载1条规则
    assert len(rule_loader.rules) == 1

    # 手动触发热更新：添加新规则到文件
    new_rules = [
        {
            "rule_id": "rul_test_001",
            "report_type": "CT",
            "dept": "放射科",
            "ai_service_id": "CTBrain_Pneumonia",
            "watermark_strength": "strong",
            "priority": 10
        },
        {
            "rule_id": "rul_test_002",
            "report_type": "MRI",
            "dept": "放射科",
            "ai_service_id": "MRI_Liver_Nodule",
            "watermark_strength": "weak",
            "priority": 5
        }
    ]
    config_data = {"risk_rules": new_rules}
    with open(temp_config_file, 'w', encoding='utf-8') as f:
        yaml.dump(config_data, f)

    # 手动触发
    result = engine.trigger_reload()
    assert result is True
    assert len(rule_loader.rules) == 2


def test_hot_reload_engine_event_publish(temp_config_file, rule_loader, rule_state_machine):
    """测试热更新后事件发布"""
    received_events: list = []

    def on_rule_changed(event: RuleChangeEvent):
        received_events.append(event)

    engine = HotReloadEngine(
        config_path=temp_config_file,
        rule_loader=rule_loader,
        rule_state_machine=rule_state_machine,
        poll_interval=0.5
    )
    engine.subscribe("test_subscriber", on_rule_changed)

    # 手动触发热更新
    engine.trigger_reload()

    assert len(received_events) >= 1
    last_event = received_events[-1]
    assert last_event.event_type in (RuleChangeEventType.RULES_RELOADED, RuleChangeEventType.RELOAD_FAILED)


def test_hot_reload_engine_automatic_reload(temp_config_file, rule_loader, rule_state_machine):
    """测试热更新引擎自动检测文件变更并重新加载"""
    engine = HotReloadEngine(
        config_path=temp_config_file,
        rule_loader=rule_loader,
        rule_state_machine=rule_state_machine,
        poll_interval=0.5
    )
    engine.start()

    try:
        # 等待初始加载
        time.sleep(1.5)

        # 修改文件，增加一条规则
        new_rules = [
            {
                "rule_id": "rul_test_autoload",
                "report_type": "XRAY",
                "dept": "急诊",
                "ai_service_id": "XRAY_Fracture",
                "watermark_strength": "explicit",
                "priority": 8
            }
        ]
        config_data = {"risk_rules": new_rules}
        with open(temp_config_file, 'w', encoding='utf-8') as f:
            yaml.dump(config_data, f)

        # 等待热更新触发（最多10秒）
        max_wait = 10.0
        start = time.time()
        while time.time() - start < max_wait:
            if len(rule_loader.rules) == 1 and rule_loader.rules[0].rule_id == "rul_test_autoload":
                break
            time.sleep(0.5)

        assert len(rule_loader.rules) == 1
        assert rule_loader.rules[0].rule_id == "rul_test_autoload"
    finally:
        engine.stop()


def test_hot_reload_engine_invalid_yaml_recovery(temp_config_file, rule_loader, rule_state_machine):
    """测试热更新引擎在 YAML 损坏时仍能恢复（发布 RELOAD_FAILED 事件）"""
    received_events: list = []

    def on_event(event: RuleChangeEvent):
        received_events.append(event)

    engine = HotReloadEngine(
        config_path=temp_config_file,
        rule_loader=rule_loader,
        rule_state_machine=rule_state_machine,
        poll_interval=0.5
    )
    engine.subscribe("test_recovery", on_event)
    engine.start()

    try:
        time.sleep(1.0)

        # 写入非法 YAML 内容
        with open(temp_config_file, 'w', encoding='utf-8') as f:
            f.write("invalid: yaml: content: [}\n")

        # 等待热更新检测到错误
        time.sleep(4.0)

        # 检查是否收到 RELOAD_FAILED 事件
        failed_events = [e for e in received_events if e.event_type == RuleChangeEventType.RELOAD_FAILED]
        assert len(failed_events) >= 1, "无效 YAML 应触发 RELOAD_FAILED 事件"
    finally:
        engine.stop()


# =============================================================================
# Global Instance Tests
# =============================================================================

def test_global_engine_init_and_shutdown(temp_config_file, rule_loader, rule_state_machine):
    """测试全局热更新引擎初始化与关闭"""
    engine = init_hot_reload_engine(
        config_path=temp_config_file,
        rule_loader=rule_loader,
        rule_state_machine=rule_state_machine,
        poll_interval=0.5
    )

    assert get_hot_reload_engine() is engine

    engine.start()
    assert engine.is_running is True

    engine.start()  # 确保不重复报错

    shutdown_hot_reload_engine()
    assert get_hot_reload_engine() is None
