"""
M1 规则配置层进阶：config.yaml 文件监听与热更新机制
实现 FileWatcher 类 + 事件订阅机制 + 热更新引擎
"""
from __future__ import annotations

import os
import threading
import time
import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime

from src.rule_engine import RuleLoader, RuleStateMachine

logger = logging.getLogger(__name__)


# =============================================================================
# Events
# =============================================================================

class RuleChangeEventType(str, Enum):
    RULES_RELOADED = "RULES_RELOADED"
    FILE_MODIFIED = "FILE_MODIFIED"
    RELOAD_FAILED = "RELOAD_FAILED"


@dataclass
class RuleChangeEvent:
    """规则变更事件"""
    event_type: RuleChangeEventType
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    rule_count: int = 0
    error_message: Optional[str] = None
    file_path: Optional[str] = None


# =============================================================================
# Event Bus (pub/sub)
# =============================================================================

class RuleChangeEventBus:
    """
    规则变更事件总线：支持多模块订阅规则变更通知
    各模块（嵌入引擎、检测API等）可订阅并刷新本地规则缓存
    """
    _instance: Optional["RuleChangeEventBus"] = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        # 单例模式，确保全局唯一事件总线
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._subscribers: Dict[str, List[Callable[[RuleChangeEvent], None]]] = {}
        self._sub_lock = threading.Lock()
        self._initialized = True
        logger.info("RuleChangeEventBus initialized (singleton)")

    def subscribe(self, module_name: str, callback: Callable[[RuleChangeEvent], None]) -> None:
        """
        订阅规则变更事件

        Args:
            module_name: 订阅者模块名（如 "watermark_core", "detector_api"）
            callback: 事件触发时的回调函数
        """
        with self._sub_lock:
            if module_name not in self._subscribers:
                self._subscribers[module_name] = []
            if callback not in self._subscribers[module_name]:
                self._subscribers[module_name].append(callback)
                logger.info(f"模块 [{module_name}] 已订阅规则变更事件")

    def unsubscribe(self, module_name: str, callback: Callable[[RuleChangeEvent], None]) -> None:
        """取消订阅"""
        with self._sub_lock:
            if module_name in self._subscribers:
                self._subscribers[module_name] = [
                    cb for cb in self._subscribers[module_name] if cb != callback
                ]
                logger.info(f"模块 [{module_name}] 已取消订阅规则变更事件")

    def unsubscribe_all(self, module_name: str) -> None:
        """取消模块的所有订阅"""
        with self._sub_lock:
            if module_name in self._subscribers:
                del self._subscribers[module_name]
                logger.info(f"模块 [{module_name}] 已取消所有规则变更事件订阅")

    def publish(self, event: RuleChangeEvent) -> None:
        """
        发布规则变更事件，通知所有订阅者

        Args:
            event: 规则变更事件
        """
        with self._sub_lock:
            subscribers_snapshot = dict(self._subscribers)

        logger.info(f"发布规则变更事件: {event.event_type.value}，共 {len(subscribers_snapshot)} 个订阅者")
        for module_name, callbacks in subscribers_snapshot.items():
            for callback in callbacks:
                try:
                    callback(event)
                except Exception as e:
                    logger.error(f"模块 [{module_name}] 回调异常: {e}", exc_info=True)


# =============================================================================
# File Watcher
# =============================================================================

class FileWatcher:
    """
    config.yaml 文件监听器：基于 mtime 变化检测配置文件修改
    """

    def __init__(self, file_path: str | Path, poll_interval: float = 2.0):
        self.file_path = Path(file_path)
        self.poll_interval = poll_interval
        self._last_mtime: Optional[float] = None
        self._running = False
        self._watch_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._callbacks: List[Callable[[], None]] = []

    def _get_mtime(self) -> Optional[float]:
        """获取文件当前 mtime"""
        if not self.file_path.exists():
            return None
        try:
            return os.path.getmtime(self.file_path)
        except OSError:
            return None

    def _check_and_notify(self) -> bool:
        """
        检查文件是否发生变化

        Returns:
            True if file was modified (mtime changed), False otherwise
        """
        current_mtime = self._get_mtime()
        if current_mtime is None:
            return False

        if self._last_mtime is None:
            self._last_mtime = current_mtime
            return False

        if current_mtime != self._last_mtime:
            self._last_mtime = current_mtime
            logger.info(f"检测到配置文件修改: {self.file_path}")
            return True

        return False

    def _watch_loop(self) -> None:
        """监听循环（后台线程）"""
        logger.info(f"FileWatcher 启动，监听文件: {self.file_path}，轮询间隔: {self.poll_interval}s")
        while not self._stop_event.is_set():
            try:
                if self._check_and_notify():
                    for callback in self._callbacks:
                        try:
                            callback()
                        except Exception as e:
                            logger.error(f"FileWatcher 回调异常: {e}", exc_info=True)
            except Exception as e:
                logger.error(f"FileWatcher 检查异常: {e}", exc_info=True)

            self._stop_event.wait(self.poll_interval)

        logger.info(f"FileWatcher 已停止，监听文件: {self.file_path}")

    def start(self) -> None:
        """启动文件监听（后台线程）"""
        if self._running:
            logger.warning("FileWatcher 已在运行")
            return

        self._last_mtime = self._get_mtime()
        self._stop_event.clear()
        self._running = True
        self._watch_thread = threading.Thread(target=self._watch_loop, daemon=True, name="FileWatcher")
        self._watch_thread.start()

    def stop(self) -> None:
        """停止文件监听"""
        if not self._running:
            return

        self._stop_event.set()
        if self._watch_thread:
            self._watch_thread.join(timeout=5.0)
        self._running = False
        logger.info(f"FileWatcher 已停止")

    def on_modified(self, callback: Callable[[], None]) -> None:
        """注册文件修改回调"""
        self._callbacks.append(callback)

    @property
    def is_running(self) -> bool:
        """是否正在监听"""
        return self._running


# =============================================================================
# Hot Reload Engine
# =============================================================================

class HotReloadEngine:
    """
    规则热更新引擎：整合 FileWatcher + RuleLoader + RuleChangeEventBus
    当 config.yaml 外部修改后，自动重新加载规则并通知订阅者
    """

    def __init__(
        self,
        config_path: str | Path,
        rule_loader: RuleLoader,
        rule_state_machine: Optional[RuleStateMachine] = None,
        poll_interval: float = 2.0
    ):
        self.config_path = Path(config_path)
        self.rule_loader = rule_loader
        self.rule_state_machine = rule_state_machine
        self.poll_interval = poll_interval

        self._file_watcher = FileWatcher(config_path, poll_interval=poll_interval)
        self._event_bus = RuleChangeEventBus()
        self._running = False
        self._reload_lock = threading.Lock()
        self._reload_count = 0

        # 注册文件修改回调
        self._file_watcher.on_modified(self._on_config_modified)

    def _on_config_modified(self) -> None:
        """配置文件被修改时的处理逻辑"""
        with self._reload_lock:
            self._reload_count += 1
            reload_count = self._reload_count

        logger.info(f"触发热更新（第 {reload_count} 次），重新加载规则...")

        try:
            # 重新加载规则
            rules = self.rule_loader.reload()
            rule_count = len(rules)

            # 如果有状态机，重新激活所有规则
            if self.rule_state_machine:
                for rule in rules:
                    try:
                        self.rule_state_machine.activate_rule(rule.rule_id)
                    except Exception:
                        pass  # 已激活的规则会跳过

            logger.info(f"热更新成功，加载 {rule_count} 条规则")

            # 发布事件
            event = RuleChangeEvent(
                event_type=RuleChangeEventType.RULES_RELOADED,
                rule_count=rule_count,
                file_path=str(self.config_path)
            )
            self._event_bus.publish(event)

        except Exception as e:
            logger.error(f"热更新失败: {e}", exc_info=True)
            event = RuleChangeEvent(
                event_type=RuleChangeEventType.RELOAD_FAILED,
                error_message=str(e),
                file_path=str(self.config_path)
            )
            self._event_bus.publish(event)

    def start(self) -> None:
        """启动热更新引擎"""
        if self._running:
            logger.warning("HotReloadEngine 已在运行")
            return

        logger.info("启动热更新引擎")
        self._file_watcher.start()
        self._running = True

    def stop(self) -> None:
        """停止热更新引擎"""
        if not self._running:
            return

        logger.info("停止热更新引擎")
        self._file_watcher.stop()
        self._running = False

    def subscribe(self, module_name: str, callback: Callable[[RuleChangeEvent], None]) -> None:
        """订阅规则变更事件"""
        self._event_bus.subscribe(module_name, callback)

    def unsubscribe(self, module_name: str, callback: Callable[[RuleChangeEvent], None]) -> None:
        """取消订阅"""
        self._event_bus.unsubscribe(module_name, callback)

    def trigger_reload(self) -> bool:
        """
        手动触发一次热更新（对应 POST /rules/reload 端点）

        Returns:
            True if reload succeeded, False otherwise
        """
        try:
            self._on_config_modified()
            return True
        except Exception as e:
            logger.error(f"手动触发热更新失败: {e}")
            return False

    @property
    def reload_count(self) -> int:
        """累计热更新次数"""
        return self._reload_count

    @property
    def is_running(self) -> bool:
        """是否正在运行"""
        return self._running


# =============================================================================
# Global hot reload engine instance (for FastAPI lifespan)
# =============================================================================

_global_hot_reload_engine: Optional[HotReloadEngine] = None


def get_hot_reload_engine() -> Optional[HotReloadEngine]:
    """获取全局热更新引擎实例（尚未初始化返回 None）"""
    return _global_hot_reload_engine


def init_hot_reload_engine(
    config_path: str | Path,
    rule_loader: RuleLoader,
    rule_state_machine: Optional[RuleStateMachine] = None,
    poll_interval: float = 2.0
) -> HotReloadEngine:
    """初始化全局热更新引擎（在 FastAPI 启动时调用）"""
    global _global_hot_reload_engine
    _global_hot_reload_engine = HotReloadEngine(
        config_path=config_path,
        rule_loader=rule_loader,
        rule_state_machine=rule_state_machine,
        poll_interval=poll_interval
    )
    return _global_hot_reload_engine


def shutdown_hot_reload_engine() -> None:
    """关闭全局热更新引擎（在 FastAPI 关闭时调用）"""
    global _global_hot_reload_engine
    if _global_hot_reload_engine:
        _global_hot_reload_engine.stop()
        _global_hot_reload_engine = None
