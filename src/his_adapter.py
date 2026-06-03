"""
M1 规则配置曾 API：对信息科暴露 REST API 查询接口
实现 GET /rules, GET /rules/{report_type}, GET /rules/strategy, POST /rules/reload
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.rule_engine import RuleLoader, RiskRuleSchema, RuleStateMachine, RuleValidationError
from src.watermark_strategy_selector import WatermarkStrategySelector, StrategyResult

logger = logging.getLogger(__name__)

# =============================================================================
# Pydantic Models
# =============================================================================

class RuleResponse(BaseModel):
    """规则响应模型"""
    rule_id: str
    report_type: str
    dept: str
    ai_service_id: str
    watermark_strength: str
    priority: int
    state: str = "ACTIVE"

    class Config:
        from_attributes = True


class StrategyQuery(BaseModel):
    """策略查询请求模型"""
    report_type: Optional[str] = None
    dept: Optional[str] = None
    ai_service_id: Optional[str] = None


class StrategyResponse(BaseModel):
    """策略响应模型"""
    strategy: str
    rule_id: Optional[str]
    version: int
    match_type: str


class ReloadResponse(BaseModel):
    """热更新响应模型"""
    success: bool
    message: str
    rule_count: int = 0


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str = "healthy"
    version: str = "1.0.0"


# =============================================================================
# FastAPI App Factory
# =============================================================================

def create_app(
    config_path: str | Path = "config.yaml",
    hot_reload_engine=None
) -> FastAPI:
    """
    创建 FastAPI 应用实例

    Args:
        config_path: 规则配置文件路径
        hot_reload_engine: 热更新引擎实例（可选）
    """
    app = FastAPI(
        title="风险分级水印策略引擎 API",
        description="对信息科暴露规则查询、策略路由、热更新等 REST 接口",
        version="1.0.0",
    )

    # CORS 配置
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # 允许院内门户域名
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 全局依赖
    rule_loader = RuleLoader(config_path)
    rule_state_machine = RuleStateMachine(config_path)
    strategy_selector = WatermarkStrategySelector(config_path, rule_loader, rule_state_machine)

    # 记录热更新引擎引用
    app.state.hot_reload_engine = hot_reload_engine
    app.state.rule_loader = rule_loader
    app.state.rule_state_machine = rule_state_machine
    app.state.strategy_selector = strategy_selector

    # =================================================================
    # Routes
    # =================================================================

    @app.get("/health", response_model=HealthResponse, tags=["健康检查"])
    async def health():
        """健康检查端点"""
        return HealthResponse(status="ok")

    @app.get("/rules", response_model=List[RuleResponse], tags=["规则查询"])
    async def list_rules(
        report_type: Optional[str] = Query(None, description="按报告类型过滤"),
        dept: Optional[str] = Query(None, description="按科室过滤"),
        show_all: bool = Query(False, description="显示所有状态（包括停用）"),
    ):
        """
        获取所有生效规则列表

        支持按 report_type 和 dept 过滤
        """
        try:
            rules = rule_loader.load()
        except Exception as e:
            logger.error(f"加载规则失败: {e}")
            raise HTTPException(status_code=500, detail=f"加载规则失败: {str(e)}")

        # 过滤
        filtered = rule_loader.query(report_type=report_type, dept=dept)

        # 状态过滤
        result = []
        for rule in filtered:
            state = rule_state_machine.get_state(rule.rule_id)
            if not show_all and state.value == "SUPERSEDED":
                continue
            result.append(RuleResponse(
                rule_id=rule.rule_id,
                report_type=rule.report_type,
                dept=rule.dept,
                ai_service_id=rule.ai_service_id,
                watermark_strength=rule.watermark_strength,
                priority=rule.priority,
                state=state.value,
            ))

        return result

    @app.get("/rules/strategy", response_model=StrategyResponse, tags=["策略路由"])
    async def get_strategy(
        report_type: Optional[str] = Query(None, description="报告类型"),
        dept: Optional[str] = Query(None, description="科室"),
        ai_service_id: Optional[str] = Query(None, description="AI服务ID"),
    ):
        """
        查询推荐水印策略

        根据 report_type × dept × ai_service_id 三维匹配，返回推荐的水印强度策略
        """
        result = strategy_selector.route_strategy(
            report_type=report_type,
            dept=dept,
            ai_service_id=ai_service_id,
        )
        return StrategyResponse(
            strategy=result.strategy,
            rule_id=result.rule_id,
            version=result.version,
            match_type=result.match_type,
        )

    @app.get("/rules/{report_type}", response_model=List[RuleResponse], tags=["规则查询"])
    async def get_rules_by_type(report_type: str):
        """
        查询特定报告类型的规则

        Args:
            report_type: 报告类型（如 CT/MRI/XRAY/超声/病理/检验/内镜/其他）
        """
        try:
            rules = rule_loader.load()
        except Exception as e:
            logger.error(f"加载规则失败: {e}")
            raise HTTPException(status_code=500, detail=f"加载规则失败: {str(e)}")

        # 检查 report_type 有效性
        allowed_types = ('CT', 'MRI', 'XRAY', '超声', '病理', '检验', '内镜', '其他')
        if report_type not in allowed_types:
            raise HTTPException(
                status_code=422,
                detail=f"report_type 须为 {allowed_types} 之一，实际：{report_type}"
            )

        filtered = rule_loader.query(report_type=report_type)
        result = []
        for rule in filtered:
            state = rule_state_machine.get_state(rule.rule_id)
            result.append(RuleResponse(
                rule_id=rule.rule_id,
                report_type=rule.report_type,
                dept=rule.dept,
                ai_service_id=rule.ai_service_id,
                watermark_strength=rule.watermark_strength,
                priority=rule.priority,
                state=state.value,
            ))
        return result

    @app.post("/rules/reload", response_model=ReloadResponse, tags=["规则管理"])
    async def reload_rules():
        """
        手动触发规则热更新

        供信息科调试使用，重新加载 config.yaml 并生效
        """
        if app.state.hot_reload_engine is None:
            # 无热更新引擎时，手动触发 RuleLoader.reload()
            try:
                rules = rule_loader.reload()
                # 重新激活所有规则
                for rule in rules:
                    try:
                        rule_state_machine.activate_rule(rule.rule_id)
                    except Exception:
                        pass
                return ReloadResponse(
                    success=True,
                    message="规则重新加载成功",
                    rule_count=len(rules),
                )
            except Exception as e:
                logger.error(f"手动热更新失败: {e}")
                return ReloadResponse(
                    success=False,
                    message=f"热更新失败: {str(e)}",
                    rule_count=0,
                )
        else:
            # 有热更新引擎时，触发引擎重载
            success = app.state.hot_reload_engine.trigger_reload()
            if success:
                rules = rule_loader.rules
                return ReloadResponse(
                    success=True,
                    message="热更新触发成功",
                    rule_count=len(rules),
                )
            else:
                return ReloadResponse(
                    success=False,
                    message="热更新触发失败",
                    rule_count=0,
                )

    return app


# =============================================================================
# Standalone app instance (for uvicorn)
# =============================================================================

app_instance: Optional[FastAPI] = None


def get_app() -> FastAPI:
    """获取 FastAPI 应用实例（用于 uvicorn 启动）"""
    global app_instance
    if app_instance is None:
        app_instance = create_app()
    return app_instance


if __name__ == "__main__":
    import uvicorn
    app = get_app()
    uvicorn.run(app, host="0.0.0.0", port=8000)