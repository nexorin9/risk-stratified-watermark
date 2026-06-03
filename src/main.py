"""
M6 HIS 适配层主入口：FastAPI 应用
注册所有路由：/health、/ready、/embed、/detect、/evidence、/rules、/audit
配置中间件：CORS、日志、启动事件
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

# Setup path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager

from src.rule_engine import RuleLoader, RuleStateMachine
from src.hot_reload import init_hot_reload_engine, shutdown_hot_reload_engine
from src.his_adapter import create_app as create_rules_app
from src.watermark_routes import create_embed_routes, EmbedRouter
from src.detector_routes import create_detector_routes, DetectorRouter

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# =============================================================================
# App Lifespan
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理：启动时初始化，关闭时清理"""
    # Startup
    logger.info("风险分级水印策略引擎启动中...")

    # Initialize rule engine
    config_path = Path(__file__).parent.parent / "config.yaml"
    try:
        rule_loader = RuleLoader(config_path)
        rule_state_machine = RuleStateMachine(config_path)
        rules = rule_loader.load()
        for rule in rules:
            try:
                rule_state_machine.activate_rule(rule.rule_id)
            except Exception:
                pass
        logger.info(f"规则引擎初始化完成，加载 {len(rules)} 条规则")
    except Exception as e:
        logger.warning(f"规则引擎初始化警告: {e}")

    # Initialize hot reload engine
    try:
        hot_engine = init_hot_reload_engine(
            config_path=config_path,
            rule_loader=rule_loader,
            rule_state_machine=rule_state_machine,
        )
        hot_engine.start()
        logger.info("热更新引擎已启动")
    except Exception as e:
        logger.warning(f"热更新引擎初始化失败: {e}")

    logger.info("风险分级水印策略引擎启动完成")

    yield

    # Shutdown
    logger.info("风险分级水印策略引擎关闭中...")
    shutdown_hot_reload_engine()
    logger.info("风险分级水印策略引擎已关闭")


# =============================================================================
# FastAPI App Factory
# =============================================================================

def create_application() -> FastAPI:
    """
    创建 FastAPI 应用实例

    注册路由：
    - /health：健康检查
    - /ready：就绪检查
    - /embed：水印嵌入
    - /detect：水印检测
    - /evidence：举证包生成
    - /rules：规则查询
    - /audit：审计日志
    """
    app = FastAPI(
        title="风险分级水印策略引擎",
        description=(
            "根据临床场景风险等级动态选择水印强度（危急值报告强水印抗删除、"
            "普通报告弱标注低干扰），在合规溯源与医护工作流干扰之间取得平衡。"
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    # ---- CORS ----
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # 允许院内门户域名
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ---- Register Routes ----

    # Health check
    @app.get("/health", tags=["健康检查"])
    async def health():
        """健康检查端点"""
        return {"status": "ok", "version": "1.0.0"}

    # Ready check
    @app.get("/ready", tags=["健康检查"])
    async def ready():
        """
        就绪检查端点
        检查规则配置是否加载完成
        """
        config_path = Path(__file__).parent.parent / "config.yaml"
        try:
            loader = RuleLoader(config_path)
            rules = loader.load()
            return {
                "status": "ready",
                "rule_count": len(rules),
            }
        except Exception as e:
            logger.error(f"就绪检查失败: {e}")
            raise HTTPException(status_code=503, detail=f"服务未就绪: {str(e)}")

    # Watermark embed routes
    embed_router = EmbedRouter(config_path=Path(__file__).parent.parent / "config.yaml")
    for path, handler, methods in embed_router.get_routes():
        for method in methods:
            app.add_api_route(path, handler, methods=[method], tags=["水印嵌入"])

    # Watermark detect routes
    detector_router = DetectorRouter()
    for path, handler, methods in detector_router.get_routes():
        for method in methods:
            app.add_api_route(path, handler, methods=[method], tags=["水印检测"])

    # ---- Rules API (from his_adapter) ----
    rules_app = create_rules_app(config_path=Path(__file__).parent.parent / "config.yaml")
    for route in rules_app.routes:
        if hasattr(route, "path") and route.path.startswith("/rules"):
            app.routes.append(route)

    # ---- API Key Auth Middleware (stub) ----
    @app.middleware("http")
    async def api_key_auth_middleware(request, call_next):
        """
        API 鉴权中间件 stub

        检查 X-API-Key 请求头（若配置了 API_KEY_SECRET）
        内网调试模式：AUTH_ENABLED=false 时跳过鉴权
        """
        import os
        from fastapi import Request

        # Check if auth is disabled
        if os.getenv("AUTH_ENABLED", "true").lower() == "false":
            return await call_next(request)

        # Check for API key
        api_key = request.headers.get("X-API-Key")
        expected_key = os.getenv("API_KEY_SECRET", "")

        if expected_key and not api_key:
            raise HTTPException(status_code=401, detail="缺少 API Key")

        if expected_key and api_key != expected_key:
            raise HTTPException(status_code=401, detail="无效的 API Key")

        return await call_next(request)

    return app


# =============================================================================
# Application Instance
# =============================================================================

app = create_application()


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    """CLI 入口：使用 uvicorn 启动服务"""
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="风险分级水印策略引擎")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址")
    parser.add_argument("--port", type=int, default=8000, help="监听端口")
    parser.add_argument("--reload", action="store_true", help="启用热重载")
    args = parser.parse_args()

    uvicorn.run(
        "src.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()