"""
M2 API 测试：水印嵌入 REST API 测试
"""
import io
import pytest
from pathlib import Path
from PIL import Image
from fastapi.testclient import TestClient
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.main import app


@pytest.fixture
def client():
    """创建测试客户端"""
    return TestClient(app)


@pytest.fixture
def sample_image():
    """创建测试用样本图像"""
    img = Image.new('RGB', (256, 256), color='red')
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    buf.seek(0)
    return buf


@pytest.fixture
def sample_metadata():
    """创建测试用元数据"""
    return {
        "report_type": "CT",
        "dept": " radiology",
        "ai_service_id": "ct_lung_ai_v1",
        "model_version": "v1.0.0",
    }


class TestEmbedAPI:
    """POST /embed 端点测试"""

    def test_embed_health(self, client):
        """测试健康检查端点"""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"

    def test_embed_formats(self, client):
        """测试支持的格式查询"""
        response = client.get("/embed/formats")
        assert response.status_code == 200
        data = response.json()
        assert "supported_formats" in data
        assert "watermark_types" in data

    def test_embed_missing_file(self, client):
        """测试缺失文件时的错误处理"""
        response = client.post("/embed")
        assert response.status_code == 422  # FastAPI validation error

    def test_embed_unsupported_format(self, client):
        """测试不支持的文件格式"""
        buf = io.BytesIO(b"not an image")
        response = client.post(
            "/embed",
            files={"file": ("test.txt", buf, "text/plain")},
            data={"report_type": "CT", "dept": "radiology"},
        )
        assert response.status_code == 415

    def test_embed_success_strong(self, client, sample_image, sample_metadata):
        """测试强水印嵌入"""
        # 确保使用 strong 策略
        sample_image.seek(0)
        response = client.post(
            "/embed",
            files={"file": ("test.png", sample_image, "image/png")},
            data={
                "report_type": "CT",
                "dept": "radiology",
                "ai_service_id": "ct_lung_ai_v1",
                "model_version": "v1.0.0",
                "strategy_override": "strong",
            },
        )
        assert response.status_code == 200
        assert response.headers.get("X-Watermark-Type") == "strong"

    def test_embed_success_weak(self, client, sample_image, sample_metadata):
        """测试弱水印嵌入"""
        sample_image.seek(0)
        response = client.post(
            "/embed",
            files={"file": ("test.png", sample_image, "image/png")},
            data={
                "report_type": "CT",
                "dept": "radiology",
                "ai_service_id": "ct_lung_ai_v1",
                "model_version": "v1.0.0",
                "strategy_override": "weak",
            },
        )
        assert response.status_code == 200
        assert response.headers.get("X-Watermark-Type") == "weak"

    def test_embed_success_explicit(self, client, sample_image, sample_metadata):
        """测试显式标注嵌入"""
        sample_image.seek(0)
        response = client.post(
            "/embed",
            files={"file": ("test.png", sample_image, "image/png")},
            data={
                "report_type": "CT",
                "dept": "radiology",
                "ai_service_id": "ct_lung_ai_v1",
                "model_version": "v1.0.0",
                "strategy_override": "explicit",
            },
        )
        assert response.status_code == 200
        assert response.headers.get("X-Watermark-Type") == "explicit"

    def test_embed_auto_strategy(self, client, sample_image, sample_metadata):
        """测试自动策略选择（无 override）"""
        sample_image.seek(0)
        response = client.post(
            "/embed",
            files={"file": ("test.png", sample_image, "image/png")},
            data=sample_metadata,
        )
        # 应根据规则引擎返回策略（默认 weak）
        assert response.status_code == 200
        assert response.headers.get("X-Watermark-Type") in ("strong", "weak", "explicit")

    def test_embed_jpeg_file(self, client, sample_metadata):
        """测试 JPEG 文件嵌入"""
        img = Image.new('RGB', (256, 256), color='blue')
        buf = io.BytesIO()
        img.save(buf, format='JPEG')
        buf.seek(0)

        response = client.post(
            "/embed",
            files={"file": ("test.jpg", buf, "image/jpeg")},
            data=sample_metadata,
        )
        assert response.status_code == 200


class TestDetectAPI:
    """POST /detect 端点测试"""

    def test_detect_health(self, client):
        """测试检测健康检查"""
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    def test_detect_ready(self, client):
        """测试检测就绪检查"""
        response = client.get("/ready")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ready"

    def test_detect_no_file(self, client):
        """测试缺失文件"""
        response = client.post("/detect")
        assert response.status_code == 422

    def test_detect_no_watermark(self, client, sample_image):
        """测试无水印图像检测"""
        sample_image.seek(0)
        response = client.post(
            "/detect",
            files={"file": ("test.png", sample_image, "image/png")},
        )
        assert response.status_code == 200
        data = response.json()
        assert "watermark_type" in data
        assert data["watermark_type"] in ("strong", "weak", "explicit", "none")

    def test_detect_unsupported_format(self, client):
        """测试不支持格式"""
        buf = io.BytesIO(b"not image")
        response = client.post(
            "/detect",
            files={"file": ("test.txt", buf, "text/plain")},
        )
        assert response.status_code == 415


if __name__ == "__main__":
    pytest.main([__file__, "-v"])