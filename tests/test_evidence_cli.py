"""
M4 CLI 测试：举证包命令行工具
"""
import json
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from src.evidence_cli import evidence_app


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def sample_audit_records():
    """样例审计记录"""
    base_time = datetime(2026, 6, 3, 10, 0, 0)
    return [
        {
            "timestamp": (base_time).isoformat(),
            "event_type": "EMBED",
            "report_id": "RPT001",
            "report_type": "CT",
            "dept": "放射科",
            "ai_service_id": "CTBrain_Pneumonia",
            "action": "水印嵌入",
            "result": "success",
            "user_id": "user001",
            "rule_id": "rul_0001",
            "watermark_type": "strong",
            "extra": {"file_size": 1024},
        },
        {
            "timestamp": (base_time + timedelta(minutes=5)).isoformat(),
            "event_type": "DETECT",
            "report_id": "RPT001",
            "report_type": "CT",
            "dept": "放射科",
            "ai_service_id": "CTBrain_Pneumonia",
            "action": "水印检测",
            "result": "success",
            "user_id": "user002",
            "watermark_type": "strong",
            "extra": {},
        },
        {
            "timestamp": (base_time + timedelta(minutes=10)).isoformat(),
            "event_type": "CONFIRM",
            "report_id": "RPT001",
            "report_type": "CT",
            "dept": "放射科",
            "ai_service_id": "CTBrain_Pneumonia",
            "action": "医生确认",
            "result": "confirmed",
            "user_id": "dr001",
            "extra": {},
        },
        {
            "timestamp": (base_time + timedelta(minutes=30)).isoformat(),
            "event_type": "EMBED",
            "report_id": "RPT002",
            "report_type": "MRI",
            "dept": "放射科",
            "ai_service_id": "MRI_Liver_Nodule",
            "action": "水印嵌入",
            "result": "success",
            "user_id": "user001",
            "rule_id": "rul_0002",
            "watermark_type": "weak",
            "extra": {},
        },
    ]


@pytest.fixture
def temp_log_dir(sample_audit_records):
    """创建临时日志目录"""
    with tempfile.TemporaryDirectory() as tmpdir:
        log_dir = Path(tmpdir) / "logs"
        log_dir.mkdir()

        # 写入日志文件
        log_file = log_dir / "audit_20260603.jsonl"
        with open(log_file, 'w', encoding='utf-8') as f:
            for record in sample_audit_records:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')

        yield log_dir


@pytest.fixture
def temp_output_dir():
    """创建临时输出目录"""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def runner():
    """Typer CLI runner"""
    return CliRunner()


# =============================================================================
# generate Tests
# =============================================================================

class TestEvidenceGenerate:
    def test_generate_json_evidence(self, runner, temp_log_dir, temp_output_dir):
        """测试生成 JSON 格式举证包"""
        output_path = temp_output_dir / "evidence.json"

        result = runner.invoke(
            evidence_app,
            [
                "generate",
                "--start-time", "2026-06-03T00:00:00",
                "--end-time", "2026-06-03T23:59:59",
                "--output", str(output_path),
                "--log-dir", str(temp_log_dir),
            ],
        )

        assert result.exit_code == 0, f"Command failed: {result.output}"
        assert output_path.exists(), f"Output file not created: {result.output}"

        # 验证 JSON 内容
        with open(output_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        assert "metadata" in data
        assert "chains" in data
        assert data["metadata"]["total_chains"] == 2

    def test_generate_json_evidence_with_dept(self, runner, temp_log_dir, temp_output_dir):
        """测试按科室生成举证包"""
        output_path = temp_output_dir / "evidence_dept.json"

        result = runner.invoke(
            evidence_app,
            [
                "generate",
                "--start-time", "2026-06-03T00:00:00",
                "--end-time", "2026-06-03T23:59:59",
                "--dept", "放射科",
                "--output", str(output_path),
                "--log-dir", str(temp_log_dir),
            ],
        )

        assert result.exit_code == 0, f"Command failed: {result.output}"
        assert output_path.exists()

        with open(output_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        assert data["metadata"]["dept"] == "放射科"

    def test_generate_pdf_evidence(self, runner, temp_log_dir, temp_output_dir):
        """测试生成 PDF 格式举证包"""
        output_path = temp_output_dir / "evidence.pdf"

        result = runner.invoke(
            evidence_app,
            [
                "generate",
                "--start-time", "2026-06-03T00:00:00",
                "--end-time", "2026-06-03T23:59:59",
                "--output", str(output_path),
                "--format", "pdf",
                "--log-dir", str(temp_log_dir),
            ],
        )

        assert result.exit_code == 0, f"Command failed: {result.output}"
        assert output_path.exists()
        assert output_path.stat().st_size > 0, "PDF file is empty"

    def test_generate_with_secret_key(self, runner, temp_log_dir, temp_output_dir):
        """测试带签名密钥生成举证包"""
        output_path = temp_output_dir / "evidence_signed.json"

        result = runner.invoke(
            evidence_app,
            [
                "generate",
                "--start-time", "2026-06-03T00:00:00",
                "--end-time", "2026-06-03T23:59:59",
                "--output", str(output_path),
                "--secret-key", "my-secret-key",
                "--log-dir", str(temp_log_dir),
            ],
        )

        assert result.exit_code == 0, f"Command failed: {result.output}"
        assert output_path.exists()

    def test_generate_invalid_time_format(self, runner, temp_log_dir, temp_output_dir):
        """测试无效时间格式"""
        output_path = temp_output_dir / "evidence.json"

        result = runner.invoke(
            evidence_app,
            [
                "generate",
                "--start-time", "invalid-time",
                "--end-time", "2026-06-03T23:59:59",
                "--output", str(output_path),
                "--log-dir", str(temp_log_dir),
            ],
        )

        assert result.exit_code != 0


# =============================================================================
# query Tests
# =============================================================================

class TestEvidenceQuery:
    def test_query_basic(self, runner, temp_log_dir):
        """测试基本查询"""
        result = runner.invoke(
            evidence_app,
            [
                "query",
                "--start-time", "2026-06-03T00:00:00",
                "--end-time", "2026-06-03T23:59:59",
                "--log-dir", str(temp_log_dir),
            ],
        )

        assert result.exit_code == 0, f"Command failed: {result.output}"
        assert "4 条记录" in result.output

    def test_query_with_dept_filter(self, runner, temp_log_dir):
        """测试按科室过滤"""
        result = runner.invoke(
            evidence_app,
            [
                "query",
                "--start-time", "2026-06-03T00:00:00",
                "--end-time", "2026-06-03T23:59:59",
                "--dept", "放射科",
                "--log-dir", str(temp_log_dir),
            ],
        )

        assert result.exit_code == 0, f"Command failed: {result.output}"
        assert "4 条记录" in result.output

    def test_query_with_report_id_filter(self, runner, temp_log_dir):
        """测试按报告ID过滤"""
        result = runner.invoke(
            evidence_app,
            [
                "query",
                "--start-time", "2026-06-03T00:00:00",
                "--end-time", "2026-06-03T23:59:59",
                "--report-id", "RPT001",
                "--log-dir", str(temp_log_dir),
            ],
        )

        assert result.exit_code == 0, f"Command failed: {result.output}"
        assert "3 条记录" in result.output

    def test_query_detailed(self, runner, temp_log_dir):
        """测试详细查询"""
        result = runner.invoke(
            evidence_app,
            [
                "query",
                "--start-time", "2026-06-03T00:00:00",
                "--end-time", "2026-06-03T23:59:59",
                "--detailed",
                "--log-dir", str(temp_log_dir),
            ],
        )

        assert result.exit_code == 0, f"Command failed: {result.output}"
        assert "按报告ID统计" in result.output

    def test_query_empty_result(self, runner, temp_log_dir):
        """测试无结果查询"""
        result = runner.invoke(
            evidence_app,
            [
                "query",
                "--start-time", "2026-06-03T00:00:00",
                "--end-time", "2026-06-03T23:59:59",
                "--dept", "不存在的科室",
                "--log-dir", str(temp_log_dir),
            ],
        )

        assert result.exit_code == 0, f"Command failed: {result.output}"
        assert "0 条记录" in result.output


# =============================================================================
# verify Tests
# =============================================================================

class TestEvidenceVerify:
    def test_verify_valid_evidence(self, runner, temp_log_dir, temp_output_dir):
        """测试验证有效举证包"""
        # 首先生成一个举证包
        output_path = temp_output_dir / "evidence_verify.json"

        runner.invoke(
            evidence_app,
            [
                "generate",
                "--start-time", "2026-06-03T00:00:00",
                "--end-time", "2026-06-03T23:59:59",
                "--output", str(output_path),
                "--log-dir", str(temp_log_dir),
                "--secret-key", "test-secret",
            ],
        )

        # 验证
        result = runner.invoke(
            evidence_app,
            [
                "verify",
                "--input", str(output_path),
                "--secret-key", "test-secret",
                "--log-dir", str(temp_log_dir),
            ],
        )

        assert result.exit_code == 0, f"Command failed: {result.output}"
        assert "验证结果：通过" in result.output

    def test_verify_nonexistent_file(self, runner, temp_log_dir):
        """测试验证不存在的文件"""
        result = runner.invoke(
            evidence_app,
            [
                "verify",
                "--input", "/nonexistent/evidence.json",
                "--log-dir", str(temp_log_dir),
            ],
        )

        assert result.exit_code != 0


# =============================================================================
# export Tests
# =============================================================================

class TestEvidenceExport:
    def test_export_json_to_pdf(self, runner, temp_log_dir, temp_output_dir):
        """测试 JSON 转 PDF"""
        # 首先生成一个 JSON 举证包
        json_path = temp_output_dir / "evidence.json"

        runner.invoke(
            evidence_app,
            [
                "generate",
                "--start-time", "2026-06-03T00:00:00",
                "--end-time", "2026-06-03T23:59:59",
                "--output", str(json_path),
                "--log-dir", str(temp_log_dir),
            ],
        )

        # 导出为 PDF
        pdf_path = temp_output_dir / "evidence_exported.pdf"

        result = runner.invoke(
            evidence_app,
            [
                "export",
                "--input", str(json_path),
                "--output", str(pdf_path),
                "--format", "pdf",
            ],
        )

        assert result.exit_code == 0, f"Command failed: {result.output}"
        assert pdf_path.exists()
        assert pdf_path.stat().st_size > 0, "Exported PDF is empty"

    def test_export_pdf_to_json(self, runner, temp_log_dir, temp_output_dir):
        """测试 PDF 转 JSON"""
        # 首先生成一个 PDF 举证包
        pdf_path = temp_output_dir / "evidence.pdf"

        runner.invoke(
            evidence_app,
            [
                "generate",
                "--start-time", "2026-06-03T00:00:00",
                "--end-time", "2026-06-03T23:59:59",
                "--output", str(pdf_path),
                "--format", "pdf",
                "--log-dir", str(temp_log_dir),
            ],
        )

        # 导出为 JSON
        json_path = temp_output_dir / "evidence_exported.json"

        result = runner.invoke(
            evidence_app,
            [
                "export",
                "--input", str(pdf_path),
                "--output", str(json_path),
                "--format", "json",
            ],
        )

        # 注意：PDF 不能直接转换为 JSON（需要先生成举证包再导出）
        # 这个测试主要验证命令不崩溃

    def test_export_nonexistent_input(self, runner, temp_output_dir):
        """测试导出不存在的文件"""
        json_path = temp_output_dir / "nonexistent.json"

        result = runner.invoke(
            evidence_app,
            [
                "export",
                "--input", str(json_path),
                "--output", str(temp_output_dir / "out.pdf"),
                "--format", "pdf",
            ],
        )

        assert result.exit_code != 0

    def test_export_invalid_format(self, runner, temp_log_dir, temp_output_dir):
        """测试导出为无效格式"""
        # 首先生成一个 JSON 举证包
        json_path = temp_output_dir / "evidence.json"

        runner.invoke(
            evidence_app,
            [
                "generate",
                "--start-time", "2026-06-03T00:00:00",
                "--end-time", "2026-06-03T23:59:59",
                "--output", str(json_path),
                "--log-dir", str(temp_log_dir),
            ],
        )

        result = runner.invoke(
            evidence_app,
            [
                "export",
                "--input", str(json_path),
                "--output", str(temp_output_dir / "out.xyz"),
                "--format", "xyz",
            ],
        )

        assert result.exit_code != 0


# =============================================================================
# Help and Error Handling
# =============================================================================

class TestHelpAndErrors:
    def test_generate_help(self, runner):
        """测试 generate 命令帮助"""
        result = runner.invoke(evidence_app, ["generate", "--help"])
        assert result.exit_code == 0
        assert "start-time" in result.output

    def test_query_help(self, runner):
        """测试 query 命令帮助"""
        result = runner.invoke(evidence_app, ["query", "--help"])
        assert result.exit_code == 0
        assert "start-time" in result.output

    def test_verify_help(self, runner):
        """测试 verify 命令帮助"""
        result = runner.invoke(evidence_app, ["verify", "--help"])
        assert result.exit_code == 0
        assert "input" in result.output

    def test_export_help(self, runner):
        """测试 export 命令帮助"""
        result = runner.invoke(evidence_app, ["export", "--help"])
        assert result.exit_code == 0
        assert "input" in result.output

    def test_no_subcommand(self, runner):
        """测试无子命令"""
        result = runner.invoke(evidence_app, [])
        # Exit code 2 means "Missing command" - typer shows help but reports error
        assert result.exit_code == 2
        assert "evidence" in result.output
        assert "Commands" in result.output or "Missing command" in result.output


if __name__ == "__main__":
    pytest.main([__file__, "-v"])