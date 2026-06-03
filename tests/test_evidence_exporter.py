"""
测试举证包 JSON 导出器
"""
import json
import tempfile
from pathlib import Path
from datetime import datetime, timedelta
import pytest

from src.evidence_packer import EvidencePacker, EvidencePack, TimestampChain, TimestampNode
from src.evidence_exporter import (
    JSONExporter,
    export_evidence_pack_to_json,
    load_evidence_pack_from_json,
    EvidencePackSchema,
    EvidencePackMetadata,
    ChainAttachment,
    encode_image_to_base64,
)


class TestEvidencePackMetadata:
    """测试元数据模型"""

    def test_to_dict(self):
        metadata = EvidencePackMetadata(
            pack_id="evp_test123",
            dept="放射科",
            start_time="2024-01-01T00:00:00",
            end_time="2024-01-31T23:59:59",
            generated_at="2024-02-01T10:00:00",
            generated_by="test_user",
            total_records=100,
            total_chains=10,
        )
        result = metadata.to_dict()

        assert result["pack_id"] == "evp_test123"
        assert result["dept"] == "放射科"
        assert result["total_records"] == 100
        assert result["version"] == "1.0"

    def test_from_dict(self):
        data = {
            "pack_id": "evp_test456",
            "dept": "心内科",
            "start_time": "2024-03-01T00:00:00",
            "end_time": "2024-03-31T23:59:59",
            "generated_at": "2024-04-01T08:00:00",
            "generated_by": "admin",
            "total_records": 50,
            "total_chains": 5,
            "version": "1.0",
        }
        metadata = EvidencePackMetadata.from_dict(data)

        assert metadata.pack_id == "evp_test456"
        assert metadata.dept == "心内科"
        assert metadata.total_records == 50


class TestChainAttachment:
    """测试链附件模型"""

    def test_to_dict(self):
        attachment = ChainAttachment(
            chain_id="chn_abc123",
            report_id="RPT_001",
            filename="report_sample.png",
            content_type="image/png",
            base64_data="iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
            file_size=1024,
            checksum="abc123def456",
        )
        result = attachment.to_dict()

        assert result["chain_id"] == "chn_abc123"
        assert result["filename"] == "report_sample.png"
        assert result["file_size"] == 1024

    def test_from_dict(self):
        data = {
            "chain_id": "chn_xyz789",
            "report_id": "RPT_002",
            "filename": "scan.jpg",
            "content_type": "image/jpeg",
            "base64_data": "fake_base64_data",
            "file_size": 2048,
            "checksum": "checksum123",
        }
        attachment = ChainAttachment.from_dict(data)

        assert attachment.chain_id == "chn_xyz789"
        assert attachment.content_type == "image/jpeg"


class TestJSONExporter:
    """测试 JSON 导出器"""

    @pytest.fixture
    def sample_evidence_pack(self) -> EvidencePack:
        """创建示例举证包"""
        # 创建时间戳链
        chain1 = TimestampChain(
            chain_id="chn_001",
            report_id="RPT_20240115_001",
            nodes=[
                TimestampNode(
                    timestamp="2024-01-15T08:30:00",
                    event_type="EMBED",
                    report_id="RPT_20240115_001",
                    report_type="CT检查",
                    dept="放射科",
                    ai_service_id="ai_ct_v1",
                    action="水印嵌入成功",
                    result="strong_watermark",
                    user_id="user_001",
                    rule_id="rule_ct_strong",
                    watermark_type="strong",
                ),
                TimestampNode(
                    timestamp="2024-01-15T09:15:00",
                    event_type="CONFIRM",
                    report_id="RPT_20240115_001",
                    report_type="CT检查",
                    dept="放射科",
                    action="医生确认AI报告",
                    result="confirmed",
                    user_id="dr_001",
                ),
            ],
        )
        chain1.sign("test-secret-key")

        chain2 = TimestampChain(
            chain_id="chn_002",
            report_id="RPT_20240115_002",
            nodes=[
                TimestampNode(
                    timestamp="2024-01-15T10:00:00",
                    event_type="EMBED",
                    report_id="RPT_20240115_002",
                    report_type="超声检查",
                    dept="超声科",
                    ai_service_id="ai_us_v1",
                    action="水印嵌入成功",
                    result="weak_watermark",
                    watermark_type="weak",
                ),
            ],
        )

        pack = EvidencePack(
            pack_id="evp_test001",
            dept="放射科",
            start_time="2024-01-15T00:00:00",
            end_time="2024-01-15T23:59:59",
            chains=[chain1, chain2],
            metadata={
                "total_records": 3,
                "total_chains": 2,
            },
            generated_at="2024-01-16T00:00:00",
            generated_by="test_system",
        )

        return pack

    def test_export_to_dict(self, sample_evidence_pack):
        """测试导出为字典"""
        exporter = JSONExporter(sample_evidence_pack)
        result = exporter.export_to_dict()

        assert "metadata" in result
        assert "chains" in result
        assert "export_info" in result

        metadata = result["metadata"]
        assert metadata["pack_id"] == "evp_test001"
        assert metadata["dept"] == "放射科"
        assert metadata["total_chains"] == 2

        chains = result["chains"]
        assert len(chains) == 2
        assert chains[0]["chain_id"] == "chn_001"

    def test_export_to_file(self, sample_evidence_pack):
        """测试导出为 JSON 文件"""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "evidence.json"

            exporter = JSONExporter(sample_evidence_pack)
            result_path = exporter.export_to_file(output_path)

            assert result_path.exists()

            with open(result_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            assert data["metadata"]["pack_id"] == "evp_test001"
            assert len(data["chains"]) == 2

    def test_export_streaming(self, sample_evidence_pack):
        """测试流式导出"""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "evidence_streaming.json"

            exporter = JSONExporter(sample_evidence_pack)
            result_path = exporter.export_streaming(output_path)

            assert result_path.exists()

            with open(result_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            assert data["metadata"]["pack_id"] == "evp_test001"
            assert "chains" in data
            assert "export_info" in data

    def test_include_attachments_with_empty_dir(self, sample_evidence_pack):
        """测试包含附件（空目录）"""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "evidence_with_attachments.json"
            attachment_dir = Path(tmpdir) / "attachments"

            exporter = JSONExporter(sample_evidence_pack)
            result = exporter.export_to_dict(
                include_attachments=True,
                attachment_dir=attachment_dir,
            )

            assert result["attachments"] == []


class TestEvidencePackSchema:
    """测试完整 Schema"""

    def test_full_roundtrip(self):
        """测试完整的导出-导入往返"""
        # 创建举证包
        chain = TimestampChain(
            chain_id="chn_test_roundtrip",
            report_id="RPT_TEST_001",
            nodes=[
                TimestampNode(
                    timestamp="2024-06-01T10:00:00",
                    event_type="EMBED",
                    report_id="RPT_TEST_001",
                    action="水印嵌入",
                    result="success",
                    watermark_type="strong",
                ),
            ],
        )
        chain.sign("secret123")

        pack = EvidencePack(
            pack_id="evp_roundtrip_test",
            dept="测试科室",
            start_time="2024-06-01T00:00:00",
            end_time="2024-06-01T23:59:59",
            chains=[chain],
            metadata={"total_records": 1, "total_chains": 1},
            generated_at="2024-06-02T00:00:00",
            generated_by="roundtrip_test",
        )

        # 导出为 JSON 文件
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "roundtrip.json"

            exporter = JSONExporter(pack)
            exporter.export_to_file(json_path)

            # 从 JSON 加载
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            schema = EvidencePackSchema.from_dict(data)

            assert schema.metadata.pack_id == "evp_roundtrip_test"
            assert len(schema.chains) == 1
            assert schema.chains[0]["chain_id"] == "chn_test_roundtrip"


class TestEncodeImageToBase64:
    """测试图像 base64 编码"""

    def test_encode_nonexistent_file(self):
        """测试编码不存在的文件"""
        with pytest.raises(FileNotFoundError):
            encode_image_to_base64(Path("/nonexistent/image.png"))


class TestExportEvidencePackToJson:
    """测试便捷导出函数"""

    def test_export_evidence_pack_to_json(self):
        """测试便捷导出函数"""
        chain = TimestampChain(
            chain_id="chn_func_test",
            report_id=None,
            nodes=[],
        )

        pack = EvidencePack(
            pack_id="evp_func_test",
            dept="功能测试科",
            start_time="2024-01-01T00:00:00",
            end_time="2024-01-01T23:59:59",
            chains=[chain],
            metadata={"total_records": 0, "total_chains": 1},
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "export_test.json"

            result_path = export_evidence_pack_to_json(
                pack=pack,
                output_path=output_path,
                streaming=False,
            )

            assert result_path.exists()

            with open(result_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            assert data["metadata"]["pack_id"] == "evp_func_test"

    def test_load_evidence_pack_from_json(self):
        """测试从 JSON 加载举证包"""
        chain = TimestampChain(
            chain_id="chn_load_test",
            report_id="RPT_LOAD_001",
            nodes=[
                TimestampNode(
                    timestamp="2024-06-03T12:00:00",
                    event_type="DETECT",
                    report_id="RPT_LOAD_001",
                    action="水印检测",
                    result="detected",
                ),
            ],
        )

        original_pack = EvidencePack(
            pack_id="evp_load_test",
            dept="加载测试科",
            start_time="2024-06-03T00:00:00",
            end_time="2024-06-03T23:59:59",
            chains=[chain],
            metadata={"total_records": 1, "total_chains": 1},
            generated_at="2024-06-03T23:00:00",
            generated_by="loader_test",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "load_test.json"

            exporter = JSONExporter(original_pack)
            exporter.export_to_file(json_path)

            loaded_pack = load_evidence_pack_from_json(json_path)

            assert loaded_pack.pack_id == "evp_load_test"
            assert loaded_pack.dept == "加载测试科"
            assert len(loaded_pack.chains) == 1
            assert loaded_pack.chains[0].chain_id == "chn_load_test"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])