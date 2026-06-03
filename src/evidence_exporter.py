"""
M4 举证包 JSON 导出器
将举证包内容导出为结构化 JSON，供 HIS 系统集成或后续数据分析。
"""
from __future__ import annotations

import base64
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Iterator

from .evidence_packer import EvidencePack, TimestampChain, TimestampNode

logger = logging.getLogger(__name__)


# =============================================================================
# EvidencePack Schema (Pydantic-style, pure Python dataclasses for compatibility)
# =============================================================================

@dataclass
class EvidencePackMetadata:
    """举证包元数据"""
    pack_id: str
    dept: str
    start_time: str
    end_time: str
    generated_at: str
    generated_by: str
    total_records: int
    total_chains: int
    version: str = "1.0"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pack_id": self.pack_id,
            "dept": self.dept,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "generated_at": self.generated_at,
            "generated_by": self.generated_by,
            "total_records": self.total_records,
            "total_chains": self.total_chains,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvidencePackMetadata":
        return cls(
            pack_id=data.get("pack_id", ""),
            dept=data.get("dept", ""),
            start_time=data.get("start_time", ""),
            end_time=data.get("end_time", ""),
            generated_at=data.get("generated_at", ""),
            generated_by=data.get("generated_by", "system"),
            total_records=data.get("total_records", 0),
            total_chains=data.get("total_chains", 0),
            version=data.get("version", "1.0"),
        )


@dataclass
class ChainAttachment:
    """链附件：原始报告截图（base64 编码）"""
    chain_id: str
    report_id: Optional[str]
    filename: Optional[str] = None
    content_type: str = "image/png"
    base64_data: Optional[str] = None
    file_size: Optional[int] = None
    checksum: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chain_id": self.chain_id,
            "report_id": self.report_id,
            "filename": self.filename,
            "content_type": self.content_type,
            "base64_data": self.base64_data,
            "file_size": self.file_size,
            "checksum": self.checksum,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChainAttachment":
        return cls(
            chain_id=data.get("chain_id", ""),
            report_id=data.get("report_id"),
            filename=data.get("filename"),
            content_type=data.get("content_type", "image/png"),
            base64_data=data.get("base64_data"),
            file_size=data.get("file_size"),
            checksum=data.get("checksum"),
        )


@dataclass
class EvidencePackSchema:
    """完整的举证包 JSON Schema"""
    metadata: EvidencePackMetadata
    chains: List[Dict[str, Any]]
    attachments: List[ChainAttachment] = field(default_factory=list)
    export_info: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "metadata": self.metadata.to_dict(),
            "chains": self.chains,
            "export_info": self.export_info,
        }
        if self.attachments:
            result["attachments"] = [a.to_dict() for a in self.attachments]
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvidencePackSchema":
        metadata = EvidencePackMetadata.from_dict(data.get("metadata", {}))
        chains = data.get("chains", [])
        attachments = [
            ChainAttachment.from_dict(a)
            for a in data.get("attachments", [])
        ]
        export_info = data.get("export_info", {})
        return cls(
            metadata=metadata,
            chains=chains,
            attachments=attachments,
            export_info=export_info,
        )


# =============================================================================
# Image Encoder Helper
# =============================================================================

def encode_image_to_base64(image_path: Path) -> tuple[str, int, str]:
    """
    将图像文件编码为 base64 字符串

    Returns:
        (base64_string, file_size, checksum_md5)
    """
    with open(image_path, 'rb') as f:
        raw_data = f.read()

    import hashlib
    checksum = hashlib.md5(raw_data).hexdigest()
    b64_data = base64.b64encode(raw_data).decode('utf-8')

    return b64_data, len(raw_data), checksum


# =============================================================================
# JSON Exporter
# =============================================================================

class JSONExporter:
    """
    举证包 JSON 导出器
    支持文件级导出和流式导出两种模式
    """

    def __init__(self, evidence_pack: EvidencePack):
        self.pack = evidence_pack

    def export_to_dict(
        self,
        include_attachments: bool = False,
        attachment_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """
        将举证包导出为字典（内存模式，适合中小型举证包）

        Args:
            include_attachments: 是否包含附件（base64 编码）
            attachment_dir: 附件目录路径（若包含附件）

        Returns:
            完整的举证包 JSON 字典
        """
        # 构建元数据
        metadata = EvidencePackMetadata(
            pack_id=self.pack.pack_id,
            dept=self.pack.dept,
            start_time=self.pack.start_time,
            end_time=self.pack.end_time,
            generated_at=self.pack.generated_at,
            generated_by=self.pack.generated_by,
            total_records=self.pack.metadata.get("total_records", 0),
            total_chains=len(self.pack.chains),
        )

        # 构建时间戳链
        chains = []
        for chain in self.pack.chains:
            chain_dict = self._chain_to_dict(chain)
            chains.append(chain_dict)

        # 构建附件列表
        attachments: List[ChainAttachment] = []
        if include_attachments and attachment_dir:
            attachments = self._load_attachments(attachment_dir)

        # 构建导出信息
        export_info = {
            "exported_at": datetime.now().isoformat(),
            "exporter_version": "1.0.0",
            "include_attachments": include_attachments,
            "attachment_count": len(attachments),
        }

        schema = EvidencePackSchema(
            metadata=metadata,
            chains=chains,
            attachments=attachments,
            export_info=export_info,
        )

        result = schema.to_dict()
        # Ensure attachments key is always present
        if "attachments" not in result:
            result["attachments"] = []
        return result

    def export_to_file(
        self,
        output_path: Path,
        include_attachments: bool = False,
        attachment_dir: Optional[Path] = None,
    ) -> Path:
        """
        将举证包导出为 JSON 文件

        Args:
            output_path: 输出 JSON 文件路径
            include_attachments: 是否包含附件
            attachment_dir: 附件目录路径

        Returns:
            输出文件路径
        """
        data = self.export_to_dict(
            include_attachments=include_attachments,
            attachment_dir=attachment_dir,
        )

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        logger.info(f"举证包已导出至: {output_path}")
        return output_path

    def export_streaming(
        self,
        output_path: Path,
        include_attachments: bool = False,
        attachment_dir: Optional[Path] = None,
        chunk_size: int = 100,
    ) -> Path:
        """
        流式导出大型举证包 JSON（避免内存溢出）

        Args:
            output_path: 输出 JSON 文件路径
            include_attachments: 是否包含附件
            attachment_dir: 附件目录路径
            chunk_size: 每条链作为一个 chunk 写入

        Returns:
            输出文件路径
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 写入 JSON 开始标记
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('{\n')
            f.write('  "metadata": ')
            metadata_dict = {
                "pack_id": self.pack.pack_id,
                "dept": self.pack.dept,
                "start_time": self.pack.start_time,
                "end_time": self.pack.end_time,
                "generated_at": self.pack.generated_at,
                "generated_by": self.pack.generated_by,
                "total_records": self.pack.metadata.get("total_records", 0),
                "total_chains": len(self.pack.chains),
                "version": "1.0",
            }
            json.dump(metadata_dict, f, ensure_ascii=False, indent=2)
            f.write(',\n')
            f.write('  "chains": [\n')

        # 流式写入链
        first_chain = True
        for i, chain in enumerate(self.pack.chains):
            chain_dict = self._chain_to_dict(chain)

            with open(output_path, 'a', encoding='utf-8') as f:
                if not first_chain:
                    f.write(',\n')
                first_chain = False
                json.dump(chain_dict, f, ensure_ascii=False, indent=4)

        # 写入链结束、附件、导出信息
        with open(output_path, 'a', encoding='utf-8') as f:
            f.write('\n],\n')

            # 附件
            if include_attachments and attachment_dir:
                attachments = self._load_attachments(attachment_dir)
                f.write('  "attachments": ')
                json.dump([a.to_dict() for a in attachments], f, ensure_ascii=False, indent=4)
                f.write(',\n')
            else:
                f.write('  "attachments": [],\n')

            # 导出信息
            export_info = {
                "exported_at": datetime.now().isoformat(),
                "exporter_version": "1.0.0",
                "include_attachments": include_attachments,
                "attachment_count": len(list(attachment_dir.glob("*"))) if attachment_dir else 0,
            }
            f.write('  "export_info": ')
            json.dump(export_info, f, ensure_ascii=False, indent=4)
            f.write('\n')

            f.write('}\n')

        logger.info(f"流式导出完成: {output_path}")
        return output_path

    def _chain_to_dict(self, chain: TimestampChain) -> Dict[str, Any]:
        """将时间戳链转换为字典"""
        return {
            "chain_id": chain.chain_id,
            "report_id": chain.report_id,
            "start_time": chain.start_time,
            "end_time": chain.end_time,
            "signature": chain.signature,
            "signature_time": chain.signature_time,
            "node_count": len(chain.nodes),
            "nodes": [
                {
                    "timestamp": n.timestamp,
                    "event_type": n.event_type,
                    "report_id": n.report_id,
                    "report_type": n.report_type,
                    "dept": n.dept,
                    "ai_service_id": n.ai_service_id,
                    "action": n.action,
                    "result": n.result,
                    "user_id": n.user_id,
                    "rule_id": n.rule_id,
                    "watermark_type": n.watermark_type,
                    "extra": n.extra,
                }
                for n in chain.nodes
            ],
        }

    def _load_attachments(self, attachment_dir: Path) -> List[ChainAttachment]:
        """加载附件目录中的文件"""
        attachments: List[ChainAttachment] = []
        attachment_dir = Path(attachment_dir)

        if not attachment_dir.exists():
            logger.warning(f"附件目录不存在: {attachment_dir}")
            return attachments

        # 按链 ID 组织附件
        for chain in self.pack.chains:
            chain_id = chain.chain_id
            report_id = chain.report_id or "unknown"

            # 尝试查找对应的附件文件
            possible_patterns = [
                f"{report_id}.png",
                f"{report_id}.jpg",
                f"{chain_id}.png",
                f"{chain_id}.jpg",
            ]

            for pattern in possible_patterns:
                file_path = attachment_dir / pattern
                if file_path.exists():
                    try:
                        b64_data, file_size, checksum = encode_image_to_base64(file_path)
                        attachments.append(ChainAttachment(
                            chain_id=chain_id,
                            report_id=report_id,
                            filename=file_path.name,
                            content_type=self._guess_content_type(file_path.suffix),
                            base64_data=b64_data,
                            file_size=file_size,
                            checksum=checksum,
                        ))
                        break
                    except Exception as e:
                        logger.warning(f"加载附件失败 {file_path}: {e}")
                        continue

        return attachments

    def _guess_content_type(self, suffix: str) -> str:
        """根据文件扩展名猜测 Content-Type"""
        type_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".bmp": "image/bmp",
            ".tiff": "image/tiff",
            ".pdf": "application/pdf",
        }
        return type_map.get(suffix.lower(), "application/octet-stream")


# =============================================================================
# Convenience Functions
# =============================================================================

def export_evidence_pack_to_json(
    pack: EvidencePack,
    output_path: Path,
    streaming: bool = False,
    include_attachments: bool = False,
    attachment_dir: Optional[Path] = None,
) -> Path:
    """
    一站式将举证包导出为 JSON 文件

    Args:
        pack: 举证包
        output_path: 输出路径
        streaming: 是否使用流式导出
        include_attachments: 是否包含附件
        attachment_dir: 附件目录

    Returns:
        输出文件路径
    """
    exporter = JSONExporter(pack)

    if streaming:
        return exporter.export_streaming(
            output_path=output_path,
            include_attachments=include_attachments,
            attachment_dir=attachment_dir,
        )
    else:
        return exporter.export_to_file(
            output_path=output_path,
            include_attachments=include_attachments,
            attachment_dir=attachment_dir,
        )


def load_evidence_pack_from_json(json_path: Path) -> EvidencePack:
    """
    从 JSON 文件加载举证包

    Args:
        json_path: JSON 文件路径

    Returns:
        EvidencePack 对象
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 尝试使用 EvidencePackSchema 格式加载
    if "metadata" in data or "export_info" in data:
        schema = EvidencePackSchema.from_dict(data)
        # 将 Schema 转换为 EvidencePack 格式
        chains = [TimestampChain.from_dict(c) for c in schema.chains]
        return EvidencePack(
            pack_id=schema.metadata.pack_id,
            dept=schema.metadata.dept,
            start_time=schema.metadata.start_time,
            end_time=schema.metadata.end_time,
            generated_at=schema.metadata.generated_at,
            generated_by=schema.metadata.generated_by,
            chains=chains,
            metadata={
                "total_records": schema.metadata.total_records,
                "total_chains": schema.metadata.total_chains,
            },
        )
    else:
        # 直接使用 EvidencePack 格式加载（向后兼容）
        return EvidencePack.from_dict(data)