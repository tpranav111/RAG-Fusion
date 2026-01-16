import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List

from rag_fusion.utils import safe_mkdir

logger = logging.getLogger(__name__)
logger.debug("Loaded module rag_fusion.data")


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str
    metadata: dict


def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    logger.debug("Chunking text length=%d chunk_size=%d overlap=%d", len(text), chunk_size, overlap)
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def load_documents(data_dir: Path, chunk_size: int, overlap: int) -> List[Document]:
    data_dir = data_dir.resolve()
    if not data_dir.exists():
        logger.info("Data directory missing: %s", data_dir)
        return []

    documents: List[Document] = []
    for path in sorted(data_dir.glob("**/*.txt")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        logger.info("Loaded source file: %s", path)
        for i, chunk in enumerate(chunk_text(text, chunk_size, overlap)):
            doc_id = f"{path.stem}_chunk_{i}"
            documents.append(Document(doc_id=doc_id, text=chunk, metadata={"source": str(path)}))
    logger.info("Prepared %d document chunks", len(documents))
    return documents


def write_synthetic_documents(data_dir: Path) -> List[Document]:
    safe_mkdir(data_dir)
    logger.info("Writing synthetic documents to %s", data_dir)
    samples = {
        "climate.txt": "Climate change is accelerating due to rising greenhouse gas emissions. This affects sea levels, weather patterns, and ecosystems. Governments and industries are developing mitigation strategies, including renewable energy adoption and carbon capture technologies. Adaptation efforts focus on resilient infrastructure and community preparedness.",
        "health.txt": "Public health is increasingly influenced by environmental change. Heat waves, vector-borne diseases, and air quality degradation have measurable impacts on population health. Preventative strategies include early warning systems, improved healthcare access, and data-driven monitoring of outbreaks.",
        "policy.txt": "Climate policy blends economics, regulation, and international cooperation. Carbon pricing, emissions trading systems, and clean energy incentives are common tools. Political feasibility, equity, and enforcement mechanisms shape the effectiveness of these policies.",
        "energy.txt": "Energy system transitions involve large-scale infrastructure changes. Grid modernization, storage technologies, and demand-side management enable higher renewable penetration. The pace of change depends on investment, regulation, and technology readiness.",
        "agriculture.txt": "Agriculture is sensitive to climate variability. Crop yields depend on temperature, precipitation, and soil conditions. Resilient practices include drought-tolerant crops, precision irrigation, and regenerative soil management.",
    }

    documents: List[Document] = []
    for filename, text in samples.items():
        path = data_dir / filename
        path.write_text(text, encoding="utf-8")
        documents.append(Document(doc_id=path.stem, text=text, metadata={"source": str(path)}))
        logger.debug("Wrote synthetic doc: %s", path)

    logger.info("Wrote %d synthetic documents", len(documents))
    return documents
