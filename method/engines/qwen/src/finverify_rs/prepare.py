"""Prepare or verify the FinDVer reports and precomputed Qwen index."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

UPSTREAM = "https://raw.githubusercontent.com/yilunzhao/FinDVer/e8bb237def4ce555a606a45edba22666e31df248/"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prepare(data, source=None, download=False, vectors=False):
    data = Path(data)
    manifest = json.loads((data / "manifest.json").read_text())
    source = Path(source) if source else None

    def materialize(relative, expected):
        target = data / relative
        if not target.exists():
            if source:
                candidates = [source / relative, source / "data" / relative]
                if relative.startswith("reports/"):
                    candidates += [source / "financial_reports" / target.name,
                                   source / "data_snapshot/first/financial_reports" / target.name]
                else:
                    candidates += [source / "runtime_data/retrieval/qwen3-8b-v1" / target.name,
                                   source / "data_snapshot/first/runtime_data/retrieval/qwen3-8b-v1" / target.name]
                origin = next((p for p in candidates if p.is_file()), None)
                if origin:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(origin, target)
            elif download and relative.startswith("reports/"):
                with urlopen(UPSTREAM + "financial_reports/" + target.name, timeout=120) as response:
                    raw = response.read()
                if hashlib.sha256(raw).hexdigest() != expected:
                    raise ValueError("download_hash_mismatch:" + relative)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
        if not target.is_file() or sha(target) != expected:
            raise ValueError("missing_or_mismatched_asset:" + relative)

    def report(entry):
        materialize("reports/" + entry["report"], entry["sha256"])
        if vectors:
            dense = entry["parent_dense"]
            materialize("vectors/" + Path(dense["metadata_path"]).name, dense["metadata_file_sha256"])
            materialize("vectors/" + dense["vector_reference"]["file"], dense["vector_reference"]["sha256"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(report, manifest["reports"]))
    return {"reports": len(manifest["reports"]), "vectors_verified": vectors}


def build_vectors(data, revision, device="cuda", batch_size=4):
    """Create a local Qwen index without overwriting the historical manifest."""
    import numpy as np
    from sentence_transformers import SentenceTransformer
    from .core.data import canonical, digest
    data = Path(data)
    vectors = data / "vectors"
    if vectors.exists() and any(vectors.iterdir()):
        raise ValueError("vector_build_requires_an_empty_vectors_directory")
    prepare(data)
    manifest = json.loads((data / "manifest.json").read_text())
    model = "Qwen/Qwen3-Embedding-8B"
    encoder = SentenceTransformer(model, revision=revision, device=device)
    vectors.mkdir(exist_ok=True)
    for entry in manifest["reports"]:
        report = json.loads((data / entry["path"]).read_text())
        rows = [row for row in report["context"] if row["context"].strip()]
        ids, texts = [r["id"] for r in rows], [r["context"] for r in rows]
        matrix = np.asarray(encoder.encode(texts, batch_size=batch_size, normalize_embeddings=False,
                            convert_to_numpy=True, show_progress_bar=True), dtype="<f4")
        if matrix.shape != (len(ids), 4096) or not np.isfinite(matrix).all():
            raise ValueError("invalid_vector_shape")
        stem = Path(entry["report"]).stem
        vector_file = stem + ".dense.f32"
        raw = matrix.tobytes()
        (vectors / vector_file).write_bytes(raw)
        metadata = {"metadata": {"dimension":4096,"encoder":model,"model":model,
                    "model_version":revision,"encoder_version":revision,"index_version":"local-f32-1",
                    "contexts_sha256":digest(canonical(texts))},
                    "vectors":{"context_ids":ids,"dtype":"float32-le","file":vector_file,"sha256":digest(raw)}}
        path = vectors / (stem + ".dense.json")
        path.write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
        entry["parent_dense"] = {"metadata_path":"vectors/"+path.name,"metadata_file_sha256":sha(path),
            "context_ids_sha256":digest(canonical(ids)),"metadata":metadata["metadata"],
            "vector_reference":{k:v for k,v in metadata["vectors"].items() if k != "context_ids"}}
    (data / "manifest.local.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    return {"reports":len(manifest["reports"]),"manifest":"manifest.local.json"}
