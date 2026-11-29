"""D-Wave QPU execution and raw telemetry exporter for Problem 09."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from dimod import BinaryQuadraticModel
from dwave.system import DWaveSampler, EmbeddingComposite, FixedEmbeddingComposite

from src.parser import CachingInstance

DEFAULT_EMBEDDINGS_DIR = Path("embeddings")
DEFAULT_QPU_RESULTS_DIR = Path("qpu-result")


def load_saved_embedding(
    instance_id: str,
    embeddings_dir: str | Path = DEFAULT_EMBEDDINGS_DIR,
    solver_name: Optional[str] = None,
) -> Optional[Dict[str, List[int]]]:
    """Load a precomputed minor embedding JSON for a given instance ID."""
    emb_dir = Path(embeddings_dir)
    if not emb_dir.exists():
        return None

    candidates: List[Path] = []
    if solver_name:
        candidates.append(emb_dir / f"{instance_id}_{solver_name}.json")
    candidates.append(emb_dir / f"{instance_id}_Advantage2_system1.json")
    candidates.extend(sorted(emb_dir.glob(f"{instance_id}_*.json")))

    for path in candidates:
        if path.is_file():
            with path.open("r", encoding="utf-8") as file_in:
                payload = json.load(file_in)
            if isinstance(payload, dict) and "embedding" in payload and isinstance(payload["embedding"], dict):
                return {str(k): [int(q) for q in v] for k, v in payload["embedding"].items()}
            if isinstance(payload, dict):
                return {str(k): [int(q) for q in v] for k, v in payload.items()}
    return None


def _extract_qpu_access_time_s(sampleset: Any) -> Optional[float]:
    """Extract QPU access time in seconds from SampleSet timing metadata."""
    timing = sampleset.info.get("timing", {})
    if "qpu_access_time" in timing:
        return float(timing["qpu_access_time"]) / 1e6
    return None


def run_instance_on_qpu(
    instance: CachingInstance,
    bqm: BinaryQuadraticModel,
    num_reads: int = 1000,
    chain_strength: Optional[float] = None,
    annealing_time: Optional[int] = None,
    embeddings_dir: str | Path = DEFAULT_EMBEDDINGS_DIR,
    solver_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute a BQM on D-Wave QPU and record raw samples, chains, and split timings."""
    sampler_kwargs: Dict[str, Any] = {}
    if solver_name:
        sampler_kwargs["solver"] = {"name": solver_name}

    base_sampler = DWaveSampler(**sampler_kwargs)
    saved_embedding = load_saved_embedding(
        instance_id=instance.id,
        embeddings_dir=embeddings_dir,
        solver_name=base_sampler.solver.name,
    )

    # Measure embedding setup time (CPU) separately from QPU access time
    t_emb_start = time.perf_counter()
    if saved_embedding is not None:
        sampler = FixedEmbeddingComposite(base_sampler, embedding=saved_embedding)
        embedding_source = "fixed_saved"
        active_embedding = saved_embedding
    else:
        sampler = EmbeddingComposite(base_sampler)
        embedding_source = "dynamic_embedding_composite"
        active_embedding = None
    embedding_time_s = time.perf_counter() - t_emb_start

    sample_kwargs: Dict[str, Any] = {"num_reads": num_reads}
    if chain_strength is not None:
        sample_kwargs["chain_strength"] = chain_strength
    if annealing_time is not None:
        sample_kwargs["annealing_time"] = annealing_time

    sampleset = sampler.sample(bqm, **sample_kwargs)

    if active_embedding is None and hasattr(sampler, "last_embedding") and sampler.last_embedding:
        active_embedding = {
            str(k): [int(q) for q in v] for k, v in sampler.last_embedding.items()
        }

    chain_lengths: Dict[str, int] = (
        {str(var): len(qubits) for var, qubits in active_embedding.items()}
        if active_embedding
        else {}
    )
    physical_qubits: List[int] = (
        sorted({int(q) for qubits in active_embedding.values() for q in qubits})
        if active_embedding
        else []
    )
    chain_len_values = list(chain_lengths.values())

    raw_samples: List[Dict[str, Any]] = []
    for datum in sampleset.data(
        ["sample", "energy", "num_occurrences", "chain_break_fraction"]
    ):
        raw_samples.append(
            {
                "sample": {str(k): int(v) for k, v in datum.sample.items()},
                "energy": float(datum.energy),
                "num_occurrences": int(datum.num_occurrences),
                "chain_break_fraction": (
                    float(datum.chain_break_fraction)
                    if datum.chain_break_fraction is not None
                    else None
                ),
            }
        )

    qpu_access_time_s = _extract_qpu_access_time_s(sampleset)

    return {
        "instance_id": instance.id,
        "block": instance.block,
        "solver_name": base_sampler.solver.name,
        "embedding_source": embedding_source,
        "num_reads": num_reads,
        "chain_strength": chain_strength,
        "annealing_time": annealing_time,
        "embedding_time_s": embedding_time_s,
        "qpu_access_time_s": qpu_access_time_s,
        "timing": sampleset.info.get("timing", {}),
        "num_physical_qubits": len(physical_qubits),
        "physical_qubits": physical_qubits,
        "chain_lengths": chain_lengths,
        "max_chain_length": max(chain_len_values) if chain_len_values else None,
        "avg_chain_length": (
            sum(chain_len_values) / len(chain_len_values) if chain_len_values else None
        ),
        "embedding": active_embedding,
        "samples": raw_samples,
    }


def save_qpu_instance_result(
    result: Dict[str, Any],
    output_dir: str | Path = DEFAULT_QPU_RESULTS_DIR,
) -> Path:
    """Save full raw QPU execution data for a single instance as JSON."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    file_path = out_path / f"{result['instance_id']}_qpu_raw.json"
    with file_path.open("w", encoding="utf-8") as file_out:
        json.dump(result, file_out, indent=2)
    return file_path