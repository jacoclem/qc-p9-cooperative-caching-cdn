"""Risolutore QPU D-Wave (dry-run e benchmark sulle 20 istanze) per il problema P09."""

from __future__ import annotations

import csv
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import dimod
import dwave.inspector
import dwave.system.warnings
import matplotlib.pyplot as plt
import numpy as np
from dwave.embedding.chain_strength import uniform_torque_compensation
from dwave.system import DWaveSampler, FixedEmbeddingComposite

from src.bqm_builder import build_bqm
from src.embedding import _parse_var_key
from src.ortools_solver import solve_instance_ortools
from src.parser import CachingInstance, load_instance_by_id
from src.validator import validate_solution

DEFAULT_QPU_RESULTS_DIR = Path("results/qpu-result")
DEFAULT_EMBEDDINGS_DIR = Path("embeddings")


def _json_fallback(obj: Any) -> Any:
    """Converte tipi NumPy, Path o oggetti D-Wave non standard in tipi JSON-serializzabili."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (Path, type)):
        return str(obj)
    return str(obj)


def load_embedding_record(
    instance_id: str,
    solver_name: str = "Advantage2_system1",
    embeddings_dir: Path = DEFAULT_EMBEDDINGS_DIR,
) -> Dict[str, Any]:
    """Carica il file JSON completo dell'embedding pre-calcolato per un'istanza."""
    emb_file = embeddings_dir / solver_name / f"{instance_id}_{solver_name}.json"
    if not emb_file.exists():
        direct_file = embeddings_dir / f"{instance_id}_{solver_name}.json"
        if direct_file.exists():
            emb_file = direct_file
        else:
            matches = sorted(embeddings_dir.rglob(f"{instance_id}_*.json"))
            if matches:
                emb_file = matches[0]
            else:
                raise FileNotFoundError(
                    f"Embedding non trovato per {instance_id} in {embeddings_dir / solver_name} "
                    f"(atteso: {emb_file}). Eseguire prima --compute-embeddings."
                )

    with emb_file.open("r", encoding="utf-8") as f:
        data = json.load(f)

    embedding = {_parse_var_key(k): v for k, v in data["embedding"].items()}
    chain_lengths_map = {str(k): len(chain) for k, chain in embedding.items()}
    chain_lengths = list(chain_lengths_map.values())
    physical_qubits_used = sorted(
        {int(q) for chain in embedding.values() for q in chain}
    )
    total_qubits = sum(chain_lengths) if chain_lengths else 0
    max_chain = max(chain_lengths) if chain_lengths else 0
    min_chain = min(chain_lengths) if chain_lengths else 0
    avg_chain = total_qubits / len(chain_lengths) if chain_lengths else 0.0

    return {
        "instance_id": data.get("instance_id", instance_id),
        "block": data.get("block"),
        "solver": data.get("solver", solver_name),
        "embedding_time_s": float(data.get("embedding_time_s", 0.0)),
        "num_bqm_vars": int(data.get("num_bqm_vars", len(embedding))),
        "num_physical_qubits": int(data.get("num_physical_qubits", total_qubits)),
        "max_chain_length": int(data.get("max_chain_length", max_chain)),
        "min_chain_length": int(min_chain),
        "avg_chain_length": float(data.get("avg_chain_length", round(avg_chain, 3))),
        "chain_lengths_by_var": chain_lengths_map,
        "physical_qubits_used": physical_qubits_used,
        "embedding_by_var": {str(k): [int(q) for q in v] for k, v in embedding.items()},
        "embedding": embedding,
    }


def _compute_utc_offline(bqm: Any, prefactor: float = 0.5) -> float:
    """Calcola la stima di uniform_torque_compensation dal BQM senza connettersi alla QPU."""
    num_vars = len(bqm.variables)
    if num_vars == 0 or len(bqm.quadratic) == 0:
        return 1.0
    squared_j_sum = sum(float(j) ** 2 for j in bqm.quadratic.values())
    rms_j = float(np.sqrt(squared_j_sum / len(bqm.quadratic)))
    avg_deg = (2.0 * len(bqm.quadratic)) / num_vars
    return float(prefactor * rms_j * np.sqrt(avg_deg))


def run_qpu_dry_run(
    instances: List[CachingInstance],
    gamma_cap: float = 10.0,
    gamma_rep: float = 15.0,
    chain_strength: Optional[float] = None,
    prefactor: float = 0.5,
    num_reads: int = 100,
    annealing_time: Optional[float] = None,
    solver_name: str = "Advantage2_system1",
    embeddings_dir: Path = DEFAULT_EMBEDDINGS_DIR,
    slack_margin: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Calcola e stampa BQM, embedding, chain_strength e stima tempi QPU senza chiamare D-Wave."""
    at_us = float(annealing_time) if annealing_time is not None else 20.0
    # Stima conservativa del tempo di accesso QPU per run (~15 ms overhead + num_reads * (at_us + ~120 us readout))
    est_single_access_ms = 15.0 + (num_reads * (at_us + 120.0)) / 1000.0

    print("\n" + "=" * 112)
    print(
        f"QPU DRY-RUN (NESSUNA CHIAMATA A D-WAVE) | solver={solver_name} | "
        f"gamma_cap={gamma_cap:g}, gamma_rep={gamma_rep:g} | prefactor={prefactor:g} | "
        f"num_reads={num_reads} | annealing_time={at_us:g} us"
    )
    print("=" * 112)
    header = (
        f"{'ID':<8} {'Blk':>3} {'LogVar':>6} {'Slack':>6} {'BQMVar':>6} "
        f"{'Coupl':>6} {'PhysQ':>6} {'MaxCh':>5} {'AvgCh':>6} "
        f"{'Emb(s)':>7} {'CS_UTC':>8} {'CS_Used':>8} {'Max|J|':>8} {'OptILP':>8}"
    )
    print(header)
    print("-" * 112)

    records: List[Dict[str, Any]] = []
    for inst in instances:
        bqm, bqm_stats = build_bqm(
            inst,
            gamma_cap=gamma_cap,
            gamma_rep=gamma_rep,
            slack_margin=slack_margin,
        )
        emb_info = load_embedding_record(
            inst.id, solver_name=solver_name, embeddings_dir=embeddings_dir
        )
        exact_res = solve_instance_ortools(inst)

        utc_cs = _compute_utc_offline(bqm, prefactor=prefactor)
        used_cs = float(chain_strength) if chain_strength is not None else utc_cs
        max_j = max((abs(float(v)) for v in bqm.quadratic.values()), default=0.0)

        rec = {
            "instance_id": inst.id,
            "block": inst.block,
            "m": inst.m,
            "n": inst.n,
            "num_logical_vars": bqm_stats["num_logical_vars"],
            "num_slack_vars": bqm_stats["num_slack_vars"],
            "num_bqm_vars": bqm_stats["num_total_vars"],
            "num_quadratic_interactions": bqm_stats["num_quadratic_interactions"],
            "num_physical_qubits": emb_info["num_physical_qubits"],
            "max_chain_length": emb_info["max_chain_length"],
            "avg_chain_length": emb_info["avg_chain_length"],
            "embedding_time_s": emb_info["embedding_time_s"],
            "utc_chain_strength": round(utc_cs, 2),
            "chain_strength": round(used_cs, 2),
            "max_abs_quadratic_bias": round(max_j, 2),
            "exact_objective": exact_res["exact_objective"],
            "gamma_cap": gamma_cap,
            "gamma_rep": gamma_rep,
            "num_reads": num_reads,
            "annealing_time_us": at_us,
        }
        records.append(rec)

        print(
            f"{inst.id:<8} {inst.block:>3d} "
            f"{rec['num_logical_vars']:>6d} {rec['num_slack_vars']:>6d} {rec['num_bqm_vars']:>6d} "
            f"{rec['num_quadratic_interactions']:>6d} {rec['num_physical_qubits']:>6d} "
            f"{rec['max_chain_length']:>5d} {rec['avg_chain_length']:>6.2f} "
            f"{rec['embedding_time_s']:>7.3f} {rec['utc_chain_strength']:>8.2f} {rec['chain_strength']:>8.2f} "
            f"{rec['max_abs_quadratic_bias']:>8.1f} "
            f"{rec['exact_objective']:>8.1f}"
        )

    total_est_qpu_s = (est_single_access_ms * len(records)) / 1000.0
    total_emb_s = sum(r["embedding_time_s"] for r in records)
    print("-" * 112)
    print(
        f"Istanze pronte: {len(records)} | "
        f"Tempo totale embedding (pre-calcolato): {total_emb_s:.2f} s | "
        f"Stima consumo QPU totale ({len(records)} x {num_reads} reads): ~{total_est_qpu_s:.2f} s"
    )
    print("=" * 112 + "\n")

    return records


def evaluate_qpu_sampleset(
    instance: CachingInstance,
    sampleset: Any,
    exact_objective: float,
    tol: float = 1e-6,
) -> Dict[str, Any]:
    """Valuta un SampleSet della QPU ed estrae anche tutti i sample grezzi (energie, assegnazioni, broken chains)."""
    total_reads = 0
    feasible_reads = 0
    optimal_reads = 0
    weighted_break_fraction = 0.0
    best_feasible_obj = None
    best_feasible_energy = None
    best_feasible_assignment = None
    best_feasible_matrix = None
    lowest_energy = None
    lowest_energy_assignment = None

    fields = ["sample", "energy", "num_occurrences"]
    has_cbf = "chain_break_fraction" in sampleset.record.dtype.names
    if has_cbf:
        fields.append("chain_break_fraction")

    raw_samples: List[Dict[str, Any]] = []

    for idx, datum in enumerate(sampleset.data(fields)):
        occ = int(datum.num_occurrences)
        energy = float(datum.energy)
        cbf = float(datum.chain_break_fraction) if has_cbf else 0.0

        total_reads += occ
        weighted_break_fraction += cbf * occ

        full_assignment = {str(k): int(v) for k, v in datum.sample.items()}
        logical_assignment = {
            f"x_{h}_{j}": int(datum.sample[f"x_{h}_{j}"])
            for h in range(instance.m)
            for j in range(instance.n)
            if f"x_{h}_{j}" in datum.sample
        }

        if idx == 0 or lowest_energy is None or energy < lowest_energy:
            lowest_energy = energy
            lowest_energy_assignment = logical_assignment

        val = validate_solution(instance, datum.sample)
        is_valid = bool(val["is_valid"])
        obj_val = float(val["objective_value"])
        is_optimal = is_valid and abs(obj_val - exact_objective) <= tol

        if is_valid:
            feasible_reads += occ
            if best_feasible_obj is None or obj_val < best_feasible_obj:
                best_feasible_obj = obj_val
                best_feasible_energy = energy
                best_feasible_assignment = logical_assignment
                best_feasible_matrix = [
                    [int(datum.sample[f"x_{h}_{j}"]) for j in range(instance.n)]
                    for h in range(instance.m)
                ]
            if is_optimal:
                optimal_reads += occ

        raw_samples.append(
            {
                "sample_index": idx,
                "energy": energy,
                "num_occurrences": occ,
                "chain_break_fraction": cbf,
                "is_valid": is_valid,
                "is_optimal": is_optimal,
                "objective_value": obj_val,
                "benefit_total": float(val["benefit_total"]),
                "redundancy_total": float(val["redundancy_total"]),
                "capacity_violations": val["capacity_violations"],
                "replication_violations": val["replication_violations"],
                "logical_assignment": logical_assignment,
                "full_bqm_assignment": full_assignment,
            }
        )

    feasible_ratio = feasible_reads / total_reads if total_reads > 0 else 0.0
    optimal_reads_ratio = optimal_reads / total_reads if total_reads > 0 else 0.0
    avg_chain_break_pct = (
        (weighted_break_fraction / total_reads) * 100.0 if total_reads > 0 else 0.0
    )

    if best_feasible_obj is not None:
        abs_gap = max(0.0, best_feasible_obj - exact_objective)
        rel_gap_pct = (
            (abs_gap / abs(exact_objective)) * 100.0
            if abs(exact_objective) > 1e-9
            else 0.0
        )
    else:
        abs_gap = None
        rel_gap_pct = None

    return {
        "total_reads": total_reads,
        "feasible_reads": feasible_reads,
        "feasible_ratio": feasible_ratio,
        "feasible_pct": feasible_ratio * 100.0,
        "optimal_reads": optimal_reads,
        "optimal_reads_ratio": optimal_reads_ratio,
        "optimal_reads_pct": optimal_reads_ratio * 100.0,
        "avg_chain_break_pct": avg_chain_break_pct,
        "best_feasible_obj": best_feasible_obj,
        "best_feasible_energy": best_feasible_energy,
        "best_feasible_assignment": best_feasible_assignment,
        "best_feasible_matrix": best_feasible_matrix,
        "lowest_energy": lowest_energy,
        "lowest_energy_assignment": lowest_energy_assignment,
        "exact_objective": exact_objective,
        "abs_gap": abs_gap,
        "rel_gap_pct": rel_gap_pct,
        "raw_samples": raw_samples,
    }


def summarize_qpu_by_block(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggrega i risultati QPU e classici per blocco (media e deviazione standard)."""
    blocks = sorted({r["block"] for r in records})
    summary: List[Dict[str, Any]] = []

    for blk in blocks:
        blk_records = [r for r in records if r["block"] == blk]

        bqm_vars = [r["num_bqm_vars"] for r in blk_records]
        slack_vars = [r["num_slack_vars"] for r in blk_records]
        phys_qubits = [r["num_physical_qubits"] for r in blk_records]
        max_chains = [r["max_chain_length"] for r in blk_records]
        avg_chains = [r["avg_chain_length"] for r in blk_records]
        emb_times_s = [r["cpu_embedding_time_s"] for r in blk_records]

        exact_objs = [r["exact_objective"] for r in blk_records]
        exact_times_ms = [r["exact_solve_time_ms"] for r in blk_records]

        qpu_access_ms = [r["qpu_access_time_ms"] for r in blk_records]
        qpu_sampling_ms = [r["qpu_sampling_time_ms"] for r in blk_records]
        qpu_feas_pct = [r["feasible_pct"] for r in blk_records]
        qpu_opt_pct = [r["optimal_reads_pct"] for r in blk_records]
        qpu_breaks_pct = [r["avg_chain_break_pct"] for r in blk_records]
        qpu_best_objs = [
            r["best_feasible_obj"]
            for r in blk_records
            if r["best_feasible_obj"] is not None
        ]
        qpu_gaps_pct = [
            r["rel_gap_pct"]
            for r in blk_records
            if r["rel_gap_pct"] is not None
        ]

        summary.append(
            {
                "block": blk,
                "num_instances": len(blk_records),
                "m": blk_records[0]["m"],
                "n": blk_records[0]["n"],
                "num_logical_vars": blk_records[0]["num_logical_vars"],
                "avg_num_slack_vars": round(float(np.mean(slack_vars)), 2),
                "avg_num_bqm_vars": round(float(np.mean(bqm_vars)), 2),
                "avg_physical_qubits": round(float(np.mean(phys_qubits)), 2),
                "std_physical_qubits": round(float(np.std(phys_qubits)), 2),
                "avg_max_chain_length": round(float(np.mean(max_chains)), 2),
                "avg_chain_length": round(float(np.mean(avg_chains)), 3),
                "avg_cpu_embedding_time_s": round(float(np.mean(emb_times_s)), 4),
                "std_cpu_embedding_time_s": round(float(np.std(emb_times_s)), 4),
                "avg_exact_objective": round(float(np.mean(exact_objs)), 4),
                "std_exact_objective": round(float(np.std(exact_objs)), 4),
                "avg_exact_time_ms": round(float(np.mean(exact_times_ms)), 4),
                "std_exact_time_ms": round(float(np.std(exact_times_ms)), 4),
                "avg_qpu_best_obj": (
                    round(float(np.mean(qpu_best_objs)), 4) if qpu_best_objs else None
                ),
                "std_qpu_best_obj": (
                    round(float(np.std(qpu_best_objs)), 4) if qpu_best_objs else None
                ),
                "avg_qpu_rel_gap_pct": (
                    round(float(np.mean(qpu_gaps_pct)), 4) if qpu_gaps_pct else None
                ),
                "std_qpu_rel_gap_pct": (
                    round(float(np.std(qpu_gaps_pct)), 4) if qpu_gaps_pct else None
                ),
                "avg_qpu_feasible_pct": round(float(np.mean(qpu_feas_pct)), 4),
                "std_qpu_feasible_pct": round(float(np.std(qpu_feas_pct)), 4),
                "avg_qpu_optimal_reads_pct": round(float(np.mean(qpu_opt_pct)), 4),
                "std_qpu_optimal_reads_pct": round(float(np.std(qpu_opt_pct)), 4),
                "avg_chain_break_pct": round(float(np.mean(qpu_breaks_pct)), 4),
                "std_chain_break_pct": round(float(np.std(qpu_breaks_pct)), 4),
                "avg_qpu_access_time_ms": round(float(np.mean(qpu_access_ms)), 4),
                "std_qpu_access_time_ms": round(float(np.std(qpu_access_ms)), 4),
                "avg_qpu_sampling_time_ms": round(float(np.mean(qpu_sampling_ms)), 4),
                "std_qpu_sampling_time_ms": round(float(np.std(qpu_sampling_ms)), 4),
            }
        )

    return summary


def export_qpu_csv_tables(
    records: List[Dict[str, Any]],
    block_summary: List[Dict[str, Any]],
    instances_csv_path: Path,
    blocks_csv_path: Path,
) -> None:
    """Esporta su CSV le metriche per singola istanza e per blocco (con tempi CPU embedding e QPU separati)."""
    instance_fields = [
        "instance_id",
        "block",
        "m",
        "n",
        "num_logical_vars",
        "num_slack_vars",
        "num_bqm_vars",
        "num_quadratic_interactions",
        "num_physical_qubits",
        "min_chain_length",
        "max_chain_length",
        "avg_chain_length",
        "cpu_embedding_time_s",
        "cpu_embedding_time_ms",
        "qpu_access_time_s",
        "qpu_access_time_ms",
        "qpu_programming_time_ms",
        "qpu_sampling_time_ms",
        "qpu_anneal_time_per_run_us",
        "qpu_readout_time_per_run_us",
        "gamma_cap",
        "gamma_rep",
        "chain_strength",
        "annealing_time_us",
        "num_reads",
        "exact_objective",
        "exact_solve_time_ms",
        "best_feasible_obj",
        "best_feasible_energy",
        "lowest_energy",
        "abs_gap",
        "rel_gap_pct",
        "feasible_reads",
        "feasible_pct",
        "optimal_reads",
        "optimal_reads_pct",
        "avg_chain_break_pct",
    ]

    instances_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with instances_csv_path.open("w", encoding="utf-8", newline="") as f_inst:
        writer = csv.DictWriter(f_inst, fieldnames=instance_fields)
        writer.writeheader()
        for r in records:
            writer.writerow(
                {
                    k: (round(r[k], 6) if isinstance(r.get(k), float) else r.get(k))
                    for k in instance_fields
                }
            )

    if block_summary:
        block_fields = list(block_summary[0].keys())
        with blocks_csv_path.open("w", encoding="utf-8", newline="") as f_blk:
            writer = csv.DictWriter(f_blk, fieldnames=block_fields)
            writer.writeheader()
            writer.writerows(block_summary)


def plot_qpu_benchmark(
    block_summary: List[Dict[str, Any]],
    output_img: Path,
) -> None:
    """Genera un pannello 2x2 di confronto QPU vs Risolutore Classico per blocco."""
    x_labels = [
        f"B{b['block']}\n({b['num_logical_vars']} log / {b['avg_num_bqm_vars']:.0f} BQM)"
        for b in block_summary
    ]
    x_pos = np.arange(len(block_summary))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    ax_qual, ax_gap, ax_emb, ax_time = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # 1. Qualità delle letture: Feasible (%), Optimal Reads (%) e Broken Chains (%)
    feas = np.array([b["avg_qpu_feasible_pct"] for b in block_summary], dtype=float)
    feas_std = np.array([b["std_qpu_feasible_pct"] for b in block_summary], dtype=float)
    opt = np.array([b["avg_qpu_optimal_reads_pct"] for b in block_summary], dtype=float)
    opt_std = np.array([b["std_qpu_optimal_reads_pct"] for b in block_summary], dtype=float)
    brk = np.array([b["avg_chain_break_pct"] for b in block_summary], dtype=float)
    brk_std = np.array([b["std_chain_break_pct"] for b in block_summary], dtype=float)

    ax_qual.errorbar(
        x_pos, feas, yerr=feas_std, fmt="-^", capsize=4, linewidth=2.0,
        color="#2ca02c", label="Letture Ammissibili (%)"
    )
    ax_qual.errorbar(
        x_pos, opt, yerr=opt_std, fmt="-o", capsize=4, linewidth=2.0,
        color="#1f77b4", label="Letture all'Ottimo Esatto (%)"
    )
    ax_qual.errorbar(
        x_pos, brk, yerr=brk_std, fmt="--s", capsize=4, linewidth=1.8,
        color="#d62728", label="Catene Rotte (%)"
    )
    ax_qual.set_title("Qualità Letture QPU e Catene Rotte per Blocco", fontweight="bold")
    ax_qual.set_xticks(x_pos, x_labels)
    ax_qual.set_ylabel("Percentuale (%)")
    ax_qual.set_ylim(-5, 108)
    ax_qual.grid(True, linestyle="--", alpha=0.4)
    ax_qual.legend(loc="best")

    # 2. Valore obiettivo: Ottimo Esatto vs Migliore Soluzione QPU
    exact_objs = np.array([b["avg_exact_objective"] for b in block_summary], dtype=float)
    exact_std = np.array([b["std_exact_objective"] for b in block_summary], dtype=float)
    qpu_objs = np.array(
        [
            b["avg_qpu_best_obj"] if b["avg_qpu_best_obj"] is not None else np.nan
            for b in block_summary
        ],
        dtype=float,
    )
    qpu_std = np.array(
        [
            b["std_qpu_best_obj"] if b["std_qpu_best_obj"] is not None else 0.0
            for b in block_summary
        ],
        dtype=float,
    )

    ax_gap.errorbar(
        x_pos, exact_objs, yerr=exact_std, fmt="-o", capsize=4, linewidth=2.2,
        color="#2ca02c", label="Ottimo Esatto CP-SAT"
    )
    ax_gap.errorbar(
        x_pos, qpu_objs, yerr=qpu_std, fmt="--s", capsize=4, linewidth=2.0,
        color="#ff7f0e", label="Miglior Ammissibile QPU"
    )
    ax_gap.set_title("Confronto Funzione Obiettivo (QPU vs Ottimo Esatto)", fontweight="bold")
    ax_gap.set_xticks(x_pos, x_labels)
    ax_gap.set_ylabel("Valore Obiettivo (min)")
    ax_gap.grid(True, linestyle="--", alpha=0.4)
    ax_gap.legend(loc="best")

    # 3. Scaling dell'Embedding (Qubit Fisici e Lunghezza Catene)
    phys_q = np.array([b["avg_physical_qubits"] for b in block_summary], dtype=float)
    phys_std = np.array([b["std_physical_qubits"] for b in block_summary], dtype=float)
    avg_ch = np.array([b["avg_chain_length"] for b in block_summary], dtype=float)

    color_q = "#9467bd"
    ax_emb.bar(
        x_pos, phys_q, yerr=[np.minimum(phys_q, phys_std), phys_std],
        capsize=4, width=0.5, color=color_q, alpha=0.8, label="Qubit Fisici (media ± std)"
    )
    ax_emb.set_title("Dimensione Embedding sulla QPU per Blocco", fontweight="bold")
    ax_emb.set_xticks(x_pos, x_labels)
    ax_emb.set_ylabel("Numero Qubit Fisici", color=color_q)
    ax_emb_twin = ax_emb.twinx()
    ax_emb_twin.plot(
        x_pos, avg_ch, "-D", color="#e377c2", linewidth=2.0, label="Lunghezza Media Catena"
    )
    ax_emb_twin.set_ylabel("Lunghezza Media Catena", color="#e377c2")
    ax_emb.grid(True, axis="y", linestyle="--", alpha=0.4)

    # 4. Confronto Tempi: QPU Access Time vs CP-SAT Solve Time (separato da Embedding Time)
    width = 0.35
    qpu_t = np.array([b["avg_qpu_access_time_ms"] for b in block_summary], dtype=float)
    qpu_t_std = np.array([b["std_qpu_access_time_ms"] for b in block_summary], dtype=float)
    exact_t = np.array([b["avg_exact_time_ms"] for b in block_summary], dtype=float)
    exact_t_std = np.array([b["std_exact_time_ms"] for b in block_summary], dtype=float)

    ax_time.bar(
        x_pos - width / 2,
        qpu_t,
        width,
        yerr=[np.minimum(qpu_t, qpu_t_std), qpu_t_std],
        capsize=4,
        color="#1f77b4",
        label="Tempo Accesso QPU (ms)",
    )
    ax_time.bar(
        x_pos + width / 2,
        exact_t,
        width,
        yerr=[np.minimum(exact_t, exact_t_std), exact_t_std],
        capsize=4,
        color="#2ca02c",
        label="Tempo Risolutore Classico CP-SAT (ms)",
    )
    ax_time.set_title("Confronto Tempi: QPU Access vs Classico (escluso embedding)", fontweight="bold")
    ax_time.set_xticks(x_pos, x_labels)
    ax_time.set_ylabel("Tempo (ms)")
    ax_time.set_ylim(bottom=0)
    ax_time.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax_time.legend(loc="best")

    output_img.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_img, dpi=300)
    plt.close(fig)


def run_qpu_benchmark(
    instances: List[CachingInstance],
    gamma_cap: float = 10.0,
    gamma_rep: float = 15.0,
    chain_strength: Optional[float] = None,
    prefactor: float = 0.5,
    num_reads: int = 100,
    annealing_time: Optional[float] = None,
    solver_name: str = "Advantage2_system1",
    embeddings_dir: Path = DEFAULT_EMBEDDINGS_DIR,
    output_dir: Path = DEFAULT_QPU_RESULTS_DIR,
    exp_name: Optional[str] = None,
    slack_margin: Optional[int] = None,
    open_inspector: bool = False,
) -> Dict[str, Any]:
    """Esegue il benchmark sulla QPU D-Wave e salva tutti i dati in qpu_result/[gammacap]-[gammarep]-[numreads]-[timestamp]/."""
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder_name = exp_name if exp_name else f"{gamma_cap:g}-{gamma_rep:g}-{num_reads}-{timestamp_str}"
    target_dir = output_dir / folder_name
    raw_dir = target_dir / "raw_samples"
    target_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    qpu = DWaveSampler(solver=solver_name)
    actual_solver = qpu.solver.name
    logging.info(
        f"Connesso a QPU D-Wave: {actual_solver} | "
        f"gamma_cap={gamma_cap:g}, gamma_rep={gamma_rep:g}, "
        f"chain_strength={chain_strength if chain_strength is not None else f'auto(UTC, prefactor={prefactor:g})'}, "
        f"num_reads={num_reads}, annealing_time={annealing_time if annealing_time is not None else 'default'} | "
        f"Output dir: {target_dir}"
    )

    records: List[Dict[str, Any]] = []
    last_sampleset = None

    try:
        for inst in instances:
            # 1. Risoluzione esatta classica di riferimento (OR-Tools CP-SAT)
            exact_res = solve_instance_ortools(inst)
            exact_obj = float(exact_res["exact_objective"])
            exact_time_ms = float(exact_res["solve_time_s"]) * 1000.0

            # 2. Costruzione BQM e caricamento embedding pre-calcolato
            t_bqm = time.perf_counter()
            bqm, bqm_stats = build_bqm(
                inst,
                gamma_cap=gamma_cap,
                gamma_rep=gamma_rep,
                slack_margin=slack_margin,
            )
            bqm_build_time_s = time.perf_counter() - t_bqm

            emb_info = load_embedding_record(
                inst.id, solver_name=actual_solver, embeddings_dir=embeddings_dir
            )
            sampler = FixedEmbeddingComposite(qpu, emb_info["embedding"])

            cs = (
                float(chain_strength)
                if chain_strength is not None
                else float(uniform_torque_compensation(bqm, prefactor=prefactor))
            )

            sample_kwargs: Dict[str, Any] = {
                "num_reads": num_reads,
                "chain_strength": cs,
                "label": f"P09_{inst.id}_g{gamma_cap:g}-{gamma_rep:g}_cs{cs:.0f}",
            }
            if annealing_time is not None:
                sample_kwargs["annealing_time"] = float(annealing_time)

            logging.info(
                f"[{inst.id} - Block {inst.block}] Invio a QPU ({actual_solver}) | "
                f"BQM vars={bqm_stats['num_total_vars']}, phys_qubits={emb_info['num_physical_qubits']}, "
                f"cs={cs:.1f}, reads={num_reads}..."
            )

            sampleset = sampler.sample(bqm, **sample_kwargs)
            last_sampleset = sampleset

            # Estrazione tempi hardware QPU (in microsecondi dal dizionario info['timing'])
            # Separati esplicitamente dal tempo CPU di calcolo dell'embedding (cpu_embedding_time_s)
            timing = sampleset.info.get("timing", {})
            qpu_access_us = float(timing.get("qpu_access_time", 0.0))
            qpu_prog_us = float(timing.get("qpu_programming_time", 0.0))
            qpu_sampling_us = float(timing.get("qpu_sampling_time", 0.0))
            qpu_anneal_per_run_us = float(
                timing.get(
                    "qpu_anneal_time_per_sample",
                    timing.get("qpu_anneal_time_per_run", annealing_time or 20.0),
                )
            )
            qpu_readout_per_run_us = float(
                timing.get(
                    "qpu_readout_time_per_sample",
                    timing.get("qpu_readout_time_per_run", 0.0),
                )
            )
            cpu_emb_s = float(emb_info["embedding_time_s"])

            eval_stats = evaluate_qpu_sampleset(inst, sampleset, exact_obj)
            raw_samples = eval_stats.pop("raw_samples")

            # Salvataggio dati grezzi completi per la singola istanza (energie, assegnazioni, qubit fisici, lunghezze catene, SampleSet serializzato)
            raw_instance_payload = {
                "instance_id": inst.id,
                "block": inst.block,
                "solver": actual_solver,
                "parameters": {
                    "gamma_cap": gamma_cap,
                    "gamma_rep": gamma_rep,
                    "chain_strength": cs,
                    "num_reads": num_reads,
                    "annealing_time_us": qpu_anneal_per_run_us,
                },
                "timings_separated": {
                    "cpu_embedding_time_s": cpu_emb_s,
                    "cpu_embedding_time_ms": cpu_emb_s * 1000.0,
                    "cpu_bqm_build_time_s": bqm_build_time_s,
                    "cpu_exact_solve_time_ms": exact_time_ms,
                    "qpu_access_time_us": qpu_access_us,
                    "qpu_access_time_ms": qpu_access_us / 1000.0,
                    "qpu_access_time_s": qpu_access_us / 1_000_000.0,
                    "qpu_programming_time_us": qpu_prog_us,
                    "qpu_sampling_time_us": qpu_sampling_us,
                    "qpu_anneal_time_per_run_us": qpu_anneal_per_run_us,
                    "qpu_readout_time_per_run_us": qpu_readout_per_run_us,
                    "dwave_raw_timing_us": timing,
                },
                "embedding_details": {
                    "num_logical_vars": bqm_stats["num_logical_vars"],
                    "num_slack_vars": bqm_stats["num_slack_vars"],
                    "num_bqm_vars": bqm_stats["num_total_vars"],
                    "num_quadratic_interactions": bqm_stats["num_quadratic_interactions"],
                    "num_physical_qubits": emb_info["num_physical_qubits"],
                    "min_chain_length": emb_info["min_chain_length"],
                    "max_chain_length": emb_info["max_chain_length"],
                    "avg_chain_length": emb_info["avg_chain_length"],
                    "chain_lengths_by_var": emb_info["chain_lengths_by_var"],
                    "physical_qubits_used": emb_info["physical_qubits_used"],
                    "chains_physical_qubits_by_var": emb_info["embedding_by_var"],
                },
                "summary_metrics": eval_stats,
                "raw_samples": raw_samples,
                "sampleset_serializable": sampleset.to_serializable(use_bytes=False),
            }
            with (raw_dir / f"{inst.id}_raw.json").open("w", encoding="utf-8") as f_raw:
                json.dump(raw_instance_payload, f_raw, indent=4, default=_json_fallback)

            rec: Dict[str, Any] = {
                "instance_id": inst.id,
                "block": inst.block,
                "m": inst.m,
                "n": inst.n,
                "solver": actual_solver,
                "num_logical_vars": bqm_stats["num_logical_vars"],
                "num_slack_vars": bqm_stats["num_slack_vars"],
                "num_bqm_vars": bqm_stats["num_total_vars"],
                "num_quadratic_interactions": bqm_stats["num_quadratic_interactions"],
                "num_physical_qubits": emb_info["num_physical_qubits"],
                "min_chain_length": emb_info["min_chain_length"],
                "max_chain_length": emb_info["max_chain_length"],
                "avg_chain_length": emb_info["avg_chain_length"],
                "chain_lengths_by_var": emb_info["chain_lengths_by_var"],
                "physical_qubits_used": emb_info["physical_qubits_used"],
                "chains_physical_qubits_by_var": emb_info["embedding_by_var"],
                "cpu_embedding_time_s": cpu_emb_s,
                "cpu_embedding_time_ms": cpu_emb_s * 1000.0,
                "embedding_time_s": cpu_emb_s,
                "bqm_build_time_s": bqm_build_time_s,
                "gamma_cap": gamma_cap,
                "gamma_rep": gamma_rep,
                "chain_strength": cs,
                "annealing_time_us": qpu_anneal_per_run_us,
                "num_reads": num_reads,
                "exact_objective": exact_obj,
                "exact_solve_time_ms": exact_time_ms,
                **eval_stats,
                "qpu_access_time_us": qpu_access_us,
                "qpu_access_time_ms": qpu_access_us / 1000.0,
                "qpu_access_time_s": qpu_access_us / 1_000_000.0,
                "qpu_programming_time_ms": qpu_prog_us / 1000.0,
                "qpu_sampling_time_ms": qpu_sampling_us / 1000.0,
                "qpu_anneal_time_per_run_us": qpu_anneal_per_run_us,
                "qpu_readout_time_per_run_us": qpu_readout_per_run_us,
                "raw_timing_us": timing,
                "raw_samples": raw_samples,
            }
            records.append(rec)

            logging.info(
                f"  -> [{inst.id}] feas={eval_stats['feasible_reads']}/{eval_stats['total_reads']} "
                f"({eval_stats['feasible_pct']:.1f}%) | "
                f"opt_reads={eval_stats['optimal_reads_pct']:.1f}% | "
                f"best_obj={eval_stats['best_feasible_obj']} (exact={exact_obj:.1f}, "
                f"gap={eval_stats['rel_gap_pct']:.2f}%) | "
                f"broken_chains={eval_stats['avg_chain_break_pct']:.2f}% | "
                f"qpu_access={qpu_access_us / 1000.0:.2f}ms | cpu_emb={cpu_emb_s:.3f}s | classic={exact_time_ms:.2f}ms"
                if eval_stats["rel_gap_pct"] is not None
                else f"  -> [{inst.id}] NESSUNA SOLUZIONE AMMISSIBILE | "
                f"broken_chains={eval_stats['avg_chain_break_pct']:.2f}% | "
                f"qpu_access={qpu_access_us / 1000.0:.2f}ms | cpu_emb={cpu_emb_s:.3f}s"
            )

        block_summary = summarize_qpu_by_block(records)
        total_qpu_access_s = sum(r["qpu_access_time_us"] for r in records) / 1_000_000.0
        total_cpu_embedding_s = sum(r["cpu_embedding_time_s"] for r in records)

        payload = {
            "solver": actual_solver,
            "timestamp": timestamp_str,
            "output_directory": str(target_dir),
            "parameters": {
                "gamma_cap": gamma_cap,
                "gamma_rep": gamma_rep,
                "chain_strength": chain_strength if chain_strength is not None else f"auto_utc_{prefactor:g}",
                "prefactor": prefactor,
                "num_reads": num_reads,
                "annealing_time_us": annealing_time,
            },
            "timings_summary": {
                "total_cpu_embedding_time_s": round(total_cpu_embedding_s, 4),
                "total_qpu_access_time_s": round(total_qpu_access_s, 6),
                "total_qpu_access_time_ms": round(total_qpu_access_s * 1000.0, 4),
            },
            "block_summary": block_summary,
            "instances": records,
        }

        instances_csv_path = target_dir / "instances.csv"
        blocks_csv_path = target_dir / "blocks_summary.csv"
        json_path = target_dir / "metrics.json"
        img_path = target_dir / "qpu_benchmark.png"

        export_qpu_csv_tables(
            records=records,
            block_summary=block_summary,
            instances_csv_path=instances_csv_path,
            blocks_csv_path=blocks_csv_path,
        )
        with json_path.open("w", encoding="utf-8") as f_out:
            json.dump(payload, f_out, indent=4, default=_json_fallback)

        plot_qpu_benchmark(block_summary, img_path)

        logging.info(
            f"Benchmark QPU completato (QPU access: {total_qpu_access_s:.4f}s | CPU embedding: {total_cpu_embedding_s:.2f}s). "
            f"Risultati salvati in {target_dir}: "
            f"{instances_csv_path.name}, {blocks_csv_path.name}, {json_path.name}, {img_path.name}, raw_samples/"
        )

        if open_inspector and last_sampleset is not None:
            os.environ["DWAVE_INSPECTOR_HOST"] = "0.0.0.0"
            os.environ["DWAVE_INSPECTOR_PORT"] = "18000"
            os.environ["BROWSER"] = "python3 -c \"import sys; print(sys.argv[1].replace('0.0.0.0', 'localhost'))\" %s"
            dwave.inspector.show(last_sampleset)
            input(
                "Inspector attivo su http://localhost:18000 — Premi INVIO per chiudere..."
            )
    finally:
        qpu.client.close()

    return payload


def load_and_show_inspector(
    benchmark_folder: str,
    instance_id: Optional[str] = None,
    results_dir: Path = DEFAULT_QPU_RESULTS_DIR,
    port: int = 18000,
) -> None:
    """Riapre offline D-Wave Inspector da una cartella di benchmark già salvata in qpu_result/."""
    folder_path = Path(benchmark_folder)
    if not folder_path.exists():
        folder_path = results_dir / benchmark_folder
    if not folder_path.exists():
        raise FileNotFoundError(
            f"Cartella benchmark non trovata: '{benchmark_folder}' (cercata anche in '{results_dir / benchmark_folder}')"
        )

    raw_dir = folder_path / "raw_samples"
    if not raw_dir.exists():
        raise FileNotFoundError(f"Sottocartella raw_samples non trovata in {folder_path}")

    if instance_id:
        raw_file = raw_dir / f"{instance_id}_raw.json"
        if not raw_file.exists():
            raise FileNotFoundError(f"File raw non trovato per l'istanza {instance_id}: {raw_file}")
    else:
        raw_files = sorted(raw_dir.glob("*_raw.json"))
        if not raw_files:
            raise FileNotFoundError(f"Nessun file *_raw.json trovato in {raw_dir}")

        if len(raw_files) == 1:
            raw_file = raw_files[0]
        else:
            print(f"\nIstanze disponibili in {folder_path.name}:")
            for idx, rf in enumerate(raw_files, start=1):
                inst_name = rf.name.replace("_raw.json", "")
                print(f"  [{idx}] {inst_name}")
            choice_str = input(f"Seleziona il numero dell'istanza (1-{len(raw_files)}) [default=1]: ").strip()
            choice_idx = int(choice_str) - 1 if choice_str.isdigit() else 0
            if choice_idx < 0 or choice_idx >= len(raw_files):
                raise ValueError(f"Indice selezionato non valido: {choice_str}")
            raw_file = raw_files[choice_idx]

    logging.info(f"Caricamento SampleSet da {raw_file}...")
    with raw_file.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if "sampleset_serializable" not in data:
        raise KeyError(f"Il file {raw_file} non contiene il campo 'sampleset_serializable'.")

    sampleset = dimod.SampleSet.from_serializable(data["sampleset_serializable"])

    # Riconverte i tipi di warning da stringa (JSON) a classi Python Warning richieste da dwave-inspector
    if "warnings" in sampleset.info and isinstance(sampleset.info["warnings"], list):
        for w in sampleset.info["warnings"]:
            if isinstance(w, dict) and isinstance(w.get("type"), str):
                w_type_str = w["type"]
                resolved_cls = UserWarning
                for cls_name in dir(dwave.system.warnings):
                    cls_obj = getattr(dwave.system.warnings, cls_name)
                    if (
                        isinstance(cls_obj, type)
                        and issubclass(cls_obj, Warning)
                        and cls_name in w_type_str
                    ):
                        resolved_cls = cls_obj
                        break
                w["type"] = resolved_cls

    inst_id = data.get("instance_id")
    solver_name = data.get("solver", "Advantage2_system1")
    params = data.get("parameters", {})
    gamma_cap = float(params.get("gamma_cap", 10.0))
    gamma_rep = float(params.get("gamma_rep", 15.0))
    problem_id = sampleset.info.get("problem_id")

    logging.info(
        f"SampleSet ricostruito per {inst_id} "
        f"(solver={solver_name}, problem_id={problem_id}). "
        f"Ricostruzione BQM e connessione a {solver_name} per D-Wave Inspector..."
    )

    instance = load_instance_by_id(inst_id)
    bqm, _ = build_bqm(instance, gamma_cap=gamma_cap, gamma_rep=gamma_rep)
    emb_info = load_embedding_record(inst_id, solver_name=solver_name)

    qpu = DWaveSampler(solver=solver_name)
    sampler = FixedEmbeddingComposite(qpu, emb_info["embedding"])

    os.environ["DWAVE_INSPECTOR_HOST"] = "0.0.0.0"
    os.environ["DWAVE_INSPECTOR_PORT"] = str(port)
    os.environ["BROWSER"] = "python3 -c \"import sys; print(sys.argv[1].replace('0.0.0.0', 'localhost'))\" %s"
    try:
        dwave.inspector.show(bqm, sampleset, sampler)
        input(f"Inspector attivo su http://localhost:{port} — Premi INVIO per chiudere...")
    finally:
        qpu.client.close()


def _load_experiment_block_summary(
    folder_name: str,
    results_dir: Path = DEFAULT_QPU_RESULTS_DIR,
) -> Dict[str, Any]:
    """Carica il riepilogo per blocco da una cartella di benchmark (preferendo blocks_summary.csv per velocità)."""
    folder_path = Path(folder_name)
    if not folder_path.exists():
        folder_path = results_dir / folder_name
    if not folder_path.exists():
        raise FileNotFoundError(
            f"Cartella esperimento non trovata: '{folder_name}' (cercata anche in '{results_dir / folder_name}')"
        )

    blocks_csv = folder_path / "blocks_summary.csv"
    instances_csv = folder_path / "instances.csv"
    metrics_json = folder_path / "metrics.json"

    block_rows: List[Dict[str, Any]] = []
    label = folder_path.name
    params_info: Dict[str, Any] = {}

    if blocks_csv.exists():
        with blocks_csv.open("r", encoding="utf-8", newline="") as f_csv:
            reader = csv.DictReader(f_csv)
            for row in reader:
                parsed: Dict[str, Any] = {}
                for k, v in row.items():
                    if v is None or v == "":
                        parsed[k] = None
                    elif k in ("block", "num_instances", "m", "n", "num_logical_vars"):
                        parsed[k] = int(float(v))
                    else:
                        try:
                            parsed[k] = float(v)
                        except ValueError:
                            parsed[k] = v
                block_rows.append(parsed)

        if instances_csv.exists():
            with instances_csv.open("r", encoding="utf-8", newline="") as f_inst:
                first_row = next(csv.DictReader(f_inst), None)
                if first_row:
                    params_info = {
                        "gamma_cap": float(first_row.get("gamma_cap", 0.0)),
                        "gamma_rep": float(first_row.get("gamma_rep", 0.0)),
                        "num_reads": int(float(first_row.get("num_reads", 0))),
                    }
    elif metrics_json.exists():
        with metrics_json.open("r", encoding="utf-8") as f_json:
            data = json.load(f_json)
            block_rows = data.get("block_summary", [])
            params_info = data.get("parameters", {})
    else:
        raise FileNotFoundError(
            f"Nessun file blocks_summary.csv o metrics.json trovato in {folder_path}"
        )

    block_rows.sort(key=lambda r: int(r["block"]))
    return {
        "name": label,
        "path": str(folder_path),
        "parameters": params_info,
        "blocks": {int(r["block"]): r for r in block_rows},
        "block_list": block_rows,
    }


def run_qpu_result_analysis(
    folders: Optional[List[str]] = None,
    results_dir: Path = DEFAULT_QPU_RESULTS_DIR,
    exp_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Confronta più esperimenti QPU salvati generando 3 grafici comparativi e tabelle in qpu_result/analysis/."""
    if not folders:
        if not results_dir.exists():
            raise FileNotFoundError(f"La directory {results_dir} non esiste.")
        folders = sorted(
            d.name
            for d in results_dir.iterdir()
            if d.is_dir() and d.name != "analysis" and (d / "blocks_summary.csv").exists()
        )
        if not folders:
            raise ValueError(
                f"Nessuna cartella di benchmark valida trovata in {results_dir}. Specificare --folders."
            )

    experiments = [
        _load_experiment_block_summary(folder, results_dir=results_dir)
        for folder in folders
    ]

    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    analysis_folder = exp_name if exp_name else f"comparison_{timestamp_str}"
    target_dir = results_dir / "analysis" / analysis_folder
    target_dir.mkdir(parents=True, exist_ok=True)

    all_blocks = sorted({blk for exp in experiments for blk in exp["blocks"].keys()})
    x_pos = np.arange(len(all_blocks))

    # Costruzione etichette asse X con dimensione blocco
    x_labels = []
    for blk in all_blocks:
        sample_blk = next(
            (exp["blocks"][blk] for exp in experiments if blk in exp["blocks"]),
            None,
        )
        if sample_blk:
            bqm_v = sample_blk.get("avg_num_bqm_vars", "")
            bqm_str = f" / {bqm_v:.0f} BQM" if isinstance(bqm_v, (int, float)) else ""
            x_labels.append(
                f"Blocco {blk}\n({sample_blk['num_logical_vars']} log{bqm_str})"
            )
        else:
            x_labels.append(f"Blocco {blk}")

    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]

    # =========================================================================
    # GRAFICO 1: Soluzioni Ammissibili (%) e Catene Rotte (%) sui vari blocchi
    # =========================================================================
    fig1, (ax_feas, ax_brk) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    for idx, exp in enumerate(experiments):
        color = palette[idx % len(palette)]
        marker = markers[idx % len(markers)]
        name = exp["name"]

        feas_vals = [
            exp["blocks"][b]["avg_qpu_feasible_pct"]
            if b in exp["blocks"] and exp["blocks"][b].get("avg_qpu_feasible_pct") is not None
            else np.nan
            for b in all_blocks
        ]
        feas_stds = [
            exp["blocks"][b]["std_qpu_feasible_pct"]
            if b in exp["blocks"] and exp["blocks"][b].get("std_qpu_feasible_pct") is not None
            else 0.0
            for b in all_blocks
        ]

        brk_vals = [
            exp["blocks"][b]["avg_chain_break_pct"]
            if b in exp["blocks"] and exp["blocks"][b].get("avg_chain_break_pct") is not None
            else np.nan
            for b in all_blocks
        ]
        brk_stds = [
            exp["blocks"][b]["std_chain_break_pct"]
            if b in exp["blocks"] and exp["blocks"][b].get("std_chain_break_pct") is not None
            else 0.0
            for b in all_blocks
        ]

        ax_feas.errorbar(
            x_pos,
            feas_vals,
            yerr=feas_stds,
            fmt=f"-{marker}",
            capsize=4,
            linewidth=2.0,
            color=color,
            label=name,
        )
        ax_brk.errorbar(
            x_pos,
            brk_vals,
            yerr=brk_stds,
            fmt=f"--{marker}",
            capsize=4,
            linewidth=2.0,
            color=color,
            label=name,
        )

    ax_feas.set_title("Frazione Soluzioni Ammissibili per Blocco (%)", fontweight="bold")
    ax_feas.set_xticks(x_pos, x_labels)
    ax_feas.set_ylabel("Letture Ammissibili (%)")
    ax_feas.set_ylim(bottom=0)
    ax_feas.grid(True, linestyle="--", alpha=0.4)
    ax_feas.legend(loc="best", fontsize=9)

    ax_brk.set_title("Frazione Catene Rotte (Broken Chains) per Blocco (%)", fontweight="bold")
    ax_brk.set_xticks(x_pos, x_labels)
    ax_brk.set_ylabel("Catene Rotte (%)")
    ax_brk.set_ylim(bottom=0)
    ax_brk.grid(True, linestyle="--", alpha=0.4)
    ax_brk.legend(loc="best", fontsize=9)

    fig1.suptitle("Confronto Ammissibilità e Catene Rotte sulla QPU", fontsize=13, fontweight="bold")
    fig1.tight_layout()
    img1_path = target_dir / "1_feasible_and_broken_chains.png"
    fig1.savefig(img1_path, dpi=300)
    plt.close(fig1)

    # =========================================================================
    # GRAFICO 2: Confronto Migliori Soluzioni Trovate vs Soluzione Ottima Reale
    # =========================================================================
    fig2, (ax_obj, ax_gap) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Linea di riferimento: Ottimo Esatto Reale (OR-Tools CP-SAT)
    exact_vals = []
    exact_stds = []
    for b in all_blocks:
        ref = next((exp["blocks"][b] for exp in experiments if b in exp["blocks"]), None)
        exact_vals.append(ref["avg_exact_objective"] if ref else np.nan)
        exact_stds.append(ref["std_exact_objective"] if ref else 0.0)

    ax_obj.errorbar(
        x_pos,
        exact_vals,
        yerr=exact_stds,
        fmt="-o",
        capsize=5,
        linewidth=2.8,
        color="#000000",
        label="Ottimo Reale (CP-SAT Esatto)",
        zorder=5,
    )

    for idx, exp in enumerate(experiments):
        color = palette[idx % len(palette)]
        marker = markers[idx % len(markers)]
        name = exp["name"]

        best_objs = [
            exp["blocks"][b]["avg_qpu_best_obj"]
            if b in exp["blocks"] and exp["blocks"][b].get("avg_qpu_best_obj") is not None
            else np.nan
            for b in all_blocks
        ]
        best_stds = [
            exp["blocks"][b]["std_qpu_best_obj"]
            if b in exp["blocks"] and exp["blocks"][b].get("std_qpu_best_obj") is not None
            else 0.0
            for b in all_blocks
        ]

        gap_vals = [
            exp["blocks"][b]["avg_qpu_rel_gap_pct"]
            if b in exp["blocks"] and exp["blocks"][b].get("avg_qpu_rel_gap_pct") is not None
            else np.nan
            for b in all_blocks
        ]
        gap_stds = [
            exp["blocks"][b]["std_qpu_rel_gap_pct"]
            if b in exp["blocks"] and exp["blocks"][b].get("std_qpu_rel_gap_pct") is not None
            else 0.0
            for b in all_blocks
        ]

        ax_obj.errorbar(
            x_pos,
            best_objs,
            yerr=best_stds,
            fmt=f"--{marker}",
            capsize=4,
            linewidth=2.0,
            color=color,
            label=f"QPU: {name}",
        )
        ax_gap.errorbar(
            x_pos,
            gap_vals,
            yerr=gap_stds,
            fmt=f"-{marker}",
            capsize=4,
            linewidth=2.0,
            color=color,
            label=name,
        )

    ax_obj.set_title("Valore Funzione Obiettivo: QPU vs Ottimo Reale", fontweight="bold")
    ax_obj.set_xticks(x_pos, x_labels)
    ax_obj.set_ylabel("Funzione Obiettivo (Minimizzazione)")
    ax_obj.grid(True, linestyle="--", alpha=0.4)
    ax_obj.legend(loc="best", fontsize=9)

    ax_gap.set_title("Gap Relativo dall'Ottimo Reale per Blocco (%)", fontweight="bold")
    ax_gap.set_xticks(x_pos, x_labels)
    ax_gap.set_ylabel("Gap Relativo (%)")
    ax_gap.set_ylim(bottom=0)
    ax_gap.grid(True, linestyle="--", alpha=0.4)
    ax_gap.legend(loc="best", fontsize=9)

    fig2.suptitle("Confronto Qualità Soluzioni QPU rispetto all'Ottimo Esatto", fontsize=13, fontweight="bold")
    fig2.tight_layout()
    img2_path = target_dir / "2_optimal_vs_qpu_solutions.png"
    fig2.savefig(img2_path, dpi=300)
    plt.close(fig2)

    # =========================================================================
    # GRAFICO 3: Confronto dei Tempi sui vari blocchi (QPU Access vs Classico vs Embedding)
    # =========================================================================
    fig3, (ax_time, ax_emb_time) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    num_series = len(experiments) + 1  # +1 per il solver classico esatto
    total_bar_width = 0.78
    bar_w = total_bar_width / num_series
    offsets = (np.arange(num_series) - (num_series - 1) / 2.0) * bar_w

    # Barra 0: Tempo Classico CP-SAT
    exact_t_vals = np.array(
        [
            next((exp["blocks"][b]["avg_exact_time_ms"] for exp in experiments if b in exp["blocks"]), 0.0)
            for b in all_blocks
        ],
        dtype=float,
    )
    exact_t_stds = np.array(
        [
            next((exp["blocks"][b]["std_exact_time_ms"] for exp in experiments if b in exp["blocks"]), 0.0)
            for b in all_blocks
        ],
        dtype=float,
    )
    ax_time.bar(
        x_pos + offsets[0],
        exact_t_vals,
        width=bar_w,
        yerr=[np.minimum(exact_t_vals, exact_t_stds), exact_t_stds],
        capsize=3,
        color="#2ca02c",
        alpha=0.88,
        label="Classico Esatto (CP-SAT)",
    )

    for idx, exp in enumerate(experiments):
        color = palette[idx % len(palette)]
        marker = markers[idx % len(markers)]
        name = exp["name"]

        qpu_t_vals = np.array(
            [
                exp["blocks"][b]["avg_qpu_access_time_ms"]
                if b in exp["blocks"] and exp["blocks"][b].get("avg_qpu_access_time_ms") is not None
                else 0.0
                for b in all_blocks
            ],
            dtype=float,
        )
        qpu_t_stds = np.array(
            [
                exp["blocks"][b]["std_qpu_access_time_ms"]
                if b in exp["blocks"] and exp["blocks"][b].get("std_qpu_access_time_ms") is not None
                else 0.0
                for b in all_blocks
            ],
            dtype=float,
        )

        ax_time.bar(
            x_pos + offsets[idx + 1],
            qpu_t_vals,
            width=bar_w,
            yerr=[np.minimum(qpu_t_vals, qpu_t_stds), qpu_t_stds],
            capsize=3,
            color=color,
            alpha=0.88,
            label=f"QPU Access: {name}",
        )

        emb_t_vals = [
            exp["blocks"][b].get(
                "avg_cpu_embedding_time_s",
                exp["blocks"][b].get("avg_embedding_time_s", np.nan),
            )
            if b in exp["blocks"]
            else np.nan
            for b in all_blocks
        ]
        emb_t_stds = [
            exp["blocks"][b].get(
                "std_cpu_embedding_time_s",
                exp["blocks"][b].get("std_embedding_time_s", 0.0),
            )
            if b in exp["blocks"]
            else 0.0
            for b in all_blocks
        ]
        ax_emb_time.errorbar(
            x_pos,
            emb_t_vals,
            yerr=emb_t_stds,
            fmt=f"-{marker}",
            capsize=4,
            linewidth=2.0,
            color=color,
            label=f"CPU Embedding: {name}",
        )

    ax_time.set_title("Tempo di Accesso QPU vs Risolutore Classico (ms)", fontweight="bold")
    ax_time.set_xticks(x_pos, x_labels)
    ax_time.set_ylabel("Tempo (ms)")
    ax_time.set_ylim(bottom=0)
    ax_time.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax_time.legend(loc="best", fontsize=8.5)

    ax_emb_time.set_title("Tempo Calcolo Minor Embedding su CPU (s, separato)", fontweight="bold")
    ax_emb_time.set_xticks(x_pos, x_labels)
    ax_emb_time.set_ylabel("Tempo Embedding CPU (s)")
    ax_emb_time.set_ylim(bottom=0)
    ax_emb_time.grid(True, linestyle="--", alpha=0.4)
    ax_emb_time.legend(loc="best", fontsize=8.5)

    fig3.suptitle("Confronto Tempi di Esecuzione per Blocco", fontsize=13, fontweight="bold")
    fig3.tight_layout()
    img3_path = target_dir / "3_time_comparison_by_block.png"
    fig3.savefig(img3_path, dpi=300)
    plt.close(fig3)

    # Esportazione CSV e JSON riepilogativo del confronto
    comparison_csv_path = target_dir / "comparison_by_block.csv"
    comparison_rows: List[Dict[str, Any]] = []
    for exp in experiments:
        for blk in all_blocks:
            if blk in exp["blocks"]:
                row_data = {"experiment": exp["name"], **exp["blocks"][blk]}
                comparison_rows.append(row_data)

    if comparison_rows:
        fieldnames = list(comparison_rows[0].keys())
        with comparison_csv_path.open("w", encoding="utf-8", newline="") as f_out:
            writer = csv.DictWriter(f_out, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(comparison_rows)

    summary_json_path = target_dir / "comparison_summary.json"
    summary_payload = {
        "analysis_name": analysis_folder,
        "timestamp": timestamp_str,
        "compared_folders": [exp["name"] for exp in experiments],
        "generated_plots": [
            img1_path.name,
            img2_path.name,
            img3_path.name,
        ],
        "experiments": experiments,
    }
    with summary_json_path.open("w", encoding="utf-8") as f_json:
        json.dump(summary_payload, f_json, indent=4, default=_json_fallback)

    logging.info(
        f"Analisi comparativa QPU completata su {len(experiments)} esperimenti. "
        f"Salvata in {target_dir}:\n"
        f"  - {img1_path.name}\n"
        f"  - {img2_path.name}\n"
        f"  - {img3_path.name}\n"
        f"  - {comparison_csv_path.name}\n"
        f"  - {summary_json_path.name}"
    )
    return summary_payload


