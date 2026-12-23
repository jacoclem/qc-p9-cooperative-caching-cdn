import csv
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
from dwave.samplers import SimulatedAnnealingSampler

from src.bqm_builder import build_bqm
from src.ortools_solver import solve_instance_ortools
from src.parser import CachingInstance
from src.validator import validate_solution

DEFAULT_SA_RESULTS_DIR = Path("results/sa-result")


def solve_sa(
    bqm: Any,
    num_reads: int = 1000,
    num_sweeps: int = 1000,
    seed: Optional[int] = 42,
) -> Dict[str, Any]:
    """
    Risolve il BQM tramite Simulated Annealing classico (neal).
    Restituisce il SampleSet e il tempo di esecuzione in millisecondi.
    """
    sampler = SimulatedAnnealingSampler()

    t0 = time.perf_counter()
    sampleset = sampler.sample(
        bqm,
        num_reads=num_reads,
        num_sweeps=num_sweeps,
        seed=seed,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "sampleset": sampleset,
        "time_ms": elapsed_ms,
    }


def run_sa_baseline(
    instances: List[CachingInstance],
    gamma_cap: float = 10.0,
    gamma_rep: float = 15.0,
    slack_margin: Optional[int] = 3,
    num_reads: int = 1000,
    num_sweeps: int = 1000,
    seed: Optional[int] = 42,
    output_dir: Path = DEFAULT_SA_RESULTS_DIR,
    exp_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Esegue Simulated Annealing su tutte le istanze, filtra le soluzioni ammissibili
    tra i campioni restituiti, confronta con l'ottimo esatto e salva CSV, JSON e grafici.
    """
    target_dir = output_dir / exp_name if exp_name else output_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    for inst in instances:
        exact_res = solve_instance_ortools(inst)
        exact_obj = float(exact_res["exact_objective"])

        # Costruisce lo stesso identico BQM della QPU (nota: verifica la firma esatta di build_bqm)
        bqm, _ = build_bqm(
            inst,
            gamma_cap=gamma_cap,
            gamma_rep=gamma_rep,
            slack_margin=slack_margin,
        )

        res = solve_sa(
            bqm,
            num_reads=num_reads,
            num_sweeps=num_sweeps,
            seed=seed,
        )
        sampleset = res["sampleset"]

        # Valuta tutti i campioni restituiti tenendo traccia della frazione ammissibile e della migliore soluzione valida
        total_reads = 0
        feasible_reads = 0
        best_valid_val: Optional[Dict[str, Any]] = None
        best_valid_sol: Optional[Dict[str, int]] = None
        best_valid_obj = float("inf")

        for datum in sampleset.data(["sample", "energy", "num_occurrences"]):
            occ = int(datum.num_occurrences)
            total_reads += occ

            # Estrae solo le variabili decisionali x_{h}_{j} ignorando le slack
            sol_dict = {
                k: int(v) for k, v in datum.sample.items() if str(k).startswith("x_")
            }
            val = validate_solution(inst, sol_dict)

            if val["is_valid"]:
                feasible_reads += occ
                obj_val = float(val["objective_value"])
                if obj_val < best_valid_obj:
                    best_valid_obj = obj_val
                    best_valid_val = val
                    best_valid_sol = sol_dict

        feasible_reads_pct = (feasible_reads / total_reads * 100.0) if total_reads > 0 else 0.0
        is_valid = best_valid_val is not None

        sa_obj = best_valid_obj if is_valid else None
        abs_gap = max(0.0, sa_obj - exact_obj) if is_valid else None
        rel_gap_pct = (
            (abs_gap / abs(exact_obj)) * 100.0
            if (abs_gap is not None and abs(exact_obj) > 1e-9)
            else (0.0 if abs_gap is not None else None)
        )

        rec = {
            "instance_id": inst.id,
            "block": inst.block,
            "m": inst.m,
            "n": inst.n,
            "bqm_vars": len(bqm.variables),
            "num_reads": num_reads,
            "num_sweeps": num_sweeps,
            "is_valid": is_valid,
            "feasible_reads_pct": round(feasible_reads_pct, 4),
            "sa_objective": sa_obj,
            "exact_objective": exact_obj,
            "abs_gap": abs_gap,
            "rel_gap_pct": rel_gap_pct,
            "benefit_total": float(best_valid_val["benefit_total"]) if best_valid_val else None,
            "redundancy_total": float(best_valid_val["redundancy_total"]) if best_valid_val else None,
            "sa_time_ms": float(res["time_ms"]),
            "solution": best_valid_sol,
        }
        records.append(rec)

        gap_str = f"{rel_gap_pct:.2f}%" if rel_gap_pct is not None else "N/A"
        obj_str = f"{sa_obj:.1f}" if sa_obj is not None else "N/A"
        logging.info(
            f"[{inst.id} - Block {inst.block}] SA (r={num_reads}, s={num_sweeps}) | "
            f"obj={obj_str} (exact={exact_obj:.1f}, gap={gap_str}) | "
            f"feas_reads={feasible_reads_pct:.1f}% | time={res['time_ms']:.2f}ms"
        )

    # Riepilogo per blocco
    blocks = sorted({r["block"] for r in records})
    block_summary: List[Dict[str, Any]] = []
    for blk in blocks:
        blk_recs = [r for r in records if r["block"] == blk]
        exact_objs = [r["exact_objective"] for r in blk_recs]
        valid_objs = [r["sa_objective"] for r in blk_recs if r["is_valid"]]
        gaps = [r["rel_gap_pct"] for r in blk_recs if r["rel_gap_pct"] is not None]
        feas_reads = [r["feasible_reads_pct"] for r in blk_recs]
        times_ms = [r["sa_time_ms"] for r in blk_recs]
        inst_feas_pct = (sum(1 for r in blk_recs if r["is_valid"]) / len(blk_recs)) * 100.0

        block_summary.append(
            {
                "block": blk,
                "num_instances": len(blk_recs),
                "m": blk_recs[0]["m"],
                "n": blk_recs[0]["n"],
                "bqm_vars": blk_recs[0]["bqm_vars"],
                "instances_feasible_pct": round(inst_feas_pct, 2),
                "avg_feasible_reads_pct": round(float(np.mean(feas_reads)), 4),
                "std_feasible_reads_pct": round(float(np.std(feas_reads)), 4),
                "avg_exact_objective": round(float(np.mean(exact_objs)), 4),
                "std_exact_objective": round(float(np.std(exact_objs)), 4),
                "avg_sa_objective": round(float(np.mean(valid_objs)), 4) if valid_objs else None,
                "std_sa_objective": round(float(np.std(valid_objs)), 4) if valid_objs else None,
                "avg_rel_gap_pct": round(float(np.mean(gaps)), 4) if gaps else None,
                "std_rel_gap_pct": round(float(np.std(gaps)), 4) if gaps else None,
                "avg_sa_time_ms": round(float(np.mean(times_ms)), 4),
                "std_sa_time_ms": round(float(np.std(times_ms)), 4),
            }
        )

    # Salvataggio CSV istanze
    inst_fields = [
        "instance_id", "block", "m", "n", "bqm_vars", "num_reads", "num_sweeps",
        "is_valid", "feasible_reads_pct", "sa_objective", "exact_objective",
        "abs_gap", "rel_gap_pct", "benefit_total", "redundancy_total", "sa_time_ms",
    ]
    instances_csv = target_dir / "instances.csv"
    with instances_csv.open("w", encoding="utf-8", newline="") as f_inst:
        writer = csv.DictWriter(f_inst, fieldnames=inst_fields)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r[k] for k in inst_fields})

    # Salvataggio CSV blocchi
    blocks_csv = target_dir / "blocks_summary.csv"
    if block_summary:
        with blocks_csv.open("w", encoding="utf-8", newline="") as f_blk:
            writer = csv.DictWriter(f_blk, fieldnames=list(block_summary[0].keys()))
            writer.writeheader()
            writer.writerows(block_summary)

    # Salvataggio JSON completo
    json_path = target_dir / "metrics.json"
    payload = {
        "solver": f"Simulated Annealing (reads={num_reads}, sweeps={num_sweeps}, sm={slack_margin})",
        "block_summary": block_summary,
        "instances": records,
    }
    with json_path.open("w", encoding="utf-8") as f_json:
        json.dump(payload, f_json, indent=4)

    # Grafico comparativo per blocco (Obiettivo + Ammissibilità/Tempo)
    x_labels = [f"B{b['block']}\n({b['bqm_vars']} BQM)" for b in block_summary]
    x_pos = np.arange(len(block_summary))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8))

    exact_y = [b["avg_exact_objective"] for b in block_summary]
    exact_err = [b["std_exact_objective"] for b in block_summary]
    sa_y = [b["avg_sa_objective"] if b["avg_sa_objective"] is not None else np.nan for b in block_summary]
    sa_err = [b["std_sa_objective"] if b["std_sa_objective"] is not None else 0.0 for b in block_summary]

    ax1.errorbar(x_pos, exact_y, yerr=exact_err, fmt="-o", capsize=5, linewidth=2.2, color="#2ca02c", label="Ottimo Esatto (OR-Tools)")
    ax1.errorbar(x_pos, sa_y, yerr=sa_err, fmt="--s", capsize=5, linewidth=2.0, color="#9467bd", label=f"SA (sm={slack_margin})")
    ax1.set_title("Confronto Obiettivo per Blocco: SA vs Esatto", fontweight="bold")
    ax1.set_xticks(x_pos, x_labels)
    ax1.set_ylabel("Funzione Obiettivo (min)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="best")

    times_y = np.array([b["avg_sa_time_ms"] for b in block_summary], dtype=float)
    times_err = np.array([b["std_sa_time_ms"] for b in block_summary], dtype=float)
    ax2.bar(x_pos, times_y, yerr=[np.minimum(times_y, times_err), times_err], capsize=5, width=0.55, color="#9467bd", alpha=0.85, label="Tempo SA CPU (ms)")
    ax2.set_title("Tempo di Esecuzione Simulated Annealing (ms)", fontweight="bold")
    ax2.set_xticks(x_pos, x_labels)
    ax2.set_ylabel("Tempo (ms)")
    ax2.set_ylim(bottom=0)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="best")

    img_path = target_dir / "sa_benchmark.png"
    plt.tight_layout()
    plt.savefig(img_path, dpi=300)
    plt.close(fig)

    logging.info(
        f"Risultati Simulated Annealing salvati in {target_dir}: "
        f"{instances_csv.name}, {blocks_csv.name}, {json_path.name}, {img_path.name}"
    )
    return payload