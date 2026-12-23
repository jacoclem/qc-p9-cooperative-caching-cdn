import csv
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from src.ortools_solver import solve_instance_ortools
from src.parser import CachingInstance
from src.validator import validate_solution

DEFAULT_GREEDY_RESULTS_DIR = Path("results/greedy-result")

def solve_greedy(instance: Dict[str, Any], strategy: str = "ratio") -> Dict[str, Any]:
    """
    Solutore tramite euristica Greedy costruttiva a 2 fasi (ammissibilità + espansione)
    che tiene conto delle penalità di ridondanza delta_{h,k,j}.
    """
    t0 = time.perf_counter()

    K = instance["K"]                # Lista capacità dei server h
    R = instance["R"]                # Numero minimo di repliche per contenuto j
    sizes = instance["sizes"]        # Lista dimensioni dei contenuti j
    benefits = instance["benefits"]  # Matrice b[h][j]
    neighbors = instance.get("N", [])
    delta = instance.get("delta", {})

    num_servers = len(K)
    num_items = len(sizes)

    # Lista di adiacenza per calcolare rapidamente la penalità marginale
    adj: List[List[int]] = [[] for _ in range(num_servers)]
    for h, k in neighbors:
        adj[h].append(k)
        adj[k].append(h)

    def _get_delta(u: int, v: int, j: int) -> float:
        if isinstance(delta, dict):
            if u > v:
                u, v = v, u
            return float(delta.get((u, v, j), 0.0))
        return float(delta[u][v][j])

    x = [[0] * num_items for _ in range(num_servers)]
    used_cap = [0] * num_servers
    copies = [0] * num_items

    def _net_gain(h: int, j: int) -> float:
        penalty = sum(_get_delta(h, k, j) for k in adj[h] if x[k][j] == 1)
        return float(benefits[h][j]) - penalty

    # Fase 1: Copertura minima (garantire copies[j] >= R[j] per ogni contenuto)
    while any(copies[j] < R[j] for j in range(num_items)):
        best_cand = None
        for j in range(num_items):
            if copies[j] >= R[j]:
                continue
            for h in range(num_servers):
                if x[h][j] == 0 and used_cap[h] + sizes[j] <= K[h]:
                    gain = _net_gain(h, j)
                    score = (gain / sizes[j]) if strategy == "ratio" else gain
                    cand = (score, gain, h, j)
                    if best_cand is None or cand > best_cand:
                        best_cand = cand
        if best_cand is None:
            break
        _, _, h_best, j_best = best_cand
        x[h_best][j_best] = 1
        used_cap[h_best] += sizes[j_best]
        copies[j_best] += 1

    # Fase 2: Espansione sulla capacità residua finché il guadagno marginale netto è positivo
    while True:
        best_cand = None
        for h in range(num_servers):
            for j in range(num_items):
                if x[h][j] == 0 and used_cap[h] + sizes[j] <= K[h]:
                    gain = _net_gain(h, j)
                    if gain > 0:
                        score = (gain / sizes[j]) if strategy == "ratio" else gain
                        cand = (score, gain, h, j)
                        if best_cand is None or cand > best_cand:
                            best_cand = cand
        if best_cand is None:
            break
        _, _, h_best, j_best = best_cand
        x[h_best][j_best] = 1
        used_cap[h_best] += sizes[j_best]
        copies[j_best] += 1

    solution: Dict[Tuple[int, int], int] = {
        (h, j): x[h][j] for h in range(num_servers) for j in range(num_items)
    }

    total_benefit = sum(
        benefits[h][j] * x[h][j]
        for h in range(num_servers)
        for j in range(num_items)
    )
    total_penalty = sum(
        _get_delta(h, k, j)
        for h, k in neighbors
        for j in range(num_items)
        if x[h][j] == 1 and x[k][j] == 1
    )
    objective = -(total_benefit - total_penalty)
    feasible = all(used_cap[h] <= K[h] for h in range(num_servers)) and all(
        copies[j] >= R[j] for j in range(num_items)
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "solution": solution,
        "objective": objective,
        "feasible": feasible,
        "time_ms": elapsed_ms,
        "strategy": strategy,
    }


def run_greedy_baseline(
    instances: List[CachingInstance],
    strategy: str = "ratio",
    output_dir: Path = DEFAULT_GREEDY_RESULTS_DIR,
    exp_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Esegue il solver Greedy su tutte le istanze, confronta con l'ottimo esatto e salva CSV, JSON e grafici."""
    target_dir = output_dir / exp_name if exp_name else output_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    for inst in instances:
        exact_res = solve_instance_ortools(inst)
        exact_obj = float(exact_res["exact_objective"])

        greedy_inst = {
            "K": inst.K,
            "R": inst.r,
            "sizes": inst.sigma,
            "benefits": inst.b,
            "N": inst.N,
            "delta": inst.delta,
        }
        res = solve_greedy(greedy_inst, strategy=strategy)
        sol_dict = {f"x_{h}_{j}": v for (h, j), v in res["solution"].items()}
        val = validate_solution(inst, sol_dict)

        greedy_obj = float(val["objective_value"])
        is_valid = bool(val["is_valid"])
        abs_gap = max(0.0, greedy_obj - exact_obj) if is_valid else None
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
            "strategy": strategy,
            "is_valid": is_valid,
            "greedy_objective": greedy_obj,
            "exact_objective": exact_obj,
            "abs_gap": abs_gap,
            "rel_gap_pct": rel_gap_pct,
            "benefit_total": float(val["benefit_total"]),
            "redundancy_total": float(val["redundancy_total"]),
            "capacity_violations": int(val["capacity_violations"]),
            "replication_violations": int(val["replication_violations"]),
            "greedy_time_ms": float(res["time_ms"]),
            "solution": sol_dict,
        }
        records.append(rec)

        gap_str = f"{rel_gap_pct:.2f}%" if rel_gap_pct is not None else "N/A"
        logging.info(
            f"[{inst.id} - Block {inst.block}] Greedy ({strategy}) | "
            f"obj={greedy_obj:.1f} (exact={exact_obj:.1f}, gap={gap_str}) | "
            f"valid={is_valid} | time={res['time_ms']:.3f}ms"
        )

    # Riepilogo per blocco
    blocks = sorted({r["block"] for r in records})
    block_summary: List[Dict[str, Any]] = []
    for blk in blocks:
        blk_recs = [r for r in records if r["block"] == blk]
        exact_objs = [r["exact_objective"] for r in blk_recs]
        valid_objs = [r["greedy_objective"] for r in blk_recs if r["is_valid"]]
        gaps = [r["rel_gap_pct"] for r in blk_recs if r["rel_gap_pct"] is not None]
        times_ms = [r["greedy_time_ms"] for r in blk_recs]
        feas_pct = (sum(1 for r in blk_recs if r["is_valid"]) / len(blk_recs)) * 100.0

        block_summary.append(
            {
                "block": blk,
                "num_instances": len(blk_recs),
                "m": blk_recs[0]["m"],
                "n": blk_recs[0]["n"],
                "feasible_pct": round(feas_pct, 2),
                "avg_exact_objective": round(float(np.mean(exact_objs)), 4),
                "std_exact_objective": round(float(np.std(exact_objs)), 4),
                "avg_greedy_objective": round(float(np.mean(valid_objs)), 4) if valid_objs else None,
                "std_greedy_objective": round(float(np.std(valid_objs)), 4) if valid_objs else None,
                "avg_rel_gap_pct": round(float(np.mean(gaps)), 4) if gaps else None,
                "std_rel_gap_pct": round(float(np.std(gaps)), 4) if gaps else None,
                "avg_greedy_time_ms": round(float(np.mean(times_ms)), 4),
                "std_greedy_time_ms": round(float(np.std(times_ms)), 4),
            }
        )

    # Salvataggio CSV istanze
    inst_fields = [
        "instance_id", "block", "m", "n", "strategy", "is_valid",
        "greedy_objective", "exact_objective", "abs_gap", "rel_gap_pct",
        "benefit_total", "redundancy_total", "capacity_violations",
        "replication_violations", "greedy_time_ms",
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
        "solver": f"Greedy ({strategy})",
        "block_summary": block_summary,
        "instances": records,
    }
    with json_path.open("w", encoding="utf-8") as f_json:
        json.dump(payload, f_json, indent=4)

    # Grafico comparativo per blocco
    x_labels = [f"B{b['block']}\n({b['m']}x{b['n']})" for b in block_summary]
    x_pos = np.arange(len(block_summary))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))

    exact_y = [b["avg_exact_objective"] for b in block_summary]
    exact_err = [b["std_exact_objective"] for b in block_summary]
    greedy_y = [b["avg_greedy_objective"] if b["avg_greedy_objective"] is not None else np.nan for b in block_summary]
    greedy_err = [b["std_greedy_objective"] if b["std_greedy_objective"] is not None else 0.0 for b in block_summary]

    ax1.errorbar(x_pos, exact_y, yerr=exact_err, fmt="-o", capsize=5, linewidth=2.2, color="#2ca02c", label="Ottimo Esatto (OR-Tools)")
    ax1.errorbar(x_pos, greedy_y, yerr=greedy_err, fmt="--s", capsize=5, linewidth=2.0, color="#ff7f0e", label="Greedy (ammissibili)")
    ax1.set_title("Confronto Obiettivo per Blocco: Greedy vs Esatto", fontweight="bold")
    ax1.set_xticks(x_pos, x_labels)
    ax1.set_ylabel("Funzione Obiettivo (min)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="best")

    times_y = np.array([b["avg_greedy_time_ms"] for b in block_summary], dtype=float)
    times_err = np.array([b["std_greedy_time_ms"] for b in block_summary], dtype=float)
    ax2.bar(x_pos, times_y, yerr=[np.minimum(times_y, times_err), times_err], capsize=5, width=0.55, color="#1f77b4", alpha=0.85, label="Tempo Greedy (ms)")
    ax2.set_title("Tempo di Esecuzione Greedy per Blocco", fontweight="bold")
    ax2.set_xticks(x_pos, x_labels)
    ax2.set_ylabel("Tempo (ms)")
    ax2.set_ylim(bottom=0)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="best")

    img_path = target_dir / "greedy_benchmark.png"
    plt.tight_layout()
    plt.savefig(img_path, dpi=300)
    plt.close(fig)

    logging.info(
        f"Risultati Greedy salvati in {target_dir}: "
        f"{instances_csv.name}, {blocks_csv.name}, {json_path.name}, {img_path.name}"
    )
    return payload