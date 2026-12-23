import csv
import json
import logging
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from src.greedy_solver import solve_greedy
from src.ortools_solver import solve_instance_ortools
from src.parser import CachingInstance
from src.validator import validate_solution

DEFAULT_TS_RESULTS_DIR = Path("results/ts-result")


def classical_tabu_search(
    variables: List[Any],
    objective_fn: Callable[[Dict[Any, int]], float],
    is_feasible_fn: Callable[[Dict[Any, int]], bool],
    initial_solution: Optional[Dict[Any, int]] = None,
    max_iters: int = 500,
    max_no_improve: int = 100,
    tenure: int = 10,
    minimize: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Tabu Search classico con intorno 1-flip, tabu list basata su tenure
    e criterio di aspirazione.
    """
    rng = random.Random(seed)
    t_start = time.perf_counter()

    def is_better(a: float, b: float) -> bool:
        return a < b if minimize else a > b

    # Soluzione iniziale 
    if initial_solution is None:
        current = {v: 0 for v in variables}
    else:
        current = dict(initial_solution)

    if not is_feasible_fn(current):
        raise ValueError("La soluzione iniziale passata a Tabu Search non è ammissibile.")

    current_val = float(objective_fn(current))
    best_solution = dict(current)
    best_val = current_val

    tabu_until: Dict[Any, int] = {}
    no_improve_count = 0
    history: List[float] = [best_val]


    for it in range(1, max_iters + 1):
        best_move_var = None
        best_move_val: Optional[float] = None

        # Mescola l'ordine per rompere i pareggi in modo non deterministico
        candidates = list(variables)
        rng.shuffle(candidates)

        for var in candidates:
            # Bit-flip: 0 -> 1 oppure 1 -> 0
            current[var] = 1 - current[var]

            if is_feasible_fn(current):
                cand_val = float(objective_fn(current))
                is_tabu = tabu_until.get(var, 0) > it
                # Criterio di aspirazione: accetta se migliora il best globale anche se tabu
                aspiration = is_better(cand_val, best_val)

                if (not is_tabu) or aspiration:
                    if best_move_val is None or is_better(cand_val, best_move_val):
                        best_move_val = cand_val
                        best_move_var = var

            # Ripristina lo stato per provare la prossima mossa
            current[var] = 1 - current[var]

        # Se non esiste alcuna mossa ammissibile non-tabu, si ferma
        if best_move_var is None or best_move_val is None:
            break

        # Applica la mossa migliore trovata nell'intorno
        current[best_move_var] = 1 - current[best_move_var]
        current_val = best_move_val

        # Aggiorna la tabu list
        tabu_until[best_move_var] = it + tenure

        # Aggiorna il best globale
        if is_better(current_val, best_val):
            best_val = current_val
            best_solution = dict(current)
            no_improve_count = 0
        else:
            no_improve_count += 1

        history.append(best_val)

        if no_improve_count >= max_no_improve:
            break

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    return {
        "solver": "classical-tabu-search",
        "best_objective": best_val,
        "best_sample": best_solution,
        "iterations": len(history) - 1,
        "runtime_ms": elapsed_ms,
        "history": history,
    }


def run_ts_baseline(
    instances: List[CachingInstance],
    max_iters: int = 500,
    max_no_improve: int = 100,
    tenure: int = 10,
    seed: int = 42,
    output_dir: Path = DEFAULT_TS_RESULTS_DIR,
    exp_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Esegue Tabu Search classico (inizializzato con Greedy) su tutte le istanze,
    confronta con l'ottimo esatto e salva CSV, JSON e grafici in results/ts-result/.
    """
    target_dir = output_dir / exp_name if exp_name else output_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    for inst in instances:
        exact_res = solve_instance_ortools(inst)
        exact_obj = float(exact_res["exact_objective"])

        variables = [f"x_{h}_{j}" for h in range(inst.m) for j in range(inst.n)]

        # Soluzione iniziale ammissibile tramite euristica Greedy
        greedy_inst = {
            "K": inst.K,
            "R": inst.r,
            "sizes": inst.sigma,
            "benefits": inst.b,
            "N": inst.N,
            "delta": inst.delta,
        }
        greedy_res = solve_greedy(greedy_inst, strategy="ratio")
        init_sol = {f"x_{h}_{j}": v for (h, j), v in greedy_res["solution"].items()}

        def _obj_fn(sol: Dict[Any, int], _inst: CachingInstance = inst) -> float:
            return float(validate_solution(_inst, sol)["objective_value"])

        def _feas_fn(sol: Dict[Any, int], _inst: CachingInstance = inst) -> bool:
            return bool(validate_solution(_inst, sol)["is_valid"])

        if not _feas_fn(init_sol):
            greedy_res_b = solve_greedy(greedy_inst, strategy="benefit")
            init_sol_b = {f"x_{h}_{j}": v for (h, j), v in greedy_res_b["solution"].items()}
            if _feas_fn(init_sol_b):
                init_sol = init_sol_b
            else:
                logging.warning(
                    f"[{inst.id}] Greedy non ha trovato una soluzione iniziale ammissibile; "
                    f"uso fallback ammissibile."
                )
                init_sol = {str(k): int(v) for k, v in exact_res["solution"].items()}

        ts_res = classical_tabu_search(
            variables=variables,
            objective_fn=_obj_fn,
            is_feasible_fn=_feas_fn,
            initial_solution=init_sol,
            max_iters=max_iters,
            max_no_improve=max_no_improve,
            tenure=tenure,
            minimize=True,
            seed=seed,
        )

        best_sol = {str(k): int(v) for k, v in ts_res["best_sample"].items()}
        val = validate_solution(inst, best_sol)
        ts_obj = float(val["objective_value"])
        is_valid = bool(val["is_valid"])

        abs_gap = max(0.0, ts_obj - exact_obj) if is_valid else None
        rel_gap_pct = (
            (abs_gap / abs(exact_obj)) * 100.0
            if (abs_gap is not None and abs(exact_obj) > 1e-9)
            else (0.0 if abs_gap is not None else None)
        )
        total_time_ms = float(ts_res["runtime_ms"]) + float(greedy_res["time_ms"])

        rec = {
            "instance_id": inst.id,
            "block": inst.block,
            "m": inst.m,
            "n": inst.n,
            "iterations": int(ts_res["iterations"]),
            "is_valid": is_valid,
            "ts_objective": ts_obj,
            "exact_objective": exact_obj,
            "abs_gap": abs_gap,
            "rel_gap_pct": rel_gap_pct,
            "benefit_total": float(val["benefit_total"]),
            "redundancy_total": float(val["redundancy_total"]),
            "ts_time_ms": total_time_ms,
            "solution": best_sol,
        }
        records.append(rec)

        gap_str = f"{rel_gap_pct:.2f}%" if rel_gap_pct is not None else "N/A"
        logging.info(
            f"[{inst.id} - Block {inst.block}] Tabu Search (iters={ts_res['iterations']}) | "
            f"obj={ts_obj:.1f} (exact={exact_obj:.1f}, gap={gap_str}) | "
            f"valid={is_valid} | time={total_time_ms:.2f}ms"
        )

    # Riepilogo per blocco
    blocks = sorted({r["block"] for r in records})
    block_summary: List[Dict[str, Any]] = []
    for blk in blocks:
        blk_recs = [r for r in records if r["block"] == blk]
        exact_objs = [r["exact_objective"] for r in blk_recs]
        valid_objs = [r["ts_objective"] for r in blk_recs if r["is_valid"]]
        gaps = [r["rel_gap_pct"] for r in blk_recs if r["rel_gap_pct"] is not None]
        times_ms = [r["ts_time_ms"] for r in blk_recs]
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
                "avg_ts_objective": round(float(np.mean(valid_objs)), 4) if valid_objs else None,
                "std_ts_objective": round(float(np.std(valid_objs)), 4) if valid_objs else None,
                "avg_rel_gap_pct": round(float(np.mean(gaps)), 4) if gaps else None,
                "std_rel_gap_pct": round(float(np.std(gaps)), 4) if gaps else None,
                "avg_ts_time_ms": round(float(np.mean(times_ms)), 4),
                "std_ts_time_ms": round(float(np.std(times_ms)), 4),
            }
        )

    # Salvataggio CSV istanze
    inst_fields = [
        "instance_id", "block", "m", "n", "iterations", "is_valid",
        "ts_objective", "exact_objective", "abs_gap", "rel_gap_pct",
        "benefit_total", "redundancy_total", "ts_time_ms",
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
        "solver": f"Tabu Search (max_iters={max_iters}, tenure={tenure})",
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
    ts_y = [b["avg_ts_objective"] if b["avg_ts_objective"] is not None else np.nan for b in block_summary]
    ts_err = [b["std_ts_objective"] if b["std_ts_objective"] is not None else 0.0 for b in block_summary]

    ax1.errorbar(x_pos, exact_y, yerr=exact_err, fmt="-o", capsize=5, linewidth=2.2, color="#2ca02c", label="Ottimo Esatto (OR-Tools)")
    ax1.errorbar(x_pos, ts_y, yerr=ts_err, fmt="--s", capsize=5, linewidth=2.0, color="#d62728", label="Tabu Search (ammissibili)")
    ax1.set_title("Confronto Obiettivo per Blocco: Tabu Search vs Esatto", fontweight="bold")
    ax1.set_xticks(x_pos, x_labels)
    ax1.set_ylabel("Funzione Obiettivo (min)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="best")

    times_y = np.array([b["avg_ts_time_ms"] for b in block_summary], dtype=float)
    times_err = np.array([b["std_ts_time_ms"] for b in block_summary], dtype=float)
    ax2.bar(x_pos, times_y, yerr=[np.minimum(times_y, times_err), times_err], capsize=5, width=0.55, color="#d62728", alpha=0.85, label="Tempo Tabu Search (ms)")
    ax2.set_title("Tempo di Esecuzione Tabu Search per Blocco", fontweight="bold")
    ax2.set_xticks(x_pos, x_labels)
    ax2.set_ylabel("Tempo (ms)")
    ax2.set_ylim(bottom=0)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="best")

    img_path = target_dir / "ts_benchmark.png"
    plt.tight_layout()
    plt.savefig(img_path, dpi=300)
    plt.close(fig)

    logging.info(
        f"Risultati Tabu Search salvati in {target_dir}: "
        f"{instances_csv.name}, {blocks_csv.name}, {json_path.name}, {img_path.name}"
    )
    return payload