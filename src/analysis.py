"""Analisi comparativa multi-solver (OR-Tools, Greedy, SA, Tabu Search, QPU) divisa per blocchi."""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np

DEFAULT_RESULTS_ROOT = Path("results")
DEFAULT_ANALYSIS_DIR = DEFAULT_RESULTS_ROOT / "analysis"


def _resolve_folder(folder_arg: str, results_root: Path = DEFAULT_RESULTS_ROOT) -> Path:
    """Risolve il percorso della cartella cercandola direttamente o sotto results/."""
    p = Path(folder_arg)
    if p.exists():
        return p
    candidate = results_root / folder_arg
    if candidate.exists():
        return candidate
    raise FileNotFoundError(
        f"Cartella non trovata: '{folder_arg}' (cercata anche in '{candidate}')"
    )


def _pick_first(row: Dict[str, Any], keys: List[str], default: Any = None) -> Any:
    """Restituisce il primo valore non-None trovato tra le chiavi candidate."""
    for k in keys:
        if k in row and row[k] is not None:
            return row[k]
    return default


def _load_normalized_block_summary(
    folder_arg: str,
    alias: Optional[str] = None,
    results_root: Path = DEFAULT_RESULTS_ROOT,
) -> Dict[str, Any]:
    """Carica blocks_summary.csv da una cartella e normalizza obiettivo, gap e tempo."""
    folder_path = _resolve_folder(folder_arg, results_root=results_root)
    blocks_csv = folder_path / "blocks_summary.csv"
    if not blocks_csv.exists():
        raise FileNotFoundError(f"File blocks_summary.csv non trovato in {folder_path}")

    blocks: Dict[int, Dict[str, Any]] = {}
    with blocks_csv.open("r", encoding="utf-8", newline="") as f_csv:
        for raw_row in csv.DictReader(f_csv):
            parsed: Dict[str, Any] = {}
            for k, v in raw_row.items():
                if v is None or v == "":
                    parsed[k] = None
                elif k in ("block", "num_instances", "m", "n", "num_logical_vars"):
                    parsed[k] = int(float(v))
                else:
                    try:
                        parsed[k] = float(v)
                    except ValueError:
                        parsed[k] = v

            blk = int(parsed["block"])
            is_ortools_only = (
                "avg_exact_objective" in parsed
                and "avg_greedy_objective" not in parsed
                and "avg_sa_objective" not in parsed
                and "avg_ts_objective" not in parsed
                and "avg_qpu_best_obj" not in parsed
            )

            avg_obj = _pick_first(
                parsed,
                [
                    "avg_qpu_best_obj",
                    "avg_ts_objective",
                    "avg_sa_objective",
                    "avg_greedy_objective",
                    "avg_exact_objective",
                ],
            )
            std_obj = _pick_first(
                parsed,
                [
                    "std_qpu_best_obj",
                    "std_ts_objective",
                    "std_sa_objective",
                    "std_greedy_objective",
                    "std_exact_objective",
                ],
                default=0.0,
            )

            avg_gap = _pick_first(parsed, ["avg_qpu_rel_gap_pct", "avg_rel_gap_pct"])
            std_gap = _pick_first(parsed, ["std_qpu_rel_gap_pct", "std_rel_gap_pct"], default=0.0)
            if avg_gap is None and is_ortools_only:
                avg_gap = 0.0
                std_gap = 0.0

            avg_time_ms = _pick_first(
                parsed,
                [
                    "avg_qpu_access_time_ms",
                    "avg_ts_time_ms",
                    "avg_sa_time_ms",
                    "avg_greedy_time_ms",
                    "avg_exact_time_ms",
                ],
            )
            std_time_ms = _pick_first(
                parsed,
                [
                    "std_qpu_access_time_ms",
                    "std_ts_time_ms",
                    "std_sa_time_ms",
                    "std_greedy_time_ms",
                    "std_exact_time_ms",
                ],
                default=0.0,
            )

            blocks[blk] = {
                "block": blk,
                "num_instances": parsed.get("num_instances"),
                "m": parsed.get("m"),
                "n": parsed.get("n"),
                "avg_objective": avg_obj,
                "std_objective": std_obj,
                "avg_rel_gap_pct": avg_gap,
                "std_rel_gap_pct": std_gap,
                "avg_time_ms": avg_time_ms,
                "std_time_ms": std_time_ms,
            }

    return {
        "label": alias if alias else folder_path.name,
        "folder": str(folder_path),
        "blocks": blocks,
    }


def run_analysis(
    folders: List[str],
    alias_folders: Optional[List[str]] = None,
    exp_name: Optional[str] = None,
    results_root: Path = DEFAULT_RESULTS_ROOT,
) -> Dict[str, Any]:
    """
    Confronta le cartelle specificate generando tabella complessiva e grafici
    su best soluzione, gap dall'ottimo e tempo di esecuzione divisi nei 5 blocchi.
    """
    if not folders:
        raise ValueError("Specificare almeno una cartella tramite --folders.")

    if alias_folders and len(alias_folders) != len(folders):
        raise ValueError(
            f"Il numero di --alias-folders ({len(alias_folders)}) deve coincidere "
            f"con il numero di --folders ({len(folders)})."
        )

    experiments = [
        _load_normalized_block_summary(
            folder_arg=f,
            alias=alias_folders[i] if alias_folders else None,
            results_root=results_root,
        )
        for i, f in enumerate(folders)
    ]

    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_name = exp_name if exp_name else f"comparison_{timestamp_str}"
    target_dir = DEFAULT_ANALYSIS_DIR / out_name
    target_dir.mkdir(parents=True, exist_ok=True)

    all_blocks = sorted({blk for exp in experiments for blk in exp["blocks"].keys()})
    x_pos = np.arange(len(all_blocks))
    x_labels = []
    for blk in all_blocks:
        sample = next((exp["blocks"][blk] for exp in experiments if blk in exp["blocks"]), None)
        if sample and sample.get("m") is not None and sample.get("n") is not None:
            x_labels.append(f"Blocco {blk}\n({sample['m']}x{sample['n']})")
        else:
            x_labels.append(f"Blocco {blk}")

    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]

    # 1. Grafico Best Soluzione per blocco
    fig1, ax1 = plt.subplots(figsize=(9.5, 5.2))
    for idx, exp in enumerate(experiments):
        color = palette[idx % len(palette)]
        marker = markers[idx % len(markers)]
        y = [
            exp["blocks"][b]["avg_objective"]
            if b in exp["blocks"] and exp["blocks"][b]["avg_objective"] is not None
            else np.nan
            for b in all_blocks
        ]
        yerr = [
            exp["blocks"][b]["std_objective"]
            if b in exp["blocks"] and exp["blocks"][b]["std_objective"] is not None
            else 0.0
            for b in all_blocks
        ]
        ax1.errorbar(
            x_pos, y, yerr=yerr, fmt=f"-{marker}", capsize=4, linewidth=2.0,
            color=color, label=exp["label"],
        )
    ax1.set_title("Confronto Best Soluzione per Blocco", fontweight="bold", pad=12)
    ax1.set_xticks(x_pos, x_labels)
    ax1.set_ylabel("Funzione Obiettivo (Minimizzazione)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=min(len(experiments), 3),
        frameon=True,
        fontsize=9,
    )
    fig1.tight_layout()
    img1 = target_dir / "1_best_objective_by_block.png"
    fig1.savefig(img1, dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # 2. Grafico Gap dall'Ottimo (%) per blocco
    fig2, ax2 = plt.subplots(figsize=(9.5, 5.2))
    for idx, exp in enumerate(experiments):
        color = palette[idx % len(palette)]
        marker = markers[idx % len(markers)]
        y = [
            exp["blocks"][b]["avg_rel_gap_pct"]
            if b in exp["blocks"] and exp["blocks"][b]["avg_rel_gap_pct"] is not None
            else np.nan
            for b in all_blocks
        ]
        yerr = [
            exp["blocks"][b]["std_rel_gap_pct"]
            if b in exp["blocks"] and exp["blocks"][b]["std_rel_gap_pct"] is not None
            else 0.0
            for b in all_blocks
        ]
        ax2.errorbar(
            x_pos, y, yerr=yerr, fmt=f"-{marker}", capsize=4, linewidth=2.0,
            color=color, label=exp["label"],
        )
    ax2.set_title("Confronto Gap Relativo dall'Ottimo per Blocco (%)", fontweight="bold", pad=12)
    ax2.set_xticks(x_pos, x_labels)
    ax2.set_ylabel("Gap Relativo (%)")
    ax2.set_ylim(bottom=0)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=min(len(experiments), 3),
        frameon=True,
        fontsize=9,
    )
    fig2.tight_layout()
    img2 = target_dir / "2_gap_from_optimum_by_block.png"
    fig2.savefig(img2, dpi=300, bbox_inches="tight")
    plt.close(fig2)

    # 3. Grafico Tempo di Esecuzione (ms) per blocco
    fig3, ax3 = plt.subplots(figsize=(10.0, 5.2))
    num_series = len(experiments)
    bar_w = 0.78 / num_series
    offsets = (np.arange(num_series) - (num_series - 1) / 2.0) * bar_w

    for idx, exp in enumerate(experiments):
        color = palette[idx % len(palette)]
        y = np.array(
            [
                exp["blocks"][b]["avg_time_ms"]
                if b in exp["blocks"] and exp["blocks"][b]["avg_time_ms"] is not None
                else 0.0
                for b in all_blocks
            ],
            dtype=float,
        )
        yerr = np.array(
            [
                exp["blocks"][b]["std_time_ms"]
                if b in exp["blocks"] and exp["blocks"][b]["std_time_ms"] is not None
                else 0.0
                for b in all_blocks
            ],
            dtype=float,
        )
        ax3.bar(
            x_pos + offsets[idx],
            y,
            width=bar_w,
            yerr=[np.minimum(y, yerr), yerr],
            capsize=3,
            color=color,
            alpha=0.88,
            label=exp["label"],
        )
    ax3.set_yscale("log")
    ax3.set_title("Confronto Tempo di Esecuzione per Blocco (ms, scala log)", fontweight="bold", pad=12)
    ax3.set_xticks(x_pos, x_labels)
    ax3.set_ylabel("Tempo (ms, scala log)")
    ax3.grid(True, which="both", axis="y", linestyle="--", alpha=0.4)
    ax3.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=min(len(experiments), 3),
        frameon=True,
        fontsize=9,
    )
    fig3.tight_layout()
    img3 = target_dir / "3_execution_time_by_block.png"
    fig3.savefig(img3, dpi=300, bbox_inches="tight")
    plt.close(fig3)

    # Tabella complessiva CSV
    table_rows: List[Dict[str, Any]] = []
    for exp in experiments:
        for blk in all_blocks:
            if blk in exp["blocks"]:
                table_rows.append({"experiment": exp["label"], **exp["blocks"][blk]})

    csv_path = target_dir / "comparison_table.csv"
    if table_rows:
        with csv_path.open("w", encoding="utf-8", newline="") as f_csv:
            writer = csv.DictWriter(f_csv, fieldnames=list(table_rows[0].keys()))
            writer.writeheader()
            writer.writerows(table_rows)

    json_path = target_dir / "comparison_summary.json"
    payload = {
        "analysis_name": out_name,
        "timestamp": timestamp_str,
        "experiments": experiments,
        "generated_plots": [img1.name, img2.name, img3.name],
    }
    with json_path.open("w", encoding="utf-8") as f_json:
        json.dump(payload, f_json, indent=4)

    logging.info(
        f"Analisi comparativa completata ({len(experiments)} cartelle). Salvata in {target_dir}:\n"
        f"  - {csv_path.name}\n"
        f"  - {json_path.name}\n"
        f"  - {img1.name}\n"
        f"  - {img2.name}\n"
        f"  - {img3.name}"
    )
    return payload
