"""Main entry point for Cooperative Caching in CDN experiments."""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict

from dwave.samplers import SimulatedAnnealingSampler

from src.bqm_builder import build_bqm
from src.parser import (
    CachingInstance,
    load_instance_by_id,
    load_instances,
    load_instances_by_block,
)
from src.validator import validate_solution
from src.tuning import run_tuning
from src.sweep_search import run_sweep_search
from src.analysis import run_analysis
from src.embedding import compute_and_save_embeddings, run_qpu_probe
from src.greedy_solver import run_greedy_baseline
from src.ortools_solver import run_ortools_baseline
from src.sa_solver import run_sa_baseline
from src.ts_solver import run_ts_baseline
from src.qpu_solver import (
    load_and_show_inspector,
    run_qpu_benchmark,
    run_qpu_dry_run,
    run_qpu_result_analysis,
)

HELP_TEXT = """\
------------------------------------------------------------------------------------
USE:
  python main.py [mode] [options]

MODE:
  --tuning-test          Run automated grid search for Lagrange multipliers (gamma_cap, gamma_rep)
  --sweep-test           Run performance benchmark curve across different num_sweeps values
  --compute-embeddings   Compute and save minor embeddings on the QPU topology for the loaded instances
  --qpu-probe            Run a single-instance test on QPU using the saved embedding and inspect broken chains
  --qpu-dry-run          Compute and print BQM, embedding, chain_strength, and time estimates without calling D-Wave
  --qpu-benchmark        Run the full benchmark on D-Wave QPU, saving metrics, raw samples, and plots to results/qpu-results/
  --qpu-result-analysis  Compare results across multiple QPU runs and save comparative plots to results/qpu-results/analysis/
  --analysis             Compare any solver folders (--folders, --alias-folders) without auto-loading exact solver
  --load-inspector DIR   Reopen dwave-inspector offline from a saved benchmark folder in results/qpu-results/
  CLASSIC SOLVER
    --ortools              Run classical exact baseline (OR-Tools CP-SAT), saving results to results/ortools-result/
    --greedy               Run classical greedy heuristic baseline, saving results to results/greedy-result/
    --sa                   Run classical Simulated Annealing baseline, saving results to results/sa-result/
    --ts                   Run classical Tabu Search baseline, saving results to results/ts-result/

OPTIONS:
  --load-by-id ID        Load a single instance by its ID (e.g., P09-00)
  --load-by-block {1..5} Load all instances belonging to a specific block (1..5)
  --gamma-cap FLOAT      Lagrange multiplier for server capacity constraints (default: 10.0)
  --gamma-rep FLOAT      Lagrange multiplier for content replication constraints (default: 15.0)
  --slack-margin INT     Margin for capacity lower bound lb = max(0, K[h] - slack_margin) (default: None -> lb=0)
  --num-reads INT        Number of reads/samples per instance (default: 100)
  --num-sweeps INT       Number of sweeps per read for Simulated Annealing (default: 1000)
  --gamma-values F [...] List of gamma values to test in grid search (default: 5 10 15 20 30 50)
  --sweep-values I [...] List of num_sweeps values to test in sweep search (default: 1000 5000 10000 20000)
  --compare-sa           When used with --ortools, also run Simulated Annealing and compare against exact optima
  --solver NAME          D-Wave QPU solver name (default: Advantage2_system1)
  --embeddings-dir DIR   Folder path to save/load precomputed embeddings (default: embeddings)
  --chain-strength FLOAT QPU chain_strength value (default: None -> auto uniform_torque_compensation)
  --prefactor FLOAT      Prefactor for automatic chain_strength via uniform_torque_compensation (default: 0.5)
  --annealing-time US    Annealing time per read in microseconds on QPU (default: QPU default ~20 us)
  --inspector            Open dwave-inspector at the end of the QPU run
  --folders DIR [...]    List of folder names/paths to compare with --analysis or --qpu-result-analysis
  --alias-folders A [..] Optional display aliases matching --folders order for cleaner plots
  --exp-name NAME        Experiment label for output subfolders
  --output PATH          Output path for the JSON metrics report (default: results/tuning-results/sa_tuning_metrics.json)
"""

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for the solver pipeline."""
    parser = argparse.ArgumentParser(
        description="Solver for the Cooperative Caching in CDN problem (P09).",
        add_help=False,
    )
    parser.add_argument(
        "-h",
        "--help",
        action="store_true",
        help="Show this help message and exit.",
    )

    group_loader = parser.add_mutually_exclusive_group()
    group_loader.add_argument(
        "--load-by-id",
        type=str,
        help="Load a single instance by its ID (e.g., P09-00).",
    )
    group_loader.add_argument(
        "--load-by-block",
        type=int,
        choices=[1, 2, 3, 4, 5],
        help="Load all instances belonging to a specific block (1..5).",
    )

    parser.add_argument(
        "--gamma-cap",
        type=float,
        default=10.0,
        help="Lagrange multiplier for server capacity constraints (default: 10.0).",
    )
    parser.add_argument(
        "--gamma-rep",
        type=float,
        default=15.0,
        help="Lagrange multiplier for content replication constraints (default: 15.0).",
    )
    parser.add_argument(
        "--slack-margin",
        type=int,
        default=None,
        help="Margine per il lower bound del vincolo di capacità: lb = max(0, K[h] - slack_margin). Riduce le variabili slack (default: None -> lb=0).",
    )
    parser.add_argument(
        "--num-reads",
        type=int,
        default=100,
        help="Number of reads/samples per instance (default: 100).",
    )
    parser.add_argument(
        "--num-sweeps",
        type=int,
        default=1000,
        help="Number of sweeps per read for Simulated Annealing.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/tuning-results/sa_tuning_metrics.json",
        help="Output path for the JSON metrics report.",
    )
    group_mode = parser.add_mutually_exclusive_group()
    group_mode.add_argument(
        "--tuning-test",
        action="store_true",
        help="Run automated grid search for Lagrange multipliers.",
    )
    group_mode.add_argument(
        "--sweep-test",
        action="store_true",
        help="Run performance benchmark curve across different num_sweeps values.",
    )
    group_mode.add_argument(
        "--ortools",
        "--exact-solver",
        dest="ortools",
        action="store_true",
        help="Run classical exact baseline (OR-Tools CP-SAT) saving results to results/ortools-results/.",
    )
    group_mode.add_argument(
        "--greedy",
        action="store_true",
        help="Run classical greedy heuristic baseline.",
    )
    group_mode.add_argument(
        "--sa",
        action="store_true",
        help="Run classical Simulated Annealing baseline saving results to results/sa-result/.",
    )
    group_mode.add_argument(
        "--ts",
        action="store_true",
        help="Run classical Tabu Search baseline saving results to results/ts-result/.",
    )
    parser.add_argument(
        "--compare-sa",
        action="store_true",
        help="When used with --ortools, also run Simulated Annealing and compare against exact optima.",
    )
    parser.add_argument(
        "--gamma-values",
        type=float,
        nargs="+",
        default=[5.0, 10.0, 15.0, 20.0, 30.0, 50.0],
        help="List of gamma values to test in grid search (default: 5 10 15 20 30 50).",
    )
    parser.add_argument(
        "--sweep-values",
        type=int,
        nargs="+",
        default=None,
        help="List of num_sweeps values to test in sweep search (default: 1000 5000 10000 20000).",
    )
    parser.add_argument(
        "--exp-name",
        type=str,
        default=None,
        help="Experiment label (creates folder <exp-name> inside results/tuning-results/ or results/sweep-results/).",
    )
    #Embedding
    # Embedding & QPU Probe
    parser.add_argument(
        "--compute-embeddings",
        action="store_true",
        help="Calcola e salva i minor embedding sulla topologia della QPU per le istanze caricate",
    )
    parser.add_argument(
        "--qpu-probe",
        action="store_true",
        help="Esegue una run di prova su QPU usando l'embedding salvato",
    )
    parser.add_argument(
        "--solver",
        type=str,
        default="Advantage2_system1",
        help="Nome del solver QPU D-Wave (default: Advantage2_system1)",
    )
    parser.add_argument(
        "--embeddings-dir",
        type=Path,
        default=Path("embeddings"),
        help="Percorso della cartella da cui caricare gli embedding salvati (default: embeddings)",
    )
    parser.add_argument(
        "--chain-strength",
        type=float,
        default=None,
        help="Valore di chain_strength per la QPU (default: None -> automatico uniform_torque_compensation)",
    )
    parser.add_argument(
        "--prefactor",
        type=float,
        default=0.5,
        help="Prefactor per il calcolo automatico di chain_strength tramite uniform_torque_compensation (default: 0.5)",
    )
    parser.add_argument(
        "--annealing-time",
        type=float,
        default=None,
        help="Tempo di annealing per lettura in microsecondi sulla QPU (default: default QPU ~20 us)",
    )
    parser.add_argument(
        "--inspector",
        action="store_true",
        help="Apre dwave-inspector al termine della run QPU",
    )
    parser.add_argument(
        "--load-inspector",
        type=str,
        default=None,
        help="Nome o percorso della cartella di benchmark salvata in results/qpu-results/ da riaprire con dwave-inspector",
    )
    group_mode.add_argument(
        "--qpu-dry-run",
        action="store_true",
        help="Calcola e stampa parametri BQM, embedding, chain_strength e stima tempi senza chiamare D-Wave",
    )
    group_mode.add_argument(
        "--qpu-benchmark",
        action="store_true",
        help="Esegue il benchmark su QPU D-Wave salvando metriche, dati grezzi e grafici in results/qpu-results/[gamma_cap]-[gamma_rep]-[num_reads]-[timestamp]/",
    )
    group_mode.add_argument(
        "--qpu-result-analysis",
        "--qpu-result--analysis",
        dest="qpu_result_analysis",
        action="store_true",
        help="Confronta i risultati di più run QPU salvando i grafici comparativi in results/qpu-results/analysis/",
    )
    group_mode.add_argument(
        "--analysis",
        action="store_true",
        help="Confronta qualsiasi insieme di cartelle (--folders, --alias-folders) salvando tabella e grafici in results/analysis/",
    )
    parser.add_argument(
        "--folders",
        type=str,
        nargs="+",
        default=None,
        help="Lista dei nomi o percorsi delle cartelle da confrontare con --analysis o --qpu-result-analysis",
    )
    parser.add_argument(
        "--alias-folders",
        type=str,
        nargs="+",
        default=None,
        help="Alias nello stesso ordine di --folders per rendere più puliti i grafici di --analysis",
    )

    args = parser.parse_args()

    if args.help:
        print(HELP_TEXT)
        parser.exit(0)

    has_mode = any(
        [
            args.tuning_test,
            args.sweep_test,
            args.ortools,
            args.greedy,
            args.sa,
            args.ts,
            args.compute_embeddings,
            args.qpu_probe,
            args.qpu_dry_run,
            args.qpu_benchmark,
            args.qpu_result_analysis,
            args.analysis,
            bool(args.load_inspector),
        ]
    )
    if not has_mode:
        parser.error(
            "Nessuna modalità specificata. Scegli una modalità tra: "
            "--tuning-test, --sweep-test, --ortools, --greedy, --sa, --ts, --compute-embeddings, "
            "--qpu-probe, --qpu-dry-run, --qpu-benchmark, --qpu-result-analysis, --analysis, --load-inspector."
        )

    return args


def evaluate_sampleset(
    instance: CachingInstance,
    sampleset: Any,
) -> Dict[str, Any]:
    """Validate all samples in a SampleSet, accounting for num_occurrences."""
    total_reads = 0
    feasible_reads = 0
    best_feasible_obj = None
    best_feasible_energy = None
    best_overall_validation = None

    for idx, datum in enumerate(
        sampleset.data(["sample", "energy", "num_occurrences"])
    ):
        occurrences = int(datum.num_occurrences)
        total_reads += occurrences
        validation = validate_solution(instance, datum.sample)

        if idx == 0:
            best_overall_validation = {
                "energy": float(datum.energy),
                **validation,
            }

        if validation["is_valid"]:
            feasible_reads += occurrences
            obj_val = validation["objective_value"]
            if best_feasible_obj is None or obj_val < best_feasible_obj:
                best_feasible_obj = obj_val
                best_feasible_energy = float(datum.energy)

    feasible_ratio = feasible_reads / total_reads if total_reads > 0 else 0.0
    return {
        "total_reads": total_reads,
        "feasible_reads": feasible_reads,
        "feasible_ratio": feasible_ratio,
        "best_feasible_obj": best_feasible_obj,
        "best_feasible_energy": best_feasible_energy,
        "lowest_energy_sample": best_overall_validation,
    }


def main() -> None:
    args = parse_args()

    # Riapertura offline di D-Wave Inspector da una cartella di benchmark salvata
    if args.load_inspector:
        load_and_show_inspector(
            benchmark_folder=args.load_inspector,
            instance_id=args.load_by_id,
        )
        return

    # Analisi comparativa generica tra cartelle di solver qualsiasi
    if args.analysis:
        run_analysis(
            folders=args.folders,
            alias_folders=args.alias_folders,
            exp_name=args.exp_name,
        )
        return

    # Analisi comparativa tra più cartelle di risultati QPU salvate
    if args.qpu_result_analysis:
        run_qpu_result_analysis(
            folders=args.folders,
            exp_name=args.exp_name,
        )
        return

    if args.load_by_id:
        instances = [load_instance_by_id(args.load_by_id)]
    elif args.load_by_block:
        instances = load_instances_by_block(args.load_by_block)
    else:
        instances = load_instances()

    logging.info(f"Loaded {len(instances)} instances.")

    #Modalità grid search and heatmap
    if args.tuning_test:
        run_tuning(
            instances=instances,
            num_reads=args.num_reads,
            output_path=Path(args.output),
            exp_name=args.exp_name,
            gamma_values=args.gamma_values,
            num_sweeps=args.num_sweeps,
        )
        return

    #Modalità sweep search and curve
    if args.sweep_test:
        run_sweep_search(
            instances=instances,
            sweep_values=args.sweep_values,
            gamma_cap=args.gamma_cap,
            gamma_rep=args.gamma_rep,
            num_reads=args.num_reads,
            output_path=Path(args.output),
            exp_name=args.exp_name,
        )
        return

    # Modalità baseline classica esatta (OR-Tools CP-SAT)
    if args.ortools:
        run_ortools_baseline(
            instances=instances,
            compare_sa=args.compare_sa,
            gamma_cap=args.gamma_cap,
            gamma_rep=args.gamma_rep,
            num_reads=args.num_reads,
            num_sweeps=args.num_sweeps,
            exp_name=args.exp_name,
        )
        return

    # Modalità euristica classica Greedy
    if args.greedy:
        run_greedy_baseline(
            instances=instances,
            exp_name=args.exp_name,
        )
        return

    # Modalità Simulated Annealing classico
    if args.sa:
        run_sa_baseline(
            instances=instances,
            gamma_cap=args.gamma_cap,
            gamma_rep=args.gamma_rep,
            slack_margin=args.slack_margin,
            num_reads=args.num_reads,
            num_sweeps=args.num_sweeps,
            exp_name=args.exp_name,
        )
        return

    # Modalità Tabu Search classico
    if args.ts:
        run_ts_baseline(
            instances=instances,
            exp_name=args.exp_name,
        )
        return

    # Modalità calcolo e salvataggio minor embedding
    if args.compute_embeddings:
        compute_and_save_embeddings(
            instances=instances,
            solver_name=args.solver,
            output_dir=args.embeddings_dir,
            gamma_cap=args.gamma_cap,
            gamma_rep=args.gamma_rep,
            slack_margin=args.slack_margin,
        )
        return

    # Modalità run di prova su QPU + dwave-inspector
    if args.qpu_probe:
        for instance in instances:
            run_qpu_probe(
                instance=instance,
                gamma_cap=args.gamma_cap,
                gamma_rep=args.gamma_rep,
                chain_strength=args.chain_strength,
                prefactor=args.prefactor,
                num_reads=args.num_reads,
                annealing_time=args.annealing_time,
                solver_name=args.solver,
                embeddings_dir=args.embeddings_dir,
                slack_margin=args.slack_margin,
                open_inspector=args.inspector,
            )
        return

    # Modalità QPU Dry-Run (calcola e stampa i parametri senza chiamare D-Wave)
    if args.qpu_dry_run:
        run_qpu_dry_run(
            instances=instances,
            gamma_cap=args.gamma_cap,
            gamma_rep=args.gamma_rep,
            chain_strength=args.chain_strength,
            prefactor=args.prefactor,
            num_reads=args.num_reads,
            annealing_time=args.annealing_time,
            solver_name=args.solver,
            embeddings_dir=args.embeddings_dir,
            slack_margin=args.slack_margin,
        )
        return

    # Modalità QPU Benchmark (esegue il batch completo su QPU D-Wave)
    if args.qpu_benchmark:
        run_qpu_benchmark(
            instances=instances,
            gamma_cap=args.gamma_cap,
            gamma_rep=args.gamma_rep,
            chain_strength=args.chain_strength,
            prefactor=args.prefactor,
            num_reads=args.num_reads,
            annealing_time=args.annealing_time,
            solver_name=args.solver,
            embeddings_dir=args.embeddings_dir,
            exp_name=args.exp_name,
            slack_margin=args.slack_margin,
            open_inspector=args.inspector,
        )
        return

    sampler = SimulatedAnnealingSampler()
    results_metrics = []

    for instance in instances:
        logging.info(
            f"--- Processing {instance.id} (Block {instance.block}) "
            f"| gamma_cap={args.gamma_cap}, gamma_rep={args.gamma_rep} ---"
        )

        # Phase 1: BQM construction
        t0 = time.perf_counter()
        bqm, bqm_stats = build_bqm(
            instance,
            gamma_cap=args.gamma_cap,
            gamma_rep=args.gamma_rep,
            slack_margin=args.slack_margin,
        )
        bqm_build_time = time.perf_counter() - t0

        logging.info(
            f"BQM built in {bqm_build_time:.4f}s | "
            f"logical={bqm_stats['num_logical_vars']}, "
            f"slack={bqm_stats['num_slack_vars']}, "
            f"total={bqm_stats['num_total_vars']}, "
            f"interactions={bqm_stats['num_quadratic_interactions']}"
        )

        # Phase 2: Local Simulated Annealing execution (multiplier tuning)
        t1 = time.perf_counter()
        sampleset = sampler.sample(
            bqm, num_reads=args.num_reads, num_sweeps=args.num_sweeps
        )
        sa_time = time.perf_counter() - t1

        # Phase 3: Full SampleSet validation
        eval_stats = evaluate_sampleset(instance, sampleset)

        logging.info(
            f"SA done in {sa_time:.4f}s | "
            f"feasible={eval_stats['feasible_reads']}/{eval_stats['total_reads']} "
            f"({eval_stats['feasible_ratio']:.1%}) | "
            f"best_feasible_obj={eval_stats['best_feasible_obj']}"
        )

        results_metrics.append(
            {
                "instance_id": instance.id,
                "block": instance.block,
                "gamma_cap": args.gamma_cap,
                "gamma_rep": args.gamma_rep,
                "bqm_build_time_s": bqm_build_time,
                "sa_time_s": sa_time,
                **bqm_stats,
                **eval_stats,
            }
        )

    output_path = (
        Path("results/tuning-result") / args.exp_name / "metrics.json"
        if args.exp_name
        else Path(args.output)
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file_out:
        json.dump(results_metrics, file_out, indent=4)

    logging.info(f"Metrics saved to {output_path}")


if __name__ == "__main__":
    main()