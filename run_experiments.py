"""Roda todas as etapas de experimentos (busca gulosa de hiperparâmetros).

Uso:
    uv run python run_experiments.py                 # tudo: 5 etapas, 3 sementes, 30 épocas
    uv run python run_experiments.py --seeds 1 --epochs 5 --results-dir /tmp/teste  # rápido
    uv run python run_experiments.py --device cpu    # força a CPU

O script pode ser interrompido e executado de novo: execuções já salvas são puladas.
Ao final de cada etapa, a melhor configuração é registrada em `resultados/escolhas.json`
e passa a ser o ponto de partida da etapa seguinte.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from src.data import load_fashion_mnist
from src.experiments import BASELINE, STAGES
from src.results import (
    RESULTS_DIR,
    best_config,
    run_path,
    save_run,
    summarize_stage,
)
from src.train import get_device, train_model


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--seeds", type=int, default=3, help="repetições por configuração")
    parser.add_argument("--epochs", type=int, default=BASELINE.epochs, help="épocas por treino")
    parser.add_argument("--device", default=None, help="cpu, mps ou cuda (padrão: automático)")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else get_device()
    print(f"Dispositivo: {device}")
    data = load_fashion_mnist().to(device)

    best = BASELINE.with_(epochs=args.epochs)
    choices = {"baseline": best.to_dict()}
    summaries = []
    for i, stage in enumerate(STAGES, start=1):
        configs = stage.make_configs(best)
        print(
            f"\n=== Etapa {i}/{len(STAGES)}: {stage.title} ({len(configs)} configurações "
            f"x {args.seeds} sementes) ==="
        )
        print(f"Pergunta: {stage.question}")
        for cfg in configs:
            for seed in range(args.seeds):
                run_cfg = cfg.with_(seed=seed)
                path = run_path(stage.key, run_cfg, args.results_dir)
                if path.exists():
                    continue
                t0 = time.perf_counter()
                _, hist = train_model(run_cfg, data, device=device)
                save_run(path, run_cfg, hist)
                status = "DIVERGIU" if hist["diverged"] else f"val_acc={hist['val_acc'][-1]:.4f}"
                print(
                    f"  {cfg.name:<40s} semente {seed}: {status} ({time.perf_counter() - t0:.1f}s)"
                )

        summary = summarize_stage(stage.key, args.results_dir)
        summaries.append(summary)
        cols = ["name", "val_acc_mean", "val_acc_std", "gap_mean", "epochs_to_85_mean"]
        print(summary[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        best = best_config(stage.key, args.results_dir)
        choices[stage.key] = best.to_dict()
        print(f"-> Vencedora da etapa: {best.name}")

    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "escolhas.json").write_text(
        json.dumps(choices, ensure_ascii=False, indent=2)
    )
    pd.concat(summaries).to_csv(args.results_dir / "resumo.csv", index=False, float_format="%.5f")
    print(f"\nResumo salvo em {args.results_dir / 'resumo.csv'}")
    print(f"Configuração final escolhida: {json.dumps(best.to_dict(), ensure_ascii=False)}")


if __name__ == "__main__":
    main()
