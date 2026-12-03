"""Leitura, escrita e resumo dos resultados dos experimentos.

Cada execução (uma configuração + uma semente) é salva em um JSON:
    resultados/<etapa>/<nome-da-config>__seed<k>.json
com a configuração completa e o histórico de métricas. Isso permite:
  - retomar os experimentos se forem interrompidos (execuções prontas são puladas);
  - gerar gráficos e tabelas sem treinar de novo.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from .train import TrainConfig

RESULTS_DIR = Path(__file__).resolve().parent.parent / "resultados"
TARGET_ACC = 0.85  # limiar usado para medir "velocidade": épocas até 85% na validação


def slugify(text: str) -> str:
    """Converte um nome legível em nome de arquivo seguro ("SGD, lr=0.1" -> "sgd-lr-0.1")."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-zA-Z0-9.]+", "-", text).strip("-").lower()
    return text


def run_path(stage_key: str, cfg: TrainConfig, results_dir: Path = RESULTS_DIR) -> Path:
    return results_dir / stage_key / f"{slugify(cfg.name)}__seed{cfg.seed}.json"


def save_run(path: Path, cfg: TrainConfig, hist: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"config": cfg.to_dict(), "history": hist}, ensure_ascii=False))


def load_stage_runs(stage_key: str, results_dir: Path = RESULTS_DIR) -> list[dict]:
    """Todas as execuções salvas de uma etapa (lista de {"config", "history"})."""
    folder = results_dir / stage_key
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]


def epochs_to_reach(val_acc: list[float], target: float = TARGET_ACC) -> float:
    """Primeira época em que a acurácia de validação atinge `target` (NaN se nunca)."""
    for epoch, acc in enumerate(val_acc):
        if acc >= target:
            return float(epoch)
    return float("nan")


def summarize_run(run: dict) -> dict:
    """Métricas-resumo de UMA execução."""
    h, cfg = run["history"], run["config"]
    diverged = h["diverged"] or len(h["val_acc"]) <= 1
    final_val = h["val_acc"][-1] if not diverged else 0.10  # divergiu ~ chute (10 classes)
    best_epoch = int(np.argmax(h["val_acc"]))
    return {
        "name": cfg["name"],
        "seed": cfg["seed"],
        "diverged": diverged,
        "val_acc": final_val,
        "val_loss": h["val_loss"][-1] if not diverged else float("nan"),
        "train_acc": h["train_eval_acc"][-1] if not diverged else float("nan"),
        "best_val_acc": h["val_acc"][best_epoch],
        "best_epoch": best_epoch,
        # gap = acurácia de treino (modo avaliação) - acurácia de validação: mede sobreajuste
        "gap": (h["train_eval_acc"][-1] - h["val_acc"][-1]) if not diverged else float("nan"),
        "epochs_to_85": epochs_to_reach(h["val_acc"]),
        "time_s": h["time"][-1],
    }


def summarize_stage(stage_key: str, results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Tabela-resumo de uma etapa: uma linha por configuração (média ± desvio entre sementes).

    As linhas ficam ordenadas da melhor para a pior acurácia de validação final.
    """
    runs = load_stage_runs(stage_key, results_dir)
    if not runs:
        return pd.DataFrame()
    df = pd.DataFrame([summarize_run(r) for r in runs])
    order = list(dict.fromkeys(r["config"]["name"] for r in runs))
    agg = df.groupby("name").agg(
        val_acc_mean=("val_acc", "mean"),
        val_acc_std=("val_acc", "std"),
        best_val_acc_mean=("best_val_acc", "mean"),
        best_epoch_mean=("best_epoch", "mean"),
        val_loss_mean=("val_loss", "mean"),
        train_acc_mean=("train_acc", "mean"),
        gap_mean=("gap", "mean"),
        epochs_to_85_mean=("epochs_to_85", "mean"),
        time_s_mean=("time_s", "mean"),
        n_seeds=("seed", "count"),
        n_diverged=("diverged", "sum"),
    )
    agg = agg.reindex(order).reset_index()
    agg.insert(0, "stage", stage_key)
    return agg.sort_values("val_acc_mean", ascending=False).reset_index(drop=True)


def stage_config_names(stage_key: str, results_dir: Path = RESULTS_DIR) -> list[str]:
    """Nomes das configurações de uma etapa, NA ORDEM em que o plano as define.

    Reconstrói a busca gulosa: a etapa k é gerada a partir da vencedora da etapa k-1.
    Serve para manter cores e ordem consistentes entre gráficos.
    """
    from .experiments import BASELINE, STAGES  # import local: evita dependência circular

    best = BASELINE
    for stage in STAGES:
        if stage.key == stage_key:
            return [c.name for c in stage.make_configs(best)]
        best = best_config(stage.key, results_dir)
    raise KeyError(stage_key)


def best_config(stage_key: str, results_dir: Path = RESULTS_DIR) -> TrainConfig:
    """A configuração vencedora de uma etapa (maior acurácia média de validação)."""
    summary = summarize_stage(stage_key, results_dir)
    winner = summary.iloc[0]["name"]
    for run in load_stage_runs(stage_key, results_dir):
        if run["config"]["name"] == winner:
            return TrainConfig.from_dict(run["config"]).with_(seed=0)
    raise RuntimeError(f"Vencedor {winner!r} não encontrado em {stage_key}")
