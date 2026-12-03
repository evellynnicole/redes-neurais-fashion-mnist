"""Avaliação FINAL no conjunto de teste: baseline x melhor configuração encontrada.

O conjunto de teste NÃO foi usado em nenhuma decisão dos experimentos; ele é usado
apenas aqui, uma vez, para estimar o desempenho em dados realmente novos.

Cada configuração é treinada com várias sementes (padrão: 5) e avaliada no teste.
Saídas:
  - resultados/teste.json         -> acurácias/perdas por semente, acurácia por classe,
                                     matriz de confusão e previsões do modelo final
  - modelos/modelo_final.pt       -> pesos do modelo final (semente 0), para reutilizar
  - modelos/modelo_final.json     -> a configuração correspondente

Uso:
    uv run python evaluate_test.py              # depois de run_experiments.py
    uv run python evaluate_test.py --seeds 3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.data import CLASS_NAMES, load_fashion_mnist
from src.experiments import BASELINE
from src.results import RESULTS_DIR
from src.train import TrainConfig, evaluate, get_device, predict, train_model

MODELS_DIR = Path(__file__).resolve().parent / "modelos"


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n: int = 10) -> np.ndarray:
    """Matriz de confusão: cm[i, j] = nº de exemplos da classe i previstos como j."""
    cm = np.zeros((n, n), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--device", default=None)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    choices = json.loads((args.results_dir / "escolhas.json").read_text())
    final_cfg = TrainConfig.from_dict(list(choices.values())[-1]).with_(name="Configuração final")
    base_cfg = BASELINE.with_(epochs=final_cfg.epochs)
    print("Baseline:", base_cfg)
    print("Final:   ", final_cfg)

    device = torch.device(args.device) if args.device else get_device()
    data = load_fashion_mnist().to(device)
    y_test = data.test.y.cpu().numpy()

    report: dict = {"class_names": CLASS_NAMES}
    for key, cfg in [("baseline", base_cfg), ("final", final_cfg)]:
        entry = {
            "config": cfg.to_dict(),
            "test_acc": [],
            "test_loss": [],
            "val_acc": [],
            "per_class_acc": [],
        }
        for seed in range(args.seeds):
            model, hist = train_model(cfg.with_(seed=seed), data, device=device)
            test_loss, test_acc = evaluate(model, data.test)
            preds = predict(model, data.test).cpu().numpy()
            cm = confusion_matrix(y_test, preds)
            entry["test_acc"].append(test_acc)
            entry["test_loss"].append(test_loss)
            entry["val_acc"].append(hist["val_acc"][-1])
            entry["per_class_acc"].append((cm.diagonal() / cm.sum(1)).tolist())
            print(f"  {key:<8s} semente {seed}: teste acc={test_acc:.4f} perda={test_loss:.4f}")
            if seed == 0:
                entry["confusion"] = cm.tolist()
                entry["preds"] = preds.tolist()
                if key == "final":
                    MODELS_DIR.mkdir(exist_ok=True)
                    torch.save(model.state_dict(), MODELS_DIR / "modelo_final.pt")
                    (MODELS_DIR / "modelo_final.json").write_text(
                        json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2)
                    )
        acc = np.array(entry["test_acc"])
        print(f"{key}: acurácia de teste = {100 * acc.mean():.2f}% ± {100 * acc.std():.2f}%")
        report[key] = entry

    (args.results_dir / "teste.json").write_text(json.dumps(report, ensure_ascii=False))
    print(f"Resultados salvos em {args.results_dir / 'teste.json'}")


if __name__ == "__main__":
    main()
