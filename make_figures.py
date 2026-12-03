"""Gera todas as figuras do trabalho em `figuras/` a partir de `resultados/`.

Uso:
    uv run python make_figures.py
"""

from __future__ import annotations

import json

import numpy as np

from src import plots
from src.data import load_fashion_mnist
from src.experiments import STAGES
from src.results import RESULTS_DIR, summarize_stage


def main() -> None:
    plots.setup_style()
    data = load_fashion_mnist()
    out = [plots.plot_samples(data), plots.plot_init_activations()]

    for stage in STAGES:
        out.append(plots.plot_ranking(stage.key, stage.title))
    out.append(plots.plot_init_curves())
    out += plots.plot_lr_momentum()
    out.append(plots.plot_optimizers())
    out.append(plots.plot_schedulers())
    out += plots.plot_regularization()

    init_summary = summarize_stage(STAGES[0].key).set_index("name")
    baseline_acc = init_summary.loc["Padrão do PyTorch", "val_acc_mean"]
    out.append(plots.plot_progression({s.key: s.title for s in STAGES}, baseline_acc))

    test_path = RESULTS_DIR / "teste.json"
    if test_path.exists():
        test = json.loads(test_path.read_text())
        out.append(plots.plot_confusion(np.array(test["final"]["confusion"])))
        out.append(
            plots.plot_per_class(
                np.mean(test["final"]["per_class_acc"], axis=0),
                np.mean(test["baseline"]["per_class_acc"], axis=0),
            )
        )
        out.append(plots.plot_errors(data, np.array(test["final"]["preds"])))
    else:
        print("Aviso: rode evaluate_test.py para gerar as figuras do conjunto de teste.")

    for path in out:
        print("Figura:", path.relative_to(path.parent.parent))


if __name__ == "__main__":
    main()
