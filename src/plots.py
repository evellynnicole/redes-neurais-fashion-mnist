"""Figuras dos experimentos (salvas em `figuras/`).

Todas as figuras são geradas a partir dos JSONs em `resultados/`, sem treinar de novo
(exceto a figura de ativações na inicialização, que só faz um forward rápido).

Convenções visuais:
  - cada configuração é uma linha de 2px; a faixa clara em volta é ± 1 desvio-padrão
    entre as sementes;
  - grade e eixos discretos (cinza claro) para destacar os dados;
  - em rankings, a vencedora da etapa aparece em azul e as demais em cinza.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # gera imagens sem abrir janelas
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from .data import CLASS_NAMES, FashionMNIST  # noqa: E402
from .model import INIT_SCHEMES, MLP, activation_stds, initialize_weights  # noqa: E402
from .results import (  # noqa: E402
    RESULTS_DIR,
    load_stage_runs,
    stage_config_names,
    summarize_stage,
)

FIG_DIR = Path(__file__).resolve().parent.parent / "figuras"

# Paleta categórica (ordem fixa, validada para daltonismo) e tintas neutras.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
MUTED = "#c9c9c9"  # barras "não vencedoras"
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

FIGSIZE = (12, 5.8)  # ~1920x930 px em 160 dpi: cabe em um slide 16:9 com título
DPI = 160


def setup_style() -> None:
    """Estilo global do matplotlib: fonte sem serifa, grade discreta, sem bordas extras."""
    plt.rcParams.update(
        {
            "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 15,
            "axes.titlesize": 17,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 12,
            "axes.labelsize": 15,
            "axes.labelcolor": INK_2,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 1,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,  # grade atrás dos dados
            "grid.color": GRID,
            "grid.linewidth": 1,
            "grid.linestyle": "-",
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "legend.fontsize": 14,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "text.color": INK,
        }
    )


def _save(fig: plt.Figure, name: str, fig_dir: Path) -> Path:
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return path


def _pct(ax: plt.Axes, axis: str = "y") -> None:
    """Formata um eixo de acurácia (0..1) como porcentagem."""
    # round(..., 1) + ":g": mostra 87,5% como "87,5%" (e não "88%") e 85% como "85%"
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{round(100 * v, 1):g}%".replace(".", ","))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


# --------------------------------------------------------------------------------------
# Agregação dos históricos por configuração (média e desvio entre sementes)
# --------------------------------------------------------------------------------------


def grouped_runs(stage_key: str, results_dir: Path = RESULTS_DIR) -> dict[str, dict]:
    """Agrupa as execuções de uma etapa por configuração.

    Devolve {nome: {"config": dict, "histories": [hist_semente0, ...], "diverged": bool}}
    preservando a ordem em que as configurações foram definidas.
    """
    groups: dict[str, dict] = {}
    runs = sorted(load_stage_runs(stage_key, results_dir), key=lambda r: r["config"]["seed"])
    for run in runs:
        name = run["config"]["name"]
        g = groups.setdefault(name, {"config": run["config"], "histories": [], "diverged": False})
        g["histories"].append(run["history"])
        g["diverged"] |= bool(run["history"]["diverged"])
    # Ordem do plano experimental (e não a ordem alfabética dos arquivos): assim cada
    # configuração mantém a mesma cor em todos os gráficos da etapa.
    order = [n for n in stage_config_names(stage_key, results_dir) if n in groups]
    order += [n for n in groups if n not in order]
    return {n: groups[n] for n in order}


def mean_curve(histories: list[dict], key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(épocas, média, desvio) de uma métrica, usando só as sementes que não divergiram."""
    ok = [h for h in histories if not h["diverged"]] or histories
    n = min(len(h[key]) for h in ok)
    values = np.array([h[key][:n] for h in ok], dtype=float)
    epochs = np.array(ok[0]["epoch"][:n])
    return epochs, values.mean(0), values.std(0)


def _plot_band(ax, x, mean, std, color, label, **kw) -> None:
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.12, linewidth=0)
    ax.plot(x, mean, color=color, label=label, **kw)


def _pct_str(v: float, decimals: int = 2) -> str:
    """0.8826 -> "88,26%" (vírgula decimal, padrão brasileiro)."""
    return f"{100 * v:.{decimals}f}%".replace(".", ",")


def _diverged_text(n_div: int, n_seeds: int) -> str:
    if n_div >= n_seeds:
        return "divergiu (perda virou NaN)"
    return f"divergiu em {n_div} de {n_seeds} sementes"


def _wrap(text: str, width: int = 18) -> str:
    """Quebra um texto longo em linhas de até `width` caracteres (para rótulos de eixo)."""
    import textwrap

    return "\n".join(textwrap.wrap(text, width))


def _end_label(ax, x, y, text, dy=0.0) -> None:
    """Rótulo direto no fim de uma linha (texto em tinta neutra, nunca na cor da série)."""
    ax.annotate(
        text,
        (x, y),
        xytext=(6, dy),
        textcoords="offset points",
        va="center",
        fontsize=13,
        color=INK_2,
    )


# --------------------------------------------------------------------------------------
# Figuras gerais
# --------------------------------------------------------------------------------------


def plot_samples(data: FashionMNIST, fig_dir: Path = FIG_DIR, per_class: int = 8) -> Path:
    """Grade com exemplos de cada classe do Fashion-MNIST."""
    x = data.train.x.cpu() * data.std + data.mean
    y = data.train.y.cpu()
    fig, axes = plt.subplots(per_class, 10, figsize=(12, 1.25 * per_class))
    for c in range(10):
        idx = torch.nonzero(y == c).flatten()[:per_class]
        for r, i in enumerate(idx):
            ax = axes[r, c]
            ax.imshow(x[i, 0], cmap="gray_r", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(CLASS_NAMES[c], fontsize=14, loc="center", pad=6)
    fig.subplots_adjust(wspace=0.08, hspace=0.08)
    return _save(fig, "00_amostras.png", fig_dir)


def plot_init_activations(fig_dir: Path = FIG_DIR, depth: int = 10, width: int = 256) -> Path:
    """Desvio-padrão das ativações em cada camada, logo após a inicialização.

    Usa uma rede mais profunda (10 camadas ocultas) só para ilustrar: quanto mais
    camadas, mais o efeito de uma inicialização ruim se acumula.
    """
    torch.manual_seed(0)
    x = torch.randn(1024, 1, 28, 28)  # entradas padronizadas (média 0, desvio 1)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    layers = np.arange(1, depth + 1)
    for i, scheme in enumerate(INIT_SCHEMES):
        model = MLP((width,) * depth)
        initialize_weights(model, scheme)
        stds = activation_stds(model, x)
        ax.plot(
            layers,
            stds,
            color=SERIES[i],
            marker="o",
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=2,
            label=INIT_SCHEMES[scheme],
        )
        if scheme in ("normal_0.01", "normal_1", "he"):  # só os extremos e o He: sem colisão
            _end_label(ax, layers[-1], stds[-1], f"{stds[-1]:.0e}")
    ax.set_yscale("log")
    ax.set_xticks(layers)
    ax.set_xlabel("Camada oculta")
    ax.set_ylabel("Desvio-padrão das ativações (escala log)")
    ax.set_title(f"Ativações na inicialização: MLP com {depth} camadas de {width} neurônios")
    ax.legend(loc="center left", bbox_to_anchor=(1.08, 0.5))
    return _save(fig, "01_init_ativacoes.png", fig_dir)


# --------------------------------------------------------------------------------------
# Figuras por etapa
# --------------------------------------------------------------------------------------


def plot_ranking(
    stage_key: str, title: str, fig_dir: Path = FIG_DIR, results_dir: Path = RESULTS_DIR
) -> Path:
    """Ranking das configurações da etapa: acurácia de validação final (média ± desvio).

    Usa pontos (e não barras) porque o eixo não começa em zero: em barras, um eixo
    truncado exageraria visualmente as diferenças.
    """
    summary = summarize_stage(stage_key, results_dir).iloc[::-1]  # melhor em cima
    n = len(summary)
    fig, ax = plt.subplots(figsize=(12, max(3.2, 0.55 * n + 1.4)))
    y = np.arange(n)
    acc = summary["val_acc_mean"].to_numpy()
    std = np.nan_to_num(summary["val_acc_std"].to_numpy())
    n_div = summary["n_diverged"].to_numpy()
    n_seeds = summary["n_seeds"].to_numpy()
    ok = n_div == 0  # se alguma semente divergiu, a média não é comparável
    # eixo começa 1 p.p. abaixo do menor (média - desvio), arredondado para baixo
    lo = np.floor(100 * (acc[ok] - std[ok]).min() - 1) / 100 if ok.any() else 0.0
    for yi, (a, sd) in enumerate(zip(acc, std, strict=True)):
        if not ok[yi]:
            ax.text(
                lo + 0.002,
                yi,
                _diverged_text(n_div[yi], n_seeds[yi]),
                va="center",
                fontsize=14,
                color=INK_2,
            )
            continue
        color = SERIES[0] if yi == n - 1 else "#9a9a9a"
        ax.errorbar(a, yi, xerr=sd, fmt="none", ecolor=INK_2, elinewidth=1, capsize=4)
        ax.scatter(a, yi, s=110, color=color, edgecolor="white", linewidth=2, zorder=3)
        ax.text(a + sd + 0.002, yi, _pct_str(a), va="center", fontsize=14, color=INK)
    ax.set_yticks(y, summary["name"])
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(lo, min(1.0, (acc[ok] + std[ok]).max() + 0.02) if ok.any() else 1.0)
    _pct(ax, "x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Acurácia de validação na última época (média ± desvio entre sementes)")
    ax.set_title(f"{title}: ranking (vencedora em azul)")
    return _save(fig, f"{stage_key}_ranking.png", fig_dir)


def plot_init_curves(
    stage_key: str = "1_inicializacao", fig_dir: Path = FIG_DIR, results_dir: Path = RESULTS_DIR
) -> Path:
    """Inicialização: perda por iteração no começo do treino + acurácia por época."""
    groups = grouped_runs(stage_key, results_dir)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIGSIZE)
    steps_per_epoch = int(np.ceil(50_000 / 128))
    schemes = list(INIT_SCHEMES)
    for name, g in groups.items():
        color = SERIES[schemes.index(g["config"]["init"])]  # mesma cor da figura de ativações
        h = g["histories"][0]  # semente 0: perda por iteração
        steps = np.array(h["step"]) / steps_per_epoch
        losses = np.array(h["step_loss"])
        keep = (steps <= 3) & np.isfinite(losses)
        label = name + (" — divergiu" if g["diverged"] else "")
        if g["diverged"]:
            # A perda inicial (~4·10^4) achataria o gráfico: só registramos em texto.
            ax1.plot([], [], color=color, label=label, marker="X", markersize=11, ls="none")
            note = f"{name}: perda inicial ≈ {losses[0]:,.0f}".replace(",", ".")
            ax1.text(
                0.98,
                0.95,
                note + "\n→ vira NaN já no 1º passo (fora da escala)",
                transform=ax1.transAxes,
                ha="right",
                va="top",
                fontsize=13,
                color=INK_2,
            )
        else:
            ax1.plot(steps[keep], losses[keep], color=color, label=label, linewidth=1.6)
        if not g["diverged"]:
            ep, m, s = mean_curve(g["histories"], "val_acc")
            _plot_band(ax2, ep, m, s, color, name)
    ax1.set_yscale("log")
    ax1.set_ylim(0.2, 6)
    ax1.set_yticks([0.25, 0.5, 1, 2, 4])
    ax1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_xlabel("Época (primeiras 3)")
    ax1.set_ylabel("Perda de treino (escala log)")
    ax1.set_title("Perda nas primeiras iterações")
    ax2.set_xlabel("Época")
    ax2.set_ylabel("Acurácia de validação")
    ax2.set_title("Acurácia de validação")
    _pct(ax2)
    ax2.set_ylim(0.6, 0.92)
    ax1.legend(loc="upper center", bbox_to_anchor=(1.1, -0.15), ncol=3)
    return _save(fig, f"{stage_key}_curvas.png", fig_dir)


def plot_lr_momentum(
    stage_key: str = "2_lr_momentum", fig_dir: Path = FIG_DIR, results_dir: Path = RESULTS_DIR
) -> list[Path]:
    """Taxa de aprendizado x momentum: mapa de calor + curvas em pequenos múltiplos."""
    groups = grouped_runs(stage_key, results_dir)
    summary = summarize_stage(stage_key, results_dir).set_index("name")
    lrs = sorted({g["config"]["lr"] for g in groups.values()})
    methods = [("SGD puro", 0.0, False), ("Momentum 0.9", 0.9, False), ("Nesterov 0.9", 0.9, True)]

    def find(lr, mom, nest):
        for name, g in groups.items():
            c = g["config"]
            if c["lr"] == lr and c["momentum"] == mom and c["nesterov"] == nest:
                return name, g
        return None, None

    # --- mapa de calor ---
    grid = np.full((len(methods), len(lrs)), np.nan)
    notes = {}  # células com divergência: texto explicativo no lugar do número
    for r, (_, mom, nest) in enumerate(methods):
        for c, lr in enumerate(lrs):
            name, g = find(lr, mom, nest)
            if name is None:
                continue
            row = summary.loc[name]
            if row["n_diverged"] > 0:
                notes[r, c] = _diverged_text(int(row["n_diverged"]), int(row["n_seeds"]))
            else:
                grid[r, c] = row["val_acc_mean"]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blues", BLUES)
    cmap.set_bad("#efefef")
    finite = grid[np.isfinite(grid)]
    vmin = max(0.80, finite.min()) if finite.size else 0.8
    im = ax.imshow(
        np.ma.masked_invalid(grid), cmap=cmap, vmin=vmin, vmax=finite.max(), aspect="auto"
    )
    for r in range(len(methods)):
        for c in range(len(lrs)):
            v = grid[r, c]
            if np.isfinite(v):
                rel = (v - vmin) / max(finite.max() - vmin, 1e-9)
                ax.text(
                    c,
                    r,
                    _pct_str(v),
                    ha="center",
                    va="center",
                    fontsize=15,
                    color="white" if rel > 0.55 else INK,
                )
            elif (r, c) in notes:
                ax.text(
                    c, r, _wrap(notes[r, c], 14), ha="center", va="center", fontsize=13, color=INK_2
                )
    ax.set_xticks(range(len(lrs)), [f"lr = {lr:g}" for lr in lrs])
    ax.set_yticks(range(len(methods)), [m[0] for m in methods])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.outline.set_visible(False)
    _pct(cb.ax)
    ax.set_title("Acurácia de validação final: learning rate × momentum")
    paths = [_save(fig, f"{stage_key}_heatmap.png", fig_dir)]

    # --- curvas: um painel por método, uma linha por taxa ---
    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE, sharey=True)
    for ax, (title, mom, nest) in zip(axes, methods, strict=True):
        for i, lr in enumerate(lrs):
            name, g = find(lr, mom, nest)
            if name is None:
                continue
            row = summary.loc[name]
            if row["n_diverged"] > 0:
                ax.text(
                    0.97,
                    0.04,
                    f"lr={lr:g}:\n" + _diverged_text(int(row["n_diverged"]), int(row["n_seeds"])),
                    transform=ax.transAxes,
                    ha="right",
                    fontsize=13,
                    color=INK_2,
                )
                continue
            ep, m, s = mean_curve(g["histories"], "val_acc")
            _plot_band(ax, ep, m, s, SERIES[i], f"lr={lr:g}")
        ax.set_title(title)
        ax.set_xlabel("Época")
        _pct(ax)
    axes[0].set_ylabel("Acurácia de validação")
    axes[0].set_ylim(0.70, 0.92)
    # legenda só com as taxas que têm curva (as que divergiram estão anotadas nos painéis)
    plotted = [
        i
        for i, lr in enumerate(lrs)
        if any(
            (n := find(lr, m, nv)[0]) is not None and summary.loc[n, "n_diverged"] == 0
            for _, m, nv in methods
        )
    ]
    handles = [matplotlib.lines.Line2D([], [], color=SERIES[i]) for i in plotted]
    fig.legend(
        handles,
        [f"lr={lrs[i]:g}" for i in plotted],
        loc="lower center",
        ncol=len(lrs),
        bbox_to_anchor=(0.5, -0.06),
    )
    paths.append(_save(fig, f"{stage_key}_curvas.png", fig_dir))
    return paths


def plot_optimizers(
    stage_key: str = "3_otimizador", fig_dir: Path = FIG_DIR, results_dir: Path = RESULTS_DIR
) -> Path:
    """Otimizadores: um painel por algoritmo, uma linha por taxa; SGD de referência em cinza."""
    groups = grouped_runs(stage_key, results_dir)
    sgd_name = next(n for n, g in groups.items() if g["config"]["optimizer"] == "sgd")
    lr_colors = {1e-2: SERIES[0], 1e-3: SERIES[1], 1e-4: SERIES[2]}
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True)
    for ax, (opt, label) in zip(axes, [("rmsprop", "RMSProp"), ("adam", "Adam")], strict=True):
        ep, m, s = mean_curve(groups[sgd_name]["histories"], "val_acc")
        _plot_band(ax, ep, m, s, "#9a9a9a", sgd_name)
        for g in groups.values():
            c = g["config"]
            if c["optimizer"] != opt:
                continue
            ep, m, s = mean_curve(g["histories"], "val_acc")
            _plot_band(ax, ep, m, s, lr_colors.get(c["lr"], SERIES[3]), f"lr={c['lr']:g}")
            if c["lr"] == 1e-2:  # só a curva que se destaca recebe rótulo (as demais convergem)
                _end_label(ax, ep[-1], m[-1], _pct_str(m[-1], 1))
        ax.set_title(label)
        ax.set_xlabel("Época")
        _pct(ax)
    axes[0].set_ylabel("Acurácia de validação")
    axes[0].set_ylim(0.78, 0.92)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.11))
    return _save(fig, f"{stage_key}_curvas.png", fig_dir)


def plot_schedulers(
    stage_key: str = "4_escalonamento", fig_dir: Path = FIG_DIR, results_dir: Path = RESULTS_DIR
) -> Path:
    """Escalonamento: a taxa ao longo das épocas e o efeito na acurácia e na perda."""
    groups = grouped_runs(stage_key, results_dir)
    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE)
    for i, (name, g) in enumerate(groups.items()):
        h = g["histories"][0]
        lr0 = g["config"]["lr"]  # taxa relativa à inicial: vale para qualquer otimizador
        axes[0].plot(h["epoch"][1:], np.array(h["lr"][1:]) / lr0, color=SERIES[i], label=name)
        ep, m, s = mean_curve(g["histories"], "val_acc")
        _plot_band(axes[1], ep, m, s, SERIES[i], name)
        ep, m, s = mean_curve(g["histories"], "train_eval_loss")
        _plot_band(axes[2], ep, m, s, SERIES[i], name)
    axes[0].set_title("Learning rate por época")
    axes[0].set_ylabel("Fração da taxa inicial")
    axes[1].set_title("Acurácia de validação")
    axes[1].set_ylim(0.84, 0.92)
    _pct(axes[1])
    axes[2].set_title("Perda de treino (log)")
    axes[2].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("Época")
    axes[0].legend(loc="lower center", bbox_to_anchor=(1.7, -0.32), ncol=3)
    fig.subplots_adjust(wspace=0.32)
    return _save(fig, f"{stage_key}_curvas.png", fig_dir)


def plot_regularization(
    stage_key: str = "5_regularizacao", fig_dir: Path = FIG_DIR, results_dir: Path = RESULTS_DIR
) -> list[Path]:
    """Regularização: gap treino-validação (sobreajuste) e curvas de perda de validação."""
    groups = grouped_runs(stage_key, results_dir)
    summary = summarize_stage(stage_key, results_dir)
    paths = []

    # --- "haltere" (dumbbell): acurácia de treino x validação por configuração ---
    s = summary.iloc[::-1]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    y = np.arange(len(s))
    ax.hlines(y, s["val_acc_mean"], s["train_acc_mean"], color=MUTED, linewidth=3)
    ax.scatter(
        s["train_acc_mean"],
        y,
        s=90,
        color=SERIES[1],
        edgecolor="white",
        linewidth=2,
        zorder=3,
        label="Treino (modo avaliação)",
    )
    ax.scatter(
        s["val_acc_mean"],
        y,
        s=90,
        color=SERIES[0],
        edgecolor="white",
        linewidth=2,
        zorder=3,
        label="Validação",
    )
    for yi, (tr, va) in enumerate(zip(s["train_acc_mean"], s["val_acc_mean"], strict=True)):
        ax.text(
            max(tr, va) + 0.003,
            yi,
            "gap " + f"{100 * (tr - va):.1f}".replace(".", ",") + " p.p.",
            va="center",
            fontsize=13,
            color=INK_2,
        )
    ax.set_yticks(y, s["name"])
    ax.grid(axis="y", visible=False)
    _pct(ax, "x")
    ax.set_xlim(np.floor(100 * s["val_acc_mean"].min() - 1) / 100, 1.03)
    ax.set_xticks(np.arange(0.86, 1.001, 0.02))
    ax.set_xlabel("Acurácia na última época")
    ax.set_title("Sobreajuste: distância entre treino e validação")
    ax.legend(loc="lower right", ncol=2, bbox_to_anchor=(1.0, -0.22))
    paths.append(_save(fig, f"{stage_key}_gap.png", fig_dir))

    # --- curvas de perda de validação ---
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    for i, (name, g) in enumerate(groups.items()):
        ep, m, sd = mean_curve(g["histories"], "val_loss")
        _plot_band(axes[0], ep, m, sd, SERIES[i % len(SERIES)], name)
        ep, m, sd = mean_curve(g["histories"], "val_acc")
        _plot_band(axes[1], ep, m, sd, SERIES[i % len(SERIES)], name)
    axes[0].set_title("Perda de validação")
    axes[0].set_ylim(0.2, 0.6)
    axes[1].set_title("Acurácia de validação")
    axes[1].set_ylim(0.84, 0.92)
    _pct(axes[1])
    for ax in axes:
        ax.set_xlabel("Época")
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.15), ncol=4)
    paths.append(_save(fig, f"{stage_key}_curvas.png", fig_dir))
    return paths


def plot_progression(
    stage_titles: dict[str, str],
    baseline_acc: float,
    fig_dir: Path = FIG_DIR,
    results_dir: Path = RESULTS_DIR,
) -> Path:
    """A "escada": acurácia de validação do baseline e da vencedora de cada etapa.

    Pontos (e não barras), porque o eixo não começa em zero.
    """
    labels, accs, stds = ["Baseline (SGD, lr=0.01)"], [baseline_acc], [0.0]
    for i, (key, title) in enumerate(stage_titles.items(), start=1):
        row = summarize_stage(key, results_dir).iloc[0]
        labels.append(f"{i}. {title}:\n{row['name']}")
        accs.append(row["val_acc_mean"])
        stds.append(0 if np.isnan(row["val_acc_std"]) else row["val_acc_std"])
    accs, stds = np.array(accs), np.array(stds)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    y = np.arange(len(labels))[::-1]  # baseline em cima, última etapa embaixo
    ax.plot(accs, y, color=MUTED, linewidth=2, zorder=1)
    ax.errorbar(accs, y, xerr=stds, fmt="none", ecolor=INK_2, elinewidth=1, capsize=4)
    colors = ["#9a9a9a"] + [SERIES[0]] * (len(y) - 1)
    ax.scatter(accs, y, s=120, color=colors, edgecolor="white", linewidth=2, zorder=3)
    prevs = np.r_[np.nan, accs[:-1]]
    for yi, a, sd, prev in zip(y, accs, stds, prevs, strict=True):
        delta = "" if np.isnan(prev) else f"  ({100 * (a - prev):+.2f}".replace(".", ",") + " p.p.)"
        ax.text(a + sd + 0.0012, yi, _pct_str(a) + delta, va="center", fontsize=14, color=INK)
    ax.set_yticks(y, labels, fontsize=13)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(np.floor(100 * accs.min() - 0.5) / 100, np.ceil(100 * accs.max() + 1.5) / 100)
    _pct(ax, "x")
    ax.set_xlabel("Acurácia de validação na última época (média ± desvio entre sementes)")
    ax.set_title("Melhoria acumulada: vencedora de cada etapa")
    return _save(fig, "06_progressao.png", fig_dir)


# --------------------------------------------------------------------------------------
# Figuras do teste final
# --------------------------------------------------------------------------------------


def plot_confusion(confusion: np.ndarray, fig_dir: Path = FIG_DIR) -> Path:
    """Matriz de confusão (linhas: classe verdadeira; colunas: classe prevista), em %."""
    cm = confusion / confusion.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(11, 9))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blues", ["#ffffff"] + BLUES)
    ax.imshow(cm, cmap=cmap, vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            v = cm[i, j]
            if v >= 0.01:
                ax.text(
                    j,
                    i,
                    f"{100 * v:.0f}",
                    ha="center",
                    va="center",
                    fontsize=13,
                    color="white" if v > 0.5 else INK,
                )
    ax.set_xticks(range(10), CLASS_NAMES, rotation=40, ha="right")
    ax.set_yticks(range(10), CLASS_NAMES)
    ax.set_xlabel("Classe prevista")
    ax.set_ylabel("Classe verdadeira")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Matriz de confusão no conjunto de teste (% de cada classe verdadeira)")
    return _save(fig, "07_matriz_confusao.png", fig_dir)


def plot_per_class(
    per_class_final: np.ndarray, per_class_base: np.ndarray, fig_dir: Path = FIG_DIR
) -> Path:
    """Acurácia por classe no teste: baseline x configuração final."""
    order = np.argsort(per_class_final)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    y = np.arange(10)
    ax.hlines(y, per_class_base[order], per_class_final[order], color=MUTED, linewidth=3)
    ax.scatter(
        per_class_base[order],
        y,
        s=90,
        color="#9a9a9a",
        edgecolor="white",
        linewidth=2,
        zorder=3,
        label="Baseline",
    )
    ax.scatter(
        per_class_final[order],
        y,
        s=90,
        color=SERIES[0],
        edgecolor="white",
        linewidth=2,
        zorder=3,
        label="Configuração final",
    )
    for yi, v in enumerate(per_class_final[order]):
        ax.text(
            max(v, per_class_base[order][yi]) + 0.006,
            yi,
            _pct_str(v, 1),
            va="center",
            fontsize=13,
            color=INK_2,
        )
    ax.set_yticks(y, [CLASS_NAMES[i] for i in order])
    ax.grid(axis="y", visible=False)
    _pct(ax, "x")
    ax.set_xlim(min(per_class_base.min(), per_class_final.min()) - 0.03, 1.03)
    ax.set_xlabel("Acurácia no teste (média entre sementes)")
    ax.set_title("Acurácia por classe no teste")
    ax.legend(loc="lower right")
    return _save(fig, "08_acuracia_por_classe.png", fig_dir)


def plot_errors(
    data: FashionMNIST, preds: np.ndarray, fig_dir: Path = FIG_DIR, n: int = 12
) -> Path:
    """Exemplos do teste que o modelo final errou (classe real e classe prevista)."""
    x = data.test.x.cpu() * data.std + data.mean
    y = data.test.y.cpu().numpy()
    wrong = np.nonzero(preds != y)[0][:n]
    cols = 6
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3.1 * rows))
    for ax, i in zip(axes.flat, wrong, strict=False):
        ax.imshow(x[i, 0], cmap="gray_r", vmin=0, vmax=1)
        ax.set_title(
            f"real: {CLASS_NAMES[y[i]]}\nprevisto: {CLASS_NAMES[preds[i]]}",
            fontsize=13,
            loc="center",
            linespacing=1.4,
        )
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.subplots_adjust(hspace=0.45, wspace=0.35)
    return _save(fig, "09_erros.png", fig_dir)
