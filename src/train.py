"""Configuração de um experimento e o laço de treinamento.

Um experimento é descrito por um `TrainConfig` (todos os hiperparâmetros em um só
lugar). A função `train_model` treina a rede com essa configuração e devolve o
histórico de métricas por época, que depois é salvo em JSON.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field, replace

import torch
from torch import nn

from .data import FashionMNIST, Split, augment_batch, iterate_minibatches
from .model import MLP, initialize_weights


@dataclass(frozen=True)
class TrainConfig:
    """Todos os hiperparâmetros de um experimento.

    Atributos:
        name: rótulo legível (aparece nos gráficos).
        init: esquema de inicialização (ver `model.INIT_SCHEMES`).
        optimizer: "sgd", "rmsprop", "adam" ou "adamw".
        lr: taxa de aprendizado (learning rate) inicial.
        momentum: momento do SGD (0 = SGD "puro"). Ignorado por Adam/AdamW, que têm um
            momento embutido (beta1 = 0,9).
        nesterov: usa o momento de Nesterov (só para SGD com momentum > 0).
        scheduler: escalonamento da taxa de aprendizado ao longo das épocas:
            "constant" (fixa), "step" (divide por 10 em 50% e 75% das épocas) ou
            "cosine" (decai suavemente até ~0 seguindo um cosseno).
        weight_decay: força da regularização L2 (0 = sem L2).
        dropout: probabilidade de dropout nas camadas ocultas (0 = sem dropout).
        augment: usa aumento de dados (espelhamento + deslocamento) no treino.
        epochs: número de passagens completas pelo conjunto de treino.
        batch_size: tamanho do mini-lote.
        hidden_sizes: tamanhos das camadas ocultas do MLP.
        seed: semente aleatória (inicialização dos pesos, ordem dos lotes, dropout...).
    """

    name: str = "baseline"
    init: str = "pytorch"
    optimizer: str = "sgd"
    lr: float = 0.01
    momentum: float = 0.0
    nesterov: bool = False
    scheduler: str = "constant"
    weight_decay: float = 0.0
    dropout: float = 0.0
    augment: bool = False
    epochs: int = 30
    batch_size: int = 128
    hidden_sizes: tuple[int, ...] = field(default=(512, 256, 128))
    seed: int = 0

    def with_(self, **changes) -> TrainConfig:
        """Cópia da configuração com alguns campos alterados."""
        return replace(self, **changes)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hidden_sizes"] = list(self.hidden_sizes)
        return d

    @staticmethod
    def from_dict(d: dict) -> TrainConfig:
        d = dict(d)
        d["hidden_sizes"] = tuple(d["hidden_sizes"])
        return TrainConfig(**d)


def build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    """Cria o otimizador descrito na configuração.

    - SGD:     w <- w - lr * v,  com  v <- momentum * v + g   (g = gradiente)
    - RMSProp: divide o gradiente pela raiz de uma média móvel de g² (passo adaptativo
               por parâmetro).
    - Adam:    combina momento (média móvel de g) com RMSProp (média móvel de g²),
               com correção de viés.
    - AdamW:   Adam com decaimento de pesos "desacoplado" (Loshchilov & Hutter, 2019).

    Sobre o weight_decay (L2): no SGD, somar `weight_decay * w` ao gradiente é
    exatamente regularização L2. No Adam, esse termo também é dividido pela escala
    adaptativa, o que enfraquece a regularização; o AdamW corrige isso.
    """
    params = model.parameters()
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(
            params,
            lr=cfg.lr,
            momentum=cfg.momentum,
            nesterov=cfg.nesterov and cfg.momentum > 0,
            weight_decay=cfg.weight_decay,
        )
    if cfg.optimizer == "rmsprop":
        return torch.optim.RMSprop(params, lr=cfg.lr, alpha=0.99, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adam":
        return torch.optim.Adam(
            params, lr=cfg.lr, betas=(0.9, 0.999), weight_decay=cfg.weight_decay
        )
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(
            params, lr=cfg.lr, betas=(0.9, 0.999), weight_decay=cfg.weight_decay
        )
    raise ValueError(f"Otimizador desconhecido: {cfg.optimizer!r}")


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: TrainConfig
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Cria o escalonador da taxa de aprendizado (chamado uma vez ao fim de cada época)."""
    if cfg.scheduler == "constant":
        return None
    if cfg.scheduler == "step":
        # Divide a taxa por 10 na metade e em 3/4 do treino (ex.: após as épocas 15 e 22, de 30).
        milestones = [cfg.epochs // 2, (3 * cfg.epochs) // 4]
        return torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    raise ValueError(f"Escalonador desconhecido: {cfg.scheduler!r}")


def get_device() -> torch.device:
    """Escolhe o dispositivo: GPU NVIDIA (cuda), GPU Apple (mps) ou CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model: nn.Module, split: Split, batch_size: int = 2048) -> tuple[float, float]:
    """Perda média (entropia cruzada) e acurácia do modelo em um conjunto."""
    model.eval()  # desliga o dropout
    total_loss = torch.zeros((), device=split.x.device)
    correct = torch.zeros((), device=split.x.device)
    for x, y in iterate_minibatches(split, batch_size, shuffle=False):
        logits = model(x)
        total_loss += nn.functional.cross_entropy(logits, y, reduction="sum")
        correct += (logits.argmax(dim=1) == y).sum()
    n = len(split)
    return total_loss.item() / n, correct.item() / n


@torch.no_grad()
def predict(model: nn.Module, split: Split, batch_size: int = 2048) -> torch.Tensor:
    """Classe prevista para cada exemplo do conjunto."""
    model.eval()
    preds = [model(x).argmax(dim=1) for x, _ in iterate_minibatches(split, batch_size, False)]
    return torch.cat(preds)


def train_model(
    cfg: TrainConfig,
    data: FashionMNIST,
    device: torch.device | None = None,
    log_every: int = 25,
    verbose: bool = False,
) -> tuple[MLP, dict]:
    """Treina um MLP com a configuração `cfg` e devolve `(modelo, histórico)`.

    O histórico contém, por época: perda/acurácia de treino e de validação, taxa de
    aprendizado e tempo. Contém também a perda de treino a cada `log_every` passos
    (curva "por iteração", útil para ver o início do treinamento).

    Se a perda virar NaN/infinito (o treino "divergiu"), o treino é interrompido e o
    histórico é marcado com `diverged = True`.
    """
    device = device or get_device()
    data = data.to(device)

    # Reprodutibilidade: a mesma semente gera os mesmos pesos iniciais e a mesma ordem.
    torch.manual_seed(cfg.seed)
    batch_order = torch.Generator().manual_seed(cfg.seed)

    model = MLP(cfg.hidden_sizes, dropout=cfg.dropout)
    initialize_weights(model, cfg.init)
    model.to(device)

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    loss_fn = nn.CrossEntropyLoss()

    # train_loss/train_acc: médias durante a época (com dropout/aumento ligados, como o
    #   otimizador "vê" os dados);
    # train_eval_*: medidas no fim da época em modo de avaliação (sem dropout/aumento),
    #   comparáveis com a validação -> usadas para medir o sobreajuste (gap).
    hist: dict = {
        "epoch": [],
        "lr": [],
        "train_loss": [],
        "train_acc": [],
        "train_eval_loss": [],
        "train_eval_acc": [],
        "val_loss": [],
        "val_acc": [],
        "time": [],
        "step": [],
        "step_loss": [],
        "diverged": False,
    }
    # Métricas antes de treinar (época 0), para os gráficos começarem do ponto inicial.
    val_loss, val_acc = evaluate(model, data.val)
    train_loss0, train_acc0 = evaluate(model, data.train)
    for key, value in zip(
        [
            "epoch",
            "lr",
            "train_loss",
            "train_acc",
            "train_eval_loss",
            "train_eval_acc",
            "val_loss",
            "val_acc",
            "time",
        ],
        [0, cfg.lr, train_loss0, train_acc0, train_loss0, train_acc0, val_loss, val_acc, 0.0],
        strict=True,
    ):
        hist[key].append(value)

    step, start = 0, time.perf_counter()
    step_losses: list[torch.Tensor] = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()  # liga o dropout
        lr_this_epoch = optimizer.param_groups[0]["lr"]
        run_loss = torch.zeros((), device=device)
        run_correct = torch.zeros((), device=device)

        for x, y in iterate_minibatches(data.train, cfg.batch_size, True, batch_order):
            if cfg.augment:
                x = augment_batch(x)
            # --- o passo de treinamento em 5 linhas ---
            logits = model(x)  # 1) forward: calcula as previsões
            loss = loss_fn(logits, y)  # 2) mede o erro (entropia cruzada)
            optimizer.zero_grad()  # 3) zera os gradientes do passo anterior
            loss.backward()  # 4) backpropagation: calcula os gradientes
            optimizer.step()  # 5) atualiza os pesos com o otimizador

            run_loss += loss.detach() * len(y)
            run_correct += (logits.argmax(1) == y).sum()
            if step % log_every == 0:
                step_losses.append(loss.detach())
                hist["step"].append(step)
            step += 1

        train_loss = run_loss.item() / len(data.train)
        if not math.isfinite(train_loss):
            hist["diverged"] = True
            if verbose:
                print(f"  época {epoch}: perda não finita -> treino divergiu, interrompendo")
            break

        val_loss, val_acc = evaluate(model, data.val)
        train_eval_loss, train_eval_acc = evaluate(model, data.train)
        hist["epoch"].append(epoch)
        hist["lr"].append(lr_this_epoch)
        hist["train_loss"].append(train_loss)
        hist["train_acc"].append(run_correct.item() / len(data.train))
        hist["train_eval_loss"].append(train_eval_loss)
        hist["train_eval_acc"].append(train_eval_acc)
        hist["val_loss"].append(val_loss)
        hist["val_acc"].append(val_acc)
        hist["time"].append(time.perf_counter() - start)
        if scheduler is not None:
            scheduler.step()
        if verbose:
            print(
                f"  época {epoch:2d} | lr {lr_this_epoch:.2e} | treino: perda "
                f"{train_loss:.4f} acc {hist['train_acc'][-1]:.4f} | validação: perda "
                f"{val_loss:.4f} acc {val_acc:.4f}"
            )

    hist["step_loss"] = [v.item() for v in step_losses][: len(hist["step"])]
    hist["step"] = hist["step"][: len(hist["step_loss"])]
    return model, hist
