"""O plano experimental: quais configurações são testadas em cada etapa.

Estratégia: busca gulosa (coordenada por coordenada)
---------------------------------------------------
Testar TODAS as combinações de hiperparâmetros (busca em grade completa) seria caro:
5 inicializações x 4 taxas x 3 momentos x 7 otimizadores x 3 escalonadores x 7
regularizações = 8.820 combinações! Em vez disso, fazemos uma busca em etapas:

  etapa 1: varia a INICIALIZAÇÃO                     (o resto fixo no baseline)
  etapa 2: varia LEARNING RATE x MOMENTUM (grade)    (usando a melhor inicialização)
  etapa 3: varia o OTIMIZADOR (SGD, RMSProp, Adam), cada um com sua taxa
  etapa 4: varia o ESCALONAMENTO do learning rate
  etapa 5: varia a REGULARIZAÇÃO

Ao fim de cada etapa, a configuração com maior acurácia média de VALIDAÇÃO (na
última época, média entre as sementes) é escolhida e vira o ponto de partida da
etapa seguinte. Limitação: interações entre hiperparâmetros de etapas diferentes
não são exploradas por completo (por isso a etapa 2 é uma grade conjunta: taxa de
aprendizado e momento interagem fortemente).

Cada configuração é treinada com várias sementes aleatórias, para separar o efeito
real do hiperparâmetro da variação "de sorte" entre execuções.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .model import INIT_SCHEMES
from .train import TrainConfig

# Ponto de partida: um treinamento "ingênuo", como um iniciante faria.
BASELINE = TrainConfig(
    name="Baseline (SGD simples)",
    init="pytorch",
    optimizer="sgd",
    lr=0.01,
    momentum=0.0,
    scheduler="constant",
    weight_decay=0.0,
    dropout=0.0,
    augment=False,
    epochs=30,
    batch_size=128,
)

L2_LAMBDA = 5e-4  # força da regularização L2 (weight decay)
ADAMW_DECAY = 0.05  # decaimento desacoplado do AdamW (escala diferente: multiplica o lr)


@dataclass(frozen=True)
class Stage:
    """Uma etapa do plano experimental.

    Atributos:
        key: identificador curto (nome da pasta dos resultados).
        title: título legível (gráficos e vídeo).
        question: a pergunta que a etapa tenta responder.
        make_configs: função que recebe a melhor configuração até agora e devolve as
            variações a testar nesta etapa.
    """

    key: str
    title: str
    question: str
    make_configs: Callable[[TrainConfig], list[TrainConfig]]


def _init_configs(best: TrainConfig) -> list[TrainConfig]:
    return [best.with_(name=INIT_SCHEMES[s], init=s) for s in INIT_SCHEMES]


def _lr_momentum_configs(best: TrainConfig) -> list[TrainConfig]:
    configs = []
    for lr in [0.001, 0.01, 0.1, 0.5]:
        configs.append(best.with_(name=f"SGD, lr={lr:g}", lr=lr, momentum=0.0, nesterov=False))
        configs.append(
            best.with_(name=f"SGD+momentum 0.9, lr={lr:g}", lr=lr, momentum=0.9, nesterov=False)
        )
        configs.append(
            best.with_(name=f"SGD+Nesterov 0.9, lr={lr:g}", lr=lr, momentum=0.9, nesterov=True)
        )
    return configs


def _optimizer_configs(best: TrainConfig) -> list[TrainConfig]:
    # O melhor SGD da etapa anterior entra como referência.
    configs = [best.with_(name=f"SGD ({_sgd_label(best)})")]
    for opt, label in [("rmsprop", "RMSProp"), ("adam", "Adam")]:
        for lr in [1e-2, 1e-3, 1e-4]:
            configs.append(
                best.with_(
                    name=f"{label}, lr={lr:g}", optimizer=opt, lr=lr, momentum=0.0, nesterov=False
                )
            )
    return configs


def _sgd_label(cfg: TrainConfig) -> str:
    if cfg.momentum == 0:
        return f"lr={cfg.lr:g}"
    kind = "Nesterov" if cfg.nesterov else "momentum"
    return f"{kind} {cfg.momentum:g}, lr={cfg.lr:g}"


def _scheduler_configs(best: TrainConfig) -> list[TrainConfig]:
    return [
        best.with_(name="Constante", scheduler="constant"),
        best.with_(name="Degraus (÷10 em 50% e 75%)", scheduler="step"),
        best.with_(name="Cosseno", scheduler="cosine"),
    ]


def _regularization_configs(best: TrainConfig) -> list[TrainConfig]:
    plain = best.with_(weight_decay=0.0, dropout=0.0, augment=False)
    configs = [
        plain.with_(name="Sem regularização"),
        plain.with_(name=f"L2 (λ={L2_LAMBDA:g})", weight_decay=L2_LAMBDA),
    ]
    if plain.optimizer == "adam":
        # Com Adam, o L2 "clássico" é enfraquecido pela escala adaptativa: testamos também
        # o decaimento desacoplado do AdamW.
        configs.append(
            plain.with_(
                name=f"AdamW (decaimento {ADAMW_DECAY:g})",
                optimizer="adamw",
                weight_decay=ADAMW_DECAY,
            )
        )
    configs += [
        plain.with_(name="Dropout 0.2", dropout=0.2),
        plain.with_(name="Dropout 0.5", dropout=0.5),
        plain.with_(name="Aumento de dados", augment=True),
        plain.with_(name="Dropout 0.2 + aumento de dados", dropout=0.2, augment=True),
    ]
    return configs


STAGES: list[Stage] = [
    Stage(
        "1_inicializacao",
        "Inicialização dos pesos",
        "Como os pesos iniciais afetam a velocidade e a estabilidade do treino?",
        _init_configs,
    ),
    Stage(
        "2_lr_momentum",
        "Learning rate e momentum",
        "Qual taxa de aprendizado usar, e como ela interage com o momentum?",
        _lr_momentum_configs,
    ),
    Stage(
        "3_otimizador",
        "Algoritmo de otimização",
        "SGD com momentum, RMSProp ou Adam? Cada um com qual taxa?",
        _optimizer_configs,
    ),
    Stage(
        "4_escalonamento",
        "Escalonamento do learning rate",
        "Vale a pena reduzir a taxa de aprendizado ao longo do treino?",
        _scheduler_configs,
    ),
    Stage(
        "5_regularizacao",
        "Regularização",
        "Como reduzir o sobreajuste (overfitting) e generalizar melhor?",
        _regularization_configs,
    ),
]

STAGE_BY_KEY = {s.key: s for s in STAGES}
