"""A rede neural usada nos experimentos e os esquemas de inicialização de pesos.

Arquitetura: Perceptron Multicamadas (MLP)
------------------------------------------
    imagem 28x28 -> achatada em 784 valores
    -> Linear(784, 512) -> ReLU -> Dropout
    -> Linear(512, 256) -> ReLU -> Dropout
    -> Linear(256, 128) -> ReLU -> Dropout
    -> Linear(128, 10)  -> 10 "logits" (um por classe)

A função de perda (entropia cruzada) aplica o softmax aos logits internamente.

Por que um MLP e não uma rede convolucional? O objetivo do trabalho é estudar
QUESTÕES DE TREINAMENTO (inicialização, taxa de aprendizado, otimizador...). Um MLP
é simples de explicar e muito rápido de treinar, o que permite rodar dezenas de
experimentos, com repetições, em poucos minutos. Tudo o que é estudado aqui vale
também para redes convolucionais.
"""

from __future__ import annotations

import math

import torch
from torch import nn

# Esquemas de inicialização disponíveis (nome -> descrição curta, usada nos gráficos).
INIT_SCHEMES = {
    "pytorch": "Padrão do PyTorch",
    "normal_0.01": "Normal pequena (σ=0.01)",
    "normal_1": "Normal grande (σ=1)",
    "xavier": "Xavier/Glorot (uniforme)",
    "he": "He/Kaiming (normal)",
}


class MLP(nn.Module):
    """Perceptron multicamadas com ReLU e dropout opcional.

    Args:
        hidden_sizes: número de neurônios em cada camada oculta.
        dropout: probabilidade de "desligar" cada neurônio oculto durante o treino
            (0 = sem dropout). No modo de avaliação (`model.eval()`) o dropout é desativado.
        in_features: tamanho da entrada (28*28 = 784 pixels).
        num_classes: número de classes (10).
    """

    def __init__(
        self,
        hidden_sizes: tuple[int, ...] = (512, 256, 128),
        dropout: float = 0.0,
        in_features: int = 28 * 28,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Flatten()]
        prev = in_features
        for size in hidden_sizes:
            layers += [nn.Linear(prev, size), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = size
        layers.append(nn.Linear(prev, num_classes))  # camada de saída: sem ativação
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def linear_layers(self) -> list[nn.Linear]:
        """Lista das camadas lineares (onde estão os pesos que inicializamos)."""
        return [m for m in self.modules() if isinstance(m, nn.Linear)]


def initialize_weights(model: nn.Module, scheme: str) -> None:
    """Inicializa os pesos de todas as camadas lineares do modelo.

    A ideia central: a variância das ativações deve se manter aproximadamente
    constante de camada em camada. Se os pesos forem pequenos demais, o sinal
    "some" (gradientes desaparecem); se forem grandes demais, o sinal "explode".

    Esquemas (n_in = número de entradas da camada, n_out = número de saídas):
      - "pytorch"     : padrão do PyTorch, U(-1/√n_in, 1/√n_in) (variância 1/(3·n_in)).
      - "normal_0.01" : N(0, 0,01²) — "pesos pequenos aleatórios", ingênuo; o sinal some.
      - "normal_1"    : N(0, 1) — pesos grandes demais; o sinal explode.
      - "xavier"      : Glorot & Bengio (2010), U(-a, a) com a = √(6/(n_in+n_out)),
                        variância 2/(n_in+n_out). Pensado para tanh/sigmoide.
      - "he"          : He et al. (2015), N(0, 2/n_in). Pensado para ReLU, que zera
                        metade das ativações (por isso o fator 2).
    Os vieses (bias) começam em zero em todos os esquemas, exceto "pytorch", que usa o
    padrão da biblioteca.
    """
    if scheme not in INIT_SCHEMES:
        raise ValueError(f"Inicialização desconhecida: {scheme!r}. Opções: {list(INIT_SCHEMES)}")
    if scheme == "pytorch":
        return  # o PyTorch já inicializa as camadas ao criá-las

    for layer in (m for m in model.modules() if isinstance(m, nn.Linear)):
        if scheme == "normal_0.01":
            nn.init.normal_(layer.weight, mean=0.0, std=0.01)
        elif scheme == "normal_1":
            nn.init.normal_(layer.weight, mean=0.0, std=1.0)
        elif scheme == "xavier":
            nn.init.xavier_uniform_(layer.weight)
        elif scheme == "he":
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
        nn.init.zeros_(layer.bias)


@torch.no_grad()
def activation_stds(model: MLP, x: torch.Tensor) -> list[float]:
    """Desvio-padrão das ativações após cada camada oculta (após a ReLU).

    Usado para visualizar o efeito da inicialização: com uma boa inicialização,
    os desvios ficam na mesma ordem de grandeza em todas as camadas.
    """
    stds = []
    h = x.flatten(1)
    for module in model.net:
        if isinstance(module, nn.Flatten):
            continue
        h = module(h)
        if isinstance(module, nn.ReLU):
            stds.append(h.std().item())
    return stds


def count_parameters(model: nn.Module) -> int:
    """Número total de parâmetros treináveis."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def he_std(fan_in: int) -> float:
    """Desvio-padrão da inicialização de He para uma camada com `fan_in` entradas."""
    return math.sqrt(2.0 / fan_in)
