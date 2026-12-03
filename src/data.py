"""Carregamento e preparação do Fashion-MNIST.

O Fashion-MNIST (Xiao et al., 2017) tem 70.000 imagens 28x28 em tons de cinza de
10 tipos de roupas/acessórios: 60.000 para treino e 10.000 para teste.

Divisão usada neste trabalho
----------------------------
- treino    : 50.000 imagens  -> usadas para ajustar os pesos (gradiente)
- validação : 10.000 imagens  -> usadas para COMPARAR configurações de hiperparâmetros
- teste     : 10.000 imagens  -> usadas UMA ÚNICA VEZ, no final, para medir o desempenho
                                 da melhor configuração escolhida

Por que separar validação e teste? Se escolhermos hiperparâmetros olhando o teste,
o teste deixa de ser uma estimativa honesta do desempenho em dados novos (estaríamos
"ajustando" o modelo ao conjunto de teste).

Por desempenho, todo o conjunto fica em um único tensor na memória do dispositivo
(CPU/GPU) e os mini-lotes são fatiados diretamente dele, sem `DataLoader`. Para um
dataset pequeno como este, isso é bem mais rápido e continua simples de entender.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import datasets

# Nomes das 10 classes, na ordem dos rótulos 0..9 do dataset.
CLASS_NAMES = [
    "Camiseta/top",
    "Calça",
    "Suéter",
    "Vestido",
    "Casaco",
    "Sandália",
    "Camisa",
    "Tênis",
    "Bolsa",
    "Bota",
]

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
VAL_SIZE = 10_000
SPLIT_SEED = 0  # semente FIXA da divisão treino/validação (igual para todos os experimentos)


@dataclass
class Split:
    """Um conjunto de dados já em tensores: imagens `x` (N, 1, 28, 28) e rótulos `y` (N,)."""

    x: torch.Tensor
    y: torch.Tensor

    def __len__(self) -> int:
        return len(self.y)

    def to(self, device: torch.device | str) -> Split:
        return Split(self.x.to(device), self.y.to(device))


@dataclass
class FashionMNIST:
    """Os três conjuntos (treino, validação e teste) já normalizados."""

    train: Split
    val: Split
    test: Split
    mean: float
    std: float

    def to(self, device: torch.device | str) -> FashionMNIST:
        return FashionMNIST(
            self.train.to(device), self.val.to(device), self.test.to(device), self.mean, self.std
        )


def load_fashion_mnist(data_dir: Path = DATA_DIR) -> FashionMNIST:
    """Baixa (na primeira vez) e prepara o Fashion-MNIST.

    Passos:
      1. converte os pixels de 0..255 para 0..1;
      2. separa 10.000 imagens do treino original para validação (semente fixa);
      3. normaliza com média e desvio-padrão calculados SOMENTE no treino
         (usar estatísticas da validação/teste seria "vazar" informação).
    """
    raw_train = datasets.FashionMNIST(data_dir, train=True, download=True)
    raw_test = datasets.FashionMNIST(data_dir, train=False, download=True)

    # uint8 (N, 28, 28) -> float (N, 1, 28, 28) em [0, 1]
    x_full = raw_train.data.float().unsqueeze(1) / 255.0
    y_full = raw_train.targets.clone()
    x_test = raw_test.data.float().unsqueeze(1) / 255.0
    y_test = raw_test.targets.clone()

    # Divisão treino/validação reprodutível.
    generator = torch.Generator().manual_seed(SPLIT_SEED)
    perm = torch.randperm(len(y_full), generator=generator)
    val_idx, train_idx = perm[:VAL_SIZE], perm[VAL_SIZE:]
    x_train, y_train = x_full[train_idx], y_full[train_idx]
    x_val, y_val = x_full[val_idx], y_full[val_idx]

    # Normalização (padronização): média 0 e desvio 1 no conjunto de treino.
    mean, std = x_train.mean().item(), x_train.std().item()

    def norm(x: torch.Tensor) -> torch.Tensor:
        return (x - mean) / std

    return FashionMNIST(
        train=Split(norm(x_train), y_train),
        val=Split(norm(x_val), y_val),
        test=Split(norm(x_test), y_test),
        mean=mean,
        std=std,
    )


def iterate_minibatches(
    split: Split, batch_size: int, shuffle: bool, generator: torch.Generator | None = None
):
    """Gera mini-lotes `(x, y)` percorrendo o conjunto uma vez (uma "época").

    Com `shuffle=True`, a ordem dos exemplos é embaralhada a cada época — isso é o
    "estocástico" do Gradiente Descendente Estocástico (SGD).
    """
    n = len(split)
    if shuffle:
        order = torch.randperm(n, generator=generator).to(split.x.device)
    else:
        order = torch.arange(n, device=split.x.device)
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        yield split.x[idx], split.y[idx]


def augment_batch(x: torch.Tensor, max_shift: int = 2) -> torch.Tensor:
    """Aumento de dados (data augmentation) aplicado a um mini-lote, no próprio dispositivo.

    Para cada imagem do lote, de forma aleatória:
      - espelha horizontalmente com probabilidade 0,5 (uma camiseta espelhada
        continua sendo uma camiseta);
      - desloca até `max_shift` pixels na horizontal e na vertical.

    O modelo nunca vê exatamente a mesma imagem duas vezes, o que funciona como
    regularização: fica mais difícil "decorar" o conjunto de treino.
    """
    n = x.shape[0]
    # Espelhamento horizontal em ~metade das imagens.
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip.view(n, 1, 1, 1), x.flip(-1), x)

    # Translação via transformação afim (grid_sample). Coordenadas normalizadas em [-1, 1]:
    # um deslocamento de k pixels equivale a 2k/28.
    shifts = torch.randint(-max_shift, max_shift + 1, (n, 2), device=x.device).float() * (2 / 28)
    theta = torch.zeros(n, 2, 3, device=x.device)
    theta[:, 0, 0] = 1.0
    theta[:, 1, 1] = 1.0
    theta[:, :, 2] = shifts
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    # padding_mode="border": a borda das imagens é fundo, então repetir a borda é seguro.
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)
