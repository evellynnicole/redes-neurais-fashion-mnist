"""Testes rápidos das peças do projeto (rodam em segundos, sem baixar o dataset).

Uso:
    uv run pytest
"""

from __future__ import annotations

import math

import pytest
import torch

from src.data import FashionMNIST, Split, augment_batch, iterate_minibatches
from src.experiments import BASELINE, STAGES
from src.model import INIT_SCHEMES, MLP, count_parameters, initialize_weights
from src.results import epochs_to_reach, slugify, summarize_run
from src.train import TrainConfig, build_optimizer, build_scheduler, train_model


def synthetic_data(n_train: int = 512, n_eval: int = 256, seed: int = 0) -> FashionMNIST:
    """Dados falsos 28x28 com 10 classes FÁCEIS: a classe define em qual linha há pixels acesos."""
    g = torch.Generator().manual_seed(seed)

    def make(n: int) -> Split:
        y = torch.randint(0, 10, (n,), generator=g)
        x = 0.1 * torch.randn(n, 1, 28, 28, generator=g)
        for i, label in enumerate(y):
            x[i, 0, 2 + 2 * label, :] += 2.0
        return Split(x, y)

    return FashionMNIST(make(n_train), make(n_eval), make(n_eval), mean=0.0, std=1.0)


def test_mlp_saida_e_numero_de_parametros():
    model = MLP((512, 256, 128))
    out = model(torch.randn(4, 1, 28, 28))
    assert out.shape == (4, 10)
    # 784*512+512 + 512*256+256 + 256*128+128 + 128*10+10
    assert count_parameters(model) == 567_434


@pytest.mark.parametrize("scheme", list(INIT_SCHEMES))
def test_inicializacoes_validas(scheme):
    model = MLP((256, 128))
    initialize_weights(model, scheme)
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_desvio_padrao_das_inicializacoes():
    torch.manual_seed(0)
    model = MLP((512,))
    first = model.linear_layers()[0]  # 784 entradas
    initialize_weights(model, "he")
    assert first.weight.std().item() == pytest.approx(math.sqrt(2 / 784), rel=0.05)
    initialize_weights(model, "normal_0.01")
    assert first.weight.std().item() == pytest.approx(0.01, rel=0.05)
    initialize_weights(model, "xavier")
    assert first.weight.std().item() == pytest.approx(math.sqrt(2 / (784 + 512)), rel=0.05)
    assert torch.all(first.bias == 0)


def test_inicializacao_desconhecida_gera_erro():
    with pytest.raises(ValueError):
        initialize_weights(MLP((8,)), "inexistente")


def test_minibatches_cobrem_o_conjunto_uma_vez():
    split = Split(torch.arange(10).float().view(10, 1, 1, 1), torch.arange(10))
    seen = torch.cat([y for _, y in iterate_minibatches(split, 3, shuffle=True)])
    assert sorted(seen.tolist()) == list(range(10))


def test_aumento_de_dados_preserva_formato():
    x = torch.randn(8, 1, 28, 28)
    out = augment_batch(x)
    assert out.shape == x.shape
    assert not torch.equal(out, x)


@pytest.mark.parametrize("opt", ["sgd", "rmsprop", "adam", "adamw"])
def test_otimizadores(opt):
    model = MLP((16,))
    optim = build_optimizer(model, TrainConfig(optimizer=opt, lr=0.1, momentum=0.9))
    assert optim.param_groups[0]["lr"] == 0.1


def test_escalonador_em_degraus_divide_por_10():
    model = MLP((16,))
    cfg = TrainConfig(lr=1.0, scheduler="step", epochs=8)  # marcos nas épocas 4 e 6
    optim = build_optimizer(model, cfg)
    sched = build_scheduler(optim, cfg)
    lrs = []
    for _ in range(cfg.epochs):
        lrs.append(optim.param_groups[0]["lr"])
        optim.step()
        sched.step()
    assert lrs == pytest.approx([1, 1, 1, 1, 0.1, 0.1, 0.01, 0.01])


def test_treino_aprende_problema_facil():
    data = synthetic_data()
    cfg = TrainConfig(init="he", lr=0.05, momentum=0.9, epochs=3, batch_size=64)
    _, hist = train_model(cfg, data, device=torch.device("cpu"))
    assert not hist["diverged"]
    assert len(hist["val_acc"]) == cfg.epochs + 1  # época 0 + 3 épocas
    assert hist["train_loss"][-1] < hist["train_loss"][0]
    assert hist["val_acc"][-1] > 0.9


def test_treino_detecta_divergencia():
    data = synthetic_data()
    cfg = TrainConfig(init="normal_1", lr=0.5, momentum=0.9, epochs=3, batch_size=64)
    _, hist = train_model(cfg, data, device=torch.device("cpu"))
    assert hist["diverged"]


def test_treino_reprodutivel_com_mesma_semente():
    data = synthetic_data()
    cfg = TrainConfig(init="he", lr=0.05, momentum=0.9, epochs=1, batch_size=64, dropout=0.2)
    _, h1 = train_model(cfg, data, device=torch.device("cpu"))
    _, h2 = train_model(cfg, data, device=torch.device("cpu"))
    assert h1["val_loss"] == h2["val_loss"]


def test_config_ida_e_volta_por_dicionario():
    cfg = BASELINE.with_(lr=0.123, hidden_sizes=(32, 16))
    assert TrainConfig.from_dict(cfg.to_dict()) == cfg


def test_etapas_geram_configuracoes_com_nomes_unicos():
    best = BASELINE
    for stage in STAGES:
        configs = stage.make_configs(best)
        names = [c.name for c in configs]
        assert len(names) == len(set(names)), stage.key
        assert len({slugify(n) for n in names}) == len(names), stage.key
        best = configs[0]


def test_resumo_de_execucao():
    hist = {
        "diverged": False,
        "val_acc": [0.1, 0.8, 0.86, 0.85],
        "val_loss": [2.3, 0.6, 0.4, 0.45],
        "train_eval_acc": [0.1, 0.8, 0.9, 0.95],
        "time": [0, 1, 2, 3],
    }
    run = {"config": {"name": "x", "seed": 0}, "history": hist}
    s = summarize_run(run)
    assert s["best_epoch"] == 2
    assert s["gap"] == pytest.approx(0.10)
    assert epochs_to_reach(hist["val_acc"]) == 2
    assert math.isnan(epochs_to_reach([0.1, 0.2]))


def test_slugify():
    assert slugify("SGD+Nesterov 0.9, lr=0.1") == "sgd-nesterov-0.9-lr-0.1"
    assert slugify("Inicialização σ=1") == "inicializacao-1"
