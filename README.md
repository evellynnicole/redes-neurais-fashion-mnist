# Questões de treinamento de redes neurais no Fashion-MNIST

Trabalho da disciplina de Redes Neurais: treinar e avaliar uma rede neural e **medir
experimentalmente** o efeito de cada decisão de treinamento:

| Questão de treinamento | Variações testadas |
|---|---|
| Inicialização dos parâmetros | padrão do PyTorch, normal pequena (σ=0,01), normal grande (σ=1), Xavier/Glorot, He/Kaiming |
| Learning rate | 0,001 · 0,01 · 0,1 · 0,5 (SGD) e 0,01 · 0,001 · 0,0001 (RMSProp e Adam) |
| Momentum | sem momentum, momentum clássico 0,9, momentum de Nesterov 0,9 |
| Algoritmo de otimização | SGD, RMSProp, Adam |
| Escalonamento do learning rate | constante, degraus (÷10 em 50% e 75% do treino), cosseno |
| Regularização | L2 (weight decay), dropout 0,2 e 0,5, aumento de dados, combinações |

Cada configuração foi treinada **3 vezes, com sementes aleatórias diferentes**, por 30
épocas: ao todo, mais de 100 treinamentos. Todos os números abaixo são reproduzíveis com
os comandos da seção [Como rodar](#como-rodar).

**Vídeo de apresentação:** [assistir no Google Drive](https://drive.google.com/file/d/1zOS1N9-B5ZHQpA3fo9xU3H7kX2hlylIe/view?usp=sharing) · roteiro em
[`video/roteiro.md`](video/roteiro.md) · legendas em [`video/apresentacao.srt`](video/apresentacao.srt)

## Resultado principal

| | Baseline | Configuração final |
|---|---|---|
| Inicialização | padrão do PyTorch | **Xavier/Glorot (uniforme)** |
| Otimizador | SGD, lr = 0,01, sem momentum | **AdamW, lr = 0,001, decaimento de pesos 0,05** |
| Escalonamento do lr | constante | **degraus: ÷10 após as épocas 15 e 22** |
| Regularização | nenhuma | **decaimento de pesos desacoplado (AdamW)** |
| **Acurácia no teste** (5 sementes) | 87,35% ± 0,17 | **90,02% ± 0,07** |
| Perda no teste (entropia cruzada) | 0,36 | 0,42 |

Mesma rede, mesmos dados e mesmas 30 épocas: só mudar **como** a rede é treinada deu
**+2,7 pontos percentuais** de acurácia no teste, ou cerca de **21% menos erros**.

Há uma ressalva: a perda de teste da configuração final é **maior** que a do baseline.
O modelo erra menos, mas, quando erra, erra com mais confiança, porque a escolha foi feita
pela acurácia. Se as probabilidades previstas importam, *dropout 0,2* ou *L2* são
alternativas com a mesma acurácia de validação e cerca de 25–30% menos perda (ver etapa 5).

![Melhoria acumulada por etapa](figuras/06_progressao.png)

## Resultados por etapa

Os valores são a acurácia de validação na última época, média ± desvio-padrão de 3
sementes. A tabela completa está em [`resultados/resumo.csv`](resultados/resumo.csv).

### 1. Inicialização dos pesos

![Ativações após a inicialização](figuras/01_init_ativacoes.png)
![Curvas da etapa 1](figuras/1_inicializacao_curvas.png)

| Inicialização | Acurácia val. | Épocas até 85% |
|---|---|---|
| **Xavier/Glorot** | **88,26% ± 0,19** | 4 |
| He/Kaiming | 87,91% ± 0,14 | 4 |
| Padrão do PyTorch | 87,53% ± 0,13 | 11 |
| Normal pequena (σ = 0,01) | 84,94% ± 0,85 | ~28 (uma semente não chegou) |
| Normal grande (σ = 1) | divergiu (3/3) | — |

- Com σ = 1 as ativações explodem: a perda inicial é ~40.000 e vira NaN já no 1º passo.
- Com σ = 0,01 o sinal some: a perda fica parada em ln(10) ≈ 2,3, que é a perda de um chute
  aleatório entre 10 classes, durante as primeiras épocas.
- Xavier e He mantêm a escala das ativações e treinam rápido. Com só 3 camadas ocultas, a
  diferença entre as duas é pequena.

### 2. Learning rate × momentum

![Mapa de calor lr × momentum](figuras/2_lr_momentum_heatmap.png)
![Curvas da etapa 2](figuras/2_lr_momentum_curvas.png)

- **Taxa pequena demais** (SGD, lr = 0,001): 29,5 épocas para chegar a 85%. **Grande demais**
  (lr = 0,5): diverge (2/3 sementes sem momentum; 3/3 com momentum).
- **Momentum** multiplica o passo efetivo por ≈ 1/(1−β) = 10: com lr = 0,001 o momentum leva
  de 84,99% para 88,45%; com lr = 0,5 ele faz o treino divergir sempre.
- As três melhores (Nesterov lr = 0,1: 88,89%; momentum lr = 0,01: 88,89%; Nesterov
  lr = 0,01: 88,88%) **empatam** dentro do desvio-padrão.

### 3. Otimizador

![Curvas da etapa 3](figuras/3_otimizador_curvas.png)

| Otimizador | lr = 0,01 | lr = 0,001 | lr = 0,0001 |
|---|---|---|---|
| RMSProp | 83,96% ± 3,52 (instável) | 88,74% ± 0,77 | 88,89% ± 0,24 |
| Adam | 87,20% ± 0,22 | **89,03% ± 0,21** | 88,96% ± 0,14 |
| SGD + Nesterov (lr = 0,1) | | 88,89% ± 0,32 | |

- Bem ajustados, SGD com momentum, RMSProp e Adam **empatam** (diferença de 0,14 p.p.).
- Cada otimizador tem sua faixa de taxa: ~10⁻³–10⁻⁴ para os adaptativos e ~10⁻²–10⁻¹ para o
  SGD com momentum.

### 4. Escalonamento do learning rate

![Curvas da etapa 4](figuras/4_escalonamento_curvas.png)

| Escalonamento | Acurácia val. |
|---|---|
| **Degraus** (÷10 após as épocas 15 e 22) | **90,02% ± 0,21** |
| Cosseno | 89,93% ± 0,15 |
| Constante | 89,03% ± 0,21 |

- Foi o **maior ganho isolado** (+1,0 p.p.), sem nenhuma época a mais. A acurácia dá um
  salto logo depois que a taxa cai.

### 5. Regularização

![Gap entre treino e validação](figuras/5_regularizacao_gap.png)
![Curvas da etapa 5](figuras/5_regularizacao_curvas.png)

| Regularização | Acurácia val. | Gap treino−val. | Perda val. |
|---|---|---|---|
| **AdamW** (decaimento 0,05) | **90,13% ± 0,17** | 8,2 p.p. | 0,401 |
| Sem regularização | 90,02% ± 0,21 | 8,5 p.p. | 0,434 |
| Dropout 0,2 | 90,01% ± 0,18 | 5,4 p.p. | 0,316 |
| L2 (λ = 0,0005) | 89,91% ± 0,09 | 6,3 p.p. | **0,305** |
| Dropout 0,5 | 88,74% ± 0,15 | 2,9 p.p. | 0,318 |
| Aumento de dados | 88,73% ± 0,13 | 1,7 p.p. | 0,311 |
| Dropout 0,2 + aumento de dados | 87,81% ± 0,01 | 1,2 p.p. | 0,334 |

- Regularização **leve** (dropout 0,2, L2) reduz bastante o sobreajuste e a perda de
  validação **sem mudar a acurácia**. Depois do escalonamento, o modelo já generalizava bem.
- Regularização **forte** (dropout 0,5, aumento de dados) reduz o gap para menos de 3 p.p.,
  mas derruba a acurácia: vira **subajuste** em 30 épocas. Para um MLP, que não tem noção
  de vizinhança entre pixels, imagens deslocadas são entradas muito diferentes.
- Sem regularização, a perda de validação é mínima já na época 7 e depois sobe, enquanto
  a acurácia continua subindo até ~90%. Um *early stopping* que monitorasse a perda pararia
  na época 7 (88,6% de acurácia): a métrica monitorada define o modelo obtido.

### Avaliação no teste

![Acurácia por classe](figuras/08_acuracia_por_classe.png)
![Matriz de confusão](figuras/07_matriz_confusao.png)

As classes mais difíceis são **camisa** (72%), suéter, casaco e camiseta. Os erros mais
comuns são camisa ↔ camiseta/top e casaco ↔ suéter, peças parecidas mesmo para pessoas em
imagens 28×28.

![Exemplos de erros](figuras/09_erros.png)

## Conclusões

1. **Inicialização** decide se o treino anda: escala errada trava (σ = 0,01) ou diverge (σ = 1).
2. **Learning rate** é o hiperparâmetro mais sensível. O **momentum** acelera muito, mas aumenta
   o passo efetivo (≈ η/(1−β)), por isso taxa e momentum devem ser escolhidos juntos.
3. **Otimizadores** bem ajustados empatam. O que muda é a faixa de taxa de cada um. O Adam é
   o mais "plug-and-play" (lr = 0,001).
4. **Reduzir a taxa** no fim do treino foi o maior ganho isolado.
5. Para avaliar **regularização**, olhe o gap e a perda de validação, não só a acurácia.
6. **Repita com várias sementes**: várias "vitórias" (etapas 2, 3 e 5) estão dentro do ruído.

**Limitações:** a busca gulosa não explora todas as interações; 3 sementes são poucas para
testes estatísticos rigorosos; um MLP tem um teto neste problema (CNNs passam de 92–93%).
**Próximos passos:** busca aleatória/bayesiana, CNN com batch normalization e treino final
em treino + validação.

---

## O problema: Fashion-MNIST

![Exemplos do Fashion-MNIST](figuras/00_amostras.png)

O [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (Xiao et al., 2017)
tem 70.000 imagens 28×28 em tons de cinza de 10 tipos de roupas e acessórios. É um
substituto mais difícil do MNIST (dígitos): classes como *camisa*, *camiseta*, *casaco*
e *suéter* são parecidas entre si.

**Divisão dos dados** (em [`src/data.py`](src/data.py)):

| Conjunto | Tamanho | Para que serve |
|---|---|---|
| Treino | 50.000 | ajustar os pesos (gradiente descendente) |
| Validação | 10.000 | **comparar** configurações e escolher hiperparâmetros |
| Teste | 10.000 | medir o desempenho final, **uma única vez**, no fim |

Escolher hiperparâmetros olhando o conjunto de teste tornaria a estimativa final
otimista. Por isso as comparações usam só a validação, e o teste fica para o fim.
As imagens são padronizadas (média 0, desvio 1) com estatísticas **apenas do treino**.

## O modelo

Um perceptron multicamadas (MLP) com 567.434 parâmetros
([`src/model.py`](src/model.py)):

```
imagem 28×28 → 784 → [Linear 512 → ReLU] → [Linear 256 → ReLU] → [Linear 128 → ReLU] → Linear 10
```

O foco do trabalho são as **questões de treinamento**, não a arquitetura. Um MLP é
simples de explicar e treina em ~10 s por execução, o que permite rodar mais de 100
experimentos com repetição. As conclusões valem também para redes convolucionais.

## Metodologia experimental

Testar todas as combinações (5 × 12 × 7 × 3 × 7 ≈ 8.800) seria inviável. Fizemos uma
**busca gulosa em etapas** ([`src/experiments.py`](src/experiments.py)):

1. **Inicialização**: partindo de um *baseline* ingênuo (SGD, lr=0,01, sem momentum, sem regularização);
2. **Learning rate × momentum**: uma grade conjunta, porque os dois interagem fortemente;
3. **Otimizador**: o melhor SGD contra RMSProp e Adam, cada um com 3 taxas;
4. **Escalonamento do learning rate**;
5. **Regularização**.

Ao fim de cada etapa, a configuração com a **maior acurácia média de validação na última
época** (média de 3 sementes) passa a ser o ponto de partida da etapa seguinte. Além da
acurácia, registramos:

- **desvio-padrão entre sementes**: diferenças menores que ele são empate técnico;
- **épocas até 85%** de acurácia de validação: mede a *velocidade* do treinamento;
- **gap** = acurácia de treino − acurácia de validação: mede o *sobreajuste*;
- **perda de validação**: subir enquanto a acurácia de treino continua subindo indica sobreajuste.

Limitação: a busca gulosa não explora todas as interações (por exemplo, a melhor taxa
para o Adam *com* dropout pode ser diferente da melhor taxa sem dropout).

## Como rodar

Pré-requisitos: Python 3.11+ e o gerenciador [uv](https://docs.astral.sh/uv/). Funciona em
CPU, GPU NVIDIA (CUDA) ou GPU Apple (MPS); o dispositivo é escolhido automaticamente.

```bash
uv sync                                  # instala as dependências
uv run python run_experiments.py         # 5 etapas × 3 sementes = 102 treinos (~20–40 min num Mac M5)
uv run python evaluate_test.py           # avaliação final no conjunto de teste (5 sementes)
uv run python make_figures.py            # gera as figuras em figuras/
uv run pytest                            # testes automatizados (segundos, sem baixar dados)
```

Versão rápida, só para ver o código funcionando (1 semente, 2 épocas, em pasta separada):

```bash
uv run python run_experiments.py --seeds 1 --epochs 2 --results-dir /tmp/teste_rapido
```

Treinar **uma** configuração específica, no Python:

```python
from src.data import load_fashion_mnist
from src.train import TrainConfig, train_model

data = load_fashion_mnist()
cfg = TrainConfig(init="he", optimizer="adam", lr=1e-3, scheduler="cosine", dropout=0.2)
model, hist = train_model(cfg, data, verbose=True)
```

## Estrutura do código

```
├── run_experiments.py     # roda as 5 etapas de experimentos (retoma de onde parou)
├── evaluate_test.py       # treina baseline e configuração final e avalia no teste
├── make_figures.py        # gera todas as figuras a partir de resultados/
├── src/
│   ├── data.py            # download, divisão treino/validação/teste, mini-lotes, aumento de dados
│   ├── model.py           # o MLP e os esquemas de inicialização
│   ├── train.py           # TrainConfig, otimizadores, escalonadores e o laço de treino
│   ├── experiments.py     # o plano experimental (quais configurações em cada etapa)
│   ├── results.py         # salvar/carregar/resumir resultados
│   └── plots.py           # figuras
├── tests/                 # testes automatizados (pytest)
├── resultados/            # um JSON por treino + resumo.csv, escolhas.json e teste.json
├── figuras/               # figuras usadas aqui e no vídeo
├── modelos/               # pesos do modelo final (modelo_final.pt)
└── video/                 # roteiro narrado e legendas do vídeo
```

O coração do treinamento está em [`src/train.py`](src/train.py), função `train_model`:

```python
for x, y in iterate_minibatches(data.train, cfg.batch_size, shuffle=True):
    logits = model(x)            # 1) forward: calcula as previsões
    loss = loss_fn(logits, y)    # 2) mede o erro (entropia cruzada)
    optimizer.zero_grad()        # 3) zera os gradientes do passo anterior
    loss.backward()              # 4) backpropagation: calcula os gradientes
    optimizer.step()             # 5) atualiza os pesos com o otimizador
```

Todos os hiperparâmetros ficam em um único objeto, `TrainConfig`. Cada etapa do plano
experimental é uma função que recebe a melhor configuração até então e devolve as
variações a testar. Para incluir um novo experimento, basta editar
`src/experiments.py`.

## Referências

- Xiao, Rasul & Vollgraf (2017). *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*. arXiv:1708.07747.
- Glorot & Bengio (2010). *Understanding the difficulty of training deep feedforward neural networks*. AISTATS.
- He, Zhang, Ren & Sun (2015). *Delving Deep into Rectifiers*. ICCV.
- Sutskever, Martens, Dahl & Hinton (2013). *On the importance of initialization and momentum in deep learning*. ICML.
- Tieleman & Hinton (2012). *Lecture 6.5 — RMSProp*. Coursera: Neural Networks for Machine Learning.
- Kingma & Ba (2015). *Adam: A Method for Stochastic Optimization*. ICLR.
- Loshchilov & Hutter (2017). *SGDR: Stochastic Gradient Descent with Warm Restarts*. ICLR.
- Loshchilov & Hutter (2019). *Decoupled Weight Decay Regularization*. ICLR.
- Srivastava et al. (2014). *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*. JMLR.
- Goodfellow, Bengio & Courville (2016). *Deep Learning*, caps. 7 e 8. MIT Press.
