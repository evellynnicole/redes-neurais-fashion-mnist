# Roteiro do vídeo

Texto narrado em cada cena (útil para regravar com a própria voz).

Duração total: **26.4 minutos**.

## [00:00:00] Abertura

Olá! Neste vídeo, eu apresento o meu trabalho da disciplina de Redes Neurais. A pergunta que guia tudo é simples: com a mesma rede e os mesmos dados, quanto o jeito de treinar muda o resultado?

Para responder, eu tratei o treinamento como um painel com seis botões: a inicialização dos pesos, a taxa de aprendizado, o momentum, o otimizador, o escalonamento da taxa e a regularização. Em cada etapa, eu giro um botão e meço o efeito.

Primeiro, vamos conhecer os dados e o modelo. Depois, o método dos experimentos e as cinco etapas, uma para cada questão. No fim, o resultado no conjunto de teste, as conclusões e um passeio pelo código.


## [00:00:56] O problema: Fashion-MNIST

O problema escolhido é classificar imagens do Fashion-MNIST, um conjunto publicado pela Zalando em 2017. São setenta mil imagens de roupas e acessórios, divididas em dez classes: camiseta, calça, suéter, vestido, casaco, sandália, camisa, tênis, bolsa e bota.

Cada imagem é pequena: vinte e oito por vinte e oito pixels, em tons de cinza. Para a rede, ela é só uma tabela de 784 números, que vão de zero, o preto, a 255, o branco.

Algumas classes são muito parecidas: camisa, camiseta, casaco e suéter. Guarde essas quatro, porque é entre elas que o modelo mais vai errar.

Das sessenta mil imagens de treino originais, eu separei cinquenta mil para treino e dez mil para validação, sempre com a mesma semente. As dez mil imagens de teste ficaram trancadas até o final.

O treino serve para ajustar os pesos. A validação serve para comparar configurações e escolher os hiperparâmetros. E o teste é usado uma única vez, no fim. Se eu escolhesse os hiperparâmetros olhando o teste, a nota final ficaria otimista.

Por último, os pixels são padronizados para média zero e desvio-padrão um, usando estatísticas calculadas só no conjunto de treino.


## [00:02:40] O modelo e o laço de treinamento

O modelo é um perceptron multicamadas, ou MLP. A primeira coisa que ele faz é achatar a imagem: as vinte e oito linhas de pixels são enfileiradas, uma depois da outra, em um vetor de 784 valores.

Esse vetor passa por três camadas ocultas, com 512, 256 e 128 neurônios. Cada neurônio faz uma soma ponderada das suas entradas, soma um viés e aplica a ReLU, que zera os valores negativos e deixa passar os positivos.

A camada de saída tem dez neurônios, um para cada classe. Os valores que ela produz, os logits, passam pelo softmax e viram probabilidades, que somam um. Para este tênis, o modelo treinado dá quase toda a probabilidade à classe certa.

Para medir o erro, a perda é a entropia cruzada: menos o logaritmo da probabilidade dada à classe certa. Se a rede dá noventa por cento para a classe certa, a perda é pequena. Se dá cinco por cento, a perda é grande.

Somando pesos e vieses, são cerca de 567 mil parâmetros. Eu escolhi um MLP de propósito: ele treina em dez a vinte segundos, e isso permitiu fazer mais de cem treinamentos completos.

O treino repete um ciclo de cinco passos para cada lote de 128 imagens. O forward calcula as previsões. A perda mede o erro. Os gradientes do passo anterior são zerados. A retropropagação calcula os gradientes novos, da saída para a entrada. E o otimizador atualiza os pesos.

Uma passada pelas cinquenta mil imagens de treino, ou 391 lotes, é uma época. Cada experimento deste trabalho treinou por trinta épocas.


## [00:04:56] Metodologia

Com tantos botões, como organizar os experimentos? Combinando todas as opções que eu queria testar, seriam quase nove mil configurações. Inviável.

Por isso, eu fiz uma busca gulosa, em cinco etapas. Cada etapa varia uma questão e mantém o resto fixo. A configuração vencedora de uma etapa vira o ponto de partida da etapa seguinte.

O ponto de partida é um baseline ingênuo, como um iniciante faria: inicialização padrão do PyTorch e SGD com taxa 0,01, sem momentum, sem escalonamento e sem regularização.

Cada configuração foi treinada três vezes, com sementes aleatórias diferentes. A semente muda os pesos iniciais e a ordem dos lotes. Assim, eu tenho uma média e um desvio-padrão, e consigo separar um efeito real de pura sorte.

Para escolher a vencedora, o critério é a acurácia de validação na última época, na média das três sementes. Esse critério foi definido antes de rodar os experimentos.

Além da acurácia, eu acompanho mais três medidas: a velocidade, em épocas até chegar a 85%; o gap entre treino e validação, que mede o sobreajuste; e a perda de validação.

No total, foram 34 configurações e 102 treinamentos.


## [00:06:35] Etapa 1 · Inicialização dos pesos

Etapa um: a inicialização dos pesos. Cada neurônio soma muitas entradas multiplicadas por pesos. Se os pesos forem grandes, essa soma cresce; se forem pequenos, ela encolhe. E isso se repete a cada camada.

Veja o que acontece com um sinal atravessando dez camadas, logo após a inicialização. Com pesos de desvio-padrão um, ele explode: chega à ordem de dez elevado a dez. Com desvio-padrão 0,01, ele some: cai para dez elevado a menos dez.

A inicialização de Xavier escolhe a variância dos pesos como dois sobre a soma das entradas e saídas da camada. A de He usa dois sobre o número de entradas: o fator dois compensa a ReLU, que zera metade dos valores. Com He, a escala do sinal fica praticamente constante.

No treino de verdade, os extremos falharam. Com desvio-padrão um, a perda inicial ficou entre quarenta mil e cento e três mil e, no passo seguinte, virou NaN: o treino divergiu nas três sementes.

Com 0,01, a perda ficou parada em 2,3, que é o logaritmo natural de dez: exatamente a perda de quem chuta ao acaso entre dez classes. O gradiente é tão pequeno que a rede demora a sair do lugar.

Na acurácia de validação, Xavier e He chegam a 85% em quatro épocas. O padrão do PyTorch leva onze, e a normal pequena, quase vinte e oito.

No ranking, Xavier ficou em primeiro, com 88,26%, seguida de He, com 87,91%, e do padrão do PyTorch, com 87,53%. A inicialização define a velocidade e a estabilidade do treino. Seguimos com Xavier.


## [00:08:49] Etapa 2 · Learning rate e momentum

Vamos entender a taxa de aprendizado com uma imagem. Imagine que a perda é um vale, e os pesos da rede são esta bolinha. A inclinação do vale, no ponto onde ela está, é o gradiente: ele aponta para onde a perda sobe.

O gradiente descendente dá um passo no sentido contrário, ladeira abaixo. E o tamanho desse passo é controlado pela taxa de aprendizado, o eta.

Com uma taxa pequena demais, a bolinha anda devagar: depois de vinte passos, ainda está longe do fundo. No experimento, o SGD com taxa 0,001 levou quase trinta épocas para chegar a 85% de acurácia.

Com uma taxa adequada, ela chega ao fundo em poucos passos.

Mas, com uma taxa grande demais, cada passo passa do ponto: a bolinha pula de um lado para o outro, cada vez mais alto, até escapar. O treino diverge, e a perda vira NaN, como aconteceu com a taxa 0,5.

Na prática, a perda depende de muitos pesos ao mesmo tempo, e o vale costuma ser estreito e alongado, como esta calha. A parede íngreme limita o tamanho do passo: o SGD puro ziguezagueia entre as paredes e depois avança muito devagar ao longo do vale.

O momentum funciona como uma bola pesada: ele acumula a velocidade dos passos anteriores. Mesmo com uma taxa menor que a do SGD, em quarenta passos ela chegou ao fundo, enquanto o SGD não percorreu nem metade do caminho.

Vendo de cima, dá para entender o porquê. A velocidade é uma soma dos gradientes recentes. Ao longo do vale, eles apontam sempre para o mesmo lado e se acumulam. Na direção das paredes, eles se alternam e, em boa parte, se cancelam.

Existe ainda uma variação, o momentum de Nesterov. Ele calcula o gradiente um pouco adiante, no ponto para onde a velocidade vai levar a bola, e assim corrige a trajetória mais cedo.

Com beta igual a 0,9, o passo efetivo fica cerca de dez vezes maior. Isso ajuda quando a taxa é pequena: com taxa 0,001, o momentum levou a acurácia de 85% para 88,5%. Mas atrapalha quando ela já é grande: com taxa 0,5, o treino com momentum divergiu nas três sementes. Por isso, taxa e momentum precisam ser escolhidos juntos.


## [00:11:47] Etapa 2 · Resultados: taxa × momentum

No experimento, eu testei uma grade: quatro taxas, de 0,001 a 0,5, com SGD puro, com momentum e com Nesterov. Este é o mapa da acurácia de validação final.

Na primeira linha, sem momentum, a taxa 0,001 é lenta demais e a 0,5 diverge em duas sementes. Com momentum, a faixa boa se desloca para taxas menores, porque o passo efetivo é dez vezes maior.

As melhores células ficam perto de 88,9%: momentum com 0,01 e Nesterov com 0,01 e com 0,1. Só que a diferença entre elas é menor que a variação entre as sementes: é um empate. Sem repetir os experimentos, eu poderia declarar uma vencedora que é pura sorte.

O critério escolheu Nesterov com taxa 0,1. Um alerta: essas configurações rápidas já decoram o treino, com um gap de sete a dez pontos entre treino e validação. Vamos voltar a isso na regularização.


## [00:13:06] Etapa 3 · Algoritmos de otimização

Etapa três: o algoritmo de otimização. O SGD usa a mesma taxa para todos os pesos. Mas alguns pesos recebem gradientes enormes, e outros, minúsculos. Com um passo único, um deles oscila e o outro quase não sai do lugar.

O RMSProp guarda, para cada peso, uma média móvel do quadrado dos gradientes, e divide o passo pela raiz dessa média. Quem tem gradientes grandes dá passos menores; quem tem gradientes pequenos, passos maiores.

O Adam junta as duas ideias: uma média dos gradientes, que funciona como momentum, e a média dos quadrados, como no RMSProp. E ainda corrige o viés dessas médias, que começam em zero.

Como a escala do passo muda, a taxa boa para o Adam não é a mesma do SGD. Por isso, cada otimizador foi testado com três taxas: 0,01, 0,001 e 0,0001.

Com taxa 0,01, os dois adaptativos ficaram instáveis: o RMSProp terminou em 84%, com variação de três pontos e meio entre as sementes. Com as taxas menores, todos chegam à faixa de 89%, junto do melhor SGD.

O Adam com taxa 0,001 ficou em primeiro, com 89,03%. Mas as quatro primeiras estão a apenas 0,14 ponto uma da outra: bem ajustados, os otimizadores empatam. O que muda é a faixa de taxa: a do Adam é cem vezes menor que a do SGD. O Adam segue para a próxima etapa.


## [00:15:12] Etapa 4 · Escalonamento da taxa de aprendizado

Etapa quatro: o escalonamento da taxa de aprendizado. Cada lote dá uma estimativa ruidosa do gradiente. Com a taxa constante, os pesos ficam pulando em volta do mínimo, sem conseguir assentar.

A ideia é dar passos grandes no começo, para avançar rápido, e passos pequenos no fim, para refinar. Quando a taxa cai, a nuvem de pulos encolhe e os pesos assentam perto do fundo.

Eu testei três estratégias: a taxa constante; os degraus, que dividem a taxa por dez depois das épocas 15 e 22; e o cosseno, que reduz a taxa suavemente até quase zero.

O efeito aparece na hora: quando a taxa em degraus cai, na época 15, a acurácia de validação dá um salto e a perda de treino despenca. O cosseno chega ao mesmo patamar, aos poucos.

Degraus e cosseno empataram, perto de 90%, contra 89,03% da taxa constante. É um ganho de um ponto, bem acima do ruído, sem nenhuma época a mais de treino. Os degraus seguem para a última etapa.


## [00:16:39] Etapa 5 · Regularização

Etapa cinco: regularização. A essa altura, a rede acerta 98,6% das imagens de treino, mas 90% das de validação. Ela começou a decorar detalhes do treino que não se repetem em dados novos. Isso é o sobreajuste, ou overfitting.

A regularização L2 soma à perda uma penalidade proporcional ao quadrado dos pesos. Na prática, a cada passo, todos os pesos encolhem um pouco, e só continuam grandes os que realmente ajudam.

No Adam, essa penalidade passa pela divisão adaptativa e perde força. O AdamW corrige isso: aplica o decaimento separado, direto nos pesos.

O dropout desliga neurônios ao acaso, a cada lote do treino. Como nenhum neurônio está sempre presente, a rede não pode depender de um só, e aprende representações mais robustas.

E o aumento de dados cria variações das imagens de treino: espelha na horizontal e desloca até dois pixels. Assim, a rede quase nunca vê a mesma imagem duas vezes.

Aqui estão o treino e a validação de cada configuração; a distância entre os pontos é o gap. O dropout de 0,2 reduz o gap de 8,5 para 5,4 pontos, e o L2 para 6,3, sem perder acurácia de validação.

Já o dropout de 0,5 e o aumento de dados quase fecham o gap, mas derrubam a validação para 88,7%. A regularização ficou forte demais para trinta épocas: saímos do sobreajuste e caímos no subajuste.

A perda de validação mostra o que a acurácia esconde. Sem regularização, ela atinge o mínimo na época sete e depois sobe: a rede fica confiante demais nos exemplos que erra. Com L2 ou dropout, ela termina de 27 a 30% mais baixa.

Isso exige cuidado com a parada antecipada: se ela monitorasse a perda, o treino pararia na época sete, com só 88,6% de acurácia. A métrica que você monitora define o modelo que você obtém.

Pela acurácia, o AdamW ficou em primeiro, com 90,13%, empatado com o treino sem regularização e com o dropout de 0,2. Eu mantive o critério definido antes; mas, se as probabilidades importassem, o dropout seria a melhor escolha.


## [00:19:45] Resultado final no conjunto de teste

Antes do teste, uma visão do caminho todo. Partimos de 87,53% na validação com o baseline. Inicialização e momentum somaram cerca de 0,7 ponto cada, o Adam ganhou pouco, o escalonamento deu o maior salto, e a regularização fechou em 90,13%.

Agora, o cofre do teste é aberto. Eu treinei o baseline e a configuração final com cinco sementes cada, e avaliei nas dez mil imagens de teste.

O baseline acerta 87,35%. A configuração final, 90,02%. São 2,7 pontos a mais: cerca de 270 erros a menos em dez mil imagens, ou 21% menos erros. Mesma rede, mesmos dados e mesmas épocas: só mudou o jeito de treinar.

E o resultado no teste ficou colado na validação, que era 90,1%: sinal de que a escolha dos hiperparâmetros não ficou viciada no conjunto de validação.

Mas há um porém. A perda de teste da configuração final, 0,42, é maior que a do baseline, 0,36. O modelo final erra menos, mas, quando erra, erra com mais confiança. É o preço de escolher pela acurácia.

Por classe, calça e bolsa passam de 97%. A mais difícil, de longe, é camisa, com 72%. Mas foi também a que mais melhorou: mais nove pontos em relação ao baseline.

A matriz de confusão mostra onde estão os erros: camisa confundida com camiseta, e casaco com suéter, nos dois sentidos. São peças parecidas até para nós, em imagens tão pequenas. O próximo ganho viria de uma rede convolucional, que enxerga formas e texturas.


## [00:22:05] Conclusões

Resumindo, esta é a melhor combinação encontrada: inicialização Xavier, otimizador AdamW com taxa 0,001 e decaimento de pesos 0,05, e a taxa dividida por dez depois das épocas 15 e 22. Trinta épocas, com lotes de 128 imagens.

Agora, as lições. A inicialização decide se o treino anda. A taxa de aprendizado é o botão mais sensível, e o momentum muda a escala dela.

Bem ajustados, os otimizadores empatam. E reduzir a taxa no fim do treino foi o maior ganho, e saiu de graça.

Para avaliar regularização, olhe o gap e a perda, não só a acurácia. E repita com várias sementes: muitas vitórias estão dentro do ruído.

O trabalho tem limitações: a busca gulosa não explora todas as interações entre os botões, três sementes são poucas para testes estatísticos rigorosos, e um MLP tem um teto neste problema. Redes convolucionais passam de 92%.


## [00:23:40] Por dentro do código

Agora, um passeio pelo código, que está no GitHub. Ele é escrito em Python, com PyTorch. Na raiz ficam três scripts: um roda os experimentos, outro avalia no teste e outro gera as figuras. E a pasta src tem os módulos de dados, modelo, treino e o plano experimental.

Tudo começa no TrainConfig, um objeto que reúne todos os hiperparâmetros de um experimento. Cada botão que vimos no vídeo é um campo aqui: a inicialização, o otimizador, a taxa, o momentum, o escalonador e a regularização. Até a semente faz parte da configuração.

O modelo é montado em um laço: para cada tamanho de camada oculta, uma camada linear e uma ReLU, e o dropout entra só se for pedido. No fim, a camada de saída, sem ativação.

Este é o coração do treino, e são as mesmas cinco linhas do ciclo que vimos no começo: o forward, a perda, zerar os gradientes, o backward e o passo do otimizador.

As questões estudadas entram por três funções: initialize_weights, build_optimizer e build_scheduler. Trocar de otimizador, por exemplo, é só mudar um texto na configuração.

O plano experimental fica no arquivo experiments.py. Cada etapa é uma função que recebe a melhor configuração até agora e devolve as variações a testar. O script run_experiments percorre as etapas, treina cada variação com três sementes e escolhe a vencedora.

Cada treino é salvo em um arquivo JSON. Por isso, o script pode ser interrompido e retomado sem perder nada, e os gráficos são gerados sem treinar de novo.

Para reproduzir tudo, bastam quatro comandos: instalar as dependências com o uv, rodar os experimentos, avaliar no teste e gerar as figuras. E há testes automatizados, que rodam com o pytest.


## [00:26:07] Encerramento

Agradeço por assistir! O código, os resultados de todos os experimentos e o roteiro deste vídeo estão no repositório do trabalho. Até a próxima!
