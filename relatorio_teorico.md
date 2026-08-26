# Relatório Teórico e de Trajetória

**Projeto:** Resumidor Automático de Textos Científicos com Modelos de Linguagem Open-Source
**Aluno:** Maurício Antonelli de Oliveira
**Orientador:** Prof. Rodrigo Elias Bianchi
**IFSP — Campus São Carlos · Iniciação Científica (PIVICT 2025)**
**Agosto de 2026**

Este documento complementa o `relatorio_progresso_atual.md`. Enquanto aquele
registra o que foi executado e com que números, este trata da fundamentação:
que problema o projeto ataca, quais conceitos sustentam as escolhas que fiz, por
que o trabalho tomou o rumo que tomou desde o início, e como os resultados
empíricos se explicam à luz da teoria.

> **Nota sobre a bibliografia.** As referências da Seção 7 foram levantadas a
> partir da literatura que consultei ao longo do projeto e ainda **precisam ser
> conferidas uma a uma** (ano, veículo, grafia dos autores) antes de qualquer
> submissão. Marquei com "(*)" aquelas de que tenho menos certeza quanto ao
> veículo ou ao ano exatos.

---

## 1. O problema e a motivação

O volume de produção científica cresce mais rápido do que a capacidade de
qualquer pesquisador de acompanhá-la. Resumos automáticos são uma das respostas
possíveis a esse problema: reduzir um artigo a uma fração do seu tamanho
preservando o conteúdo essencial, de modo que um leitor decida rapidamente se
vale a pena ler o texto completo.

O recorte específico desta IC é a produção científica **em português
brasileiro**. Essa escolha não é decorativa. A maior parte do trabalho em
sumarização automática, dos modelos aos corpora de avaliação, foi desenvolvida
para o inglês. Línguas com menos recursos disponíveis ficam em situação
desigual: há menos modelos pré-treinados, menos conjuntos de dados anotados e
menos métricas adaptadas. Investigar quanto dessa assimetria realmente pesa na
prática, usando apenas modelos abertos e hardware acessível, é o que dá sentido
ao projeto.

A restrição a **modelos open-source** e a execução em CPU também são
deliberadas. Um resultado que só se reproduz com acesso a modelos fechados ou a
GPUs caras tem valor limitado para o contexto de um instituto federal. Quis
saber o que é possível fazer dentro dessas restrições, e onde elas passam a doer.

O projeto foi organizado em três frentes, que correspondem às três fases
previstas no plano original:

1. **Sumarização** — implementar e comparar diferentes abordagens de geração de
   resumo;
2. **Avaliação comparativa** — medir essas abordagens de forma defensável;
3. **Assistente RAG** — aplicar a mesma família de modelos a um problema de
   pergunta e resposta sobre documentação institucional do IFSP.

---

## 2. Fundamentação teórica

### 2.1. Sumarização extrativa e abstrativa

A literatura divide a tarefa em duas famílias. A **sumarização extrativa**
seleciona trechos do texto original — tipicamente sentenças — e os concatena. O
resumo resultante é, por construção, formado por material que existe no texto
de origem. A **sumarização abstrativa** gera texto novo, podendo parafrasear,
condensar e reorganizar informação, o que se aproxima mais do que um humano faz
ao escrever um resumo.

Cada uma tem um perfil de erro distinto, e isso importa para a avaliação. A
extrativa é fluente por herança (as sentenças já eram gramaticais) mas tende à
incoerência entre trechos e a não conseguir sintetizar informação distribuída ao
longo do documento. A abstrativa pode de fato sintetizar, mas está sujeita a
gerar afirmações que não estão no original — o problema que a literatura chama
de alucinação ou de falta de fidelidade ao texto-fonte.

Historicamente, a virada da segunda para a primeira veio com as arquiteturas
sequência-a-sequência com atenção, e trabalhos como o de See et al. (2017) sobre
redes *pointer-generator* já apontavam a tensão entre copiar e gerar. Os modelos
atuais herdam essa tensão.

No projeto, implementei as duas famílias: um sumarizador extrativo baseado em
BERTimbau e sumarizadores abstrativos baseados em GPT-2, DistilGPT-2 e PTT5-summ.
A comparação entre elas é um dos eixos do trabalho.

### 2.2. Transformers e o custo do contexto

Todos os modelos usados descendem da arquitetura Transformer (Vaswani et al.,
2017), cujo mecanismo central é a autoatenção: cada posição da sequência atende
a todas as demais, o que permite capturar dependências de longa distância sem a
recorrência dos modelos anteriores.

O ponto teórico que mais impactou este projeto é o **custo quadrático** dessa
operação em relação ao comprimento da sequência. Atender todas as posições a
todas as outras significa complexidade da ordem de O(n²) em tempo e memória.
Por isso os modelos são treinados com uma janela de contexto fixa e relativamente
curta — 512 ou 1024 tokens, nos modelos que usei — e não podem simplesmente
receber um documento inteiro.

Isso não é um detalhe de implementação: é a razão de existir de uma parte
central do meu experimento. Um artigo científico do meu corpus tem mediana de
4.815 palavras, quase dez vezes a janela de 512 tokens. Um modelo que
simplesmente trunca a entrada lê aproximadamente a introdução e escreve o resumo
a partir dela, enquanto o resumo de referência sintetiza o artigo inteiro. Há
uma literatura específica sobre isso — arquiteturas com atenção esparsa como
Longformer (Beltagy et al., 2020) e BigBird (Zaheer et al., 2020) foram
propostas justamente para estender a janela, e Cohan et al. (2018) trataram do
caso de documentos científicos longos. Como não havia versão dessas
arquiteturas pré-treinada em português ao alcance do projeto, ataquei o problema
pelo outro lado, com chunking hierárquico (Seção 2.6).

### 2.3. Três famílias de pré-treino

Os modelos que comparei diferem não só de tamanho, mas de **objetivo de
pré-treino**, e isso condiciona para que servem.

**Modelos causais (decoder-only)**, como GPT-2 (Radford et al., 2019), são
treinados para prever o próximo token dado o histórico à esquerda. São
naturalmente generativos, mas não têm noção de "tarefa": para sumarizar, é
preciso induzir o comportamento por prompt, esperando que a continuação mais
provável do texto "Resumo do texto acima:" seja de fato um resumo. É uma aposta
frágil em um modelo que não foi ajustado para isso.

**Modelos encoder-only bidirecionais**, como BERT (Devlin et al., 2019), são
treinados com modelagem de linguagem mascarada e enxergam contexto dos dois
lados. Produzem representações ricas, mas não geram texto. Servem, portanto, à
sumarização extrativa: dá para representar sentenças e documento no mesmo
espaço vetorial e selecionar as sentenças mais representativas.

**Modelos encoder-decoder**, como T5 (Raffel et al., 2020), tratam toda tarefa
de PLN como transformação de texto em texto. São a família mais adequada à
sumarização abstrativa, porque a arquitetura já separa a compreensão da entrada
(encoder) da geração da saída (decoder), e porque podem ser ajustados
diretamente na tarefa.

**DistilGPT-2** entra por outro motivo: é resultado de destilação de
conhecimento (Sanh et al., 2019), técnica em que um modelo menor é treinado para
imitar um maior. Interessa ao projeto como teste da relação entre custo e
qualidade — se o modelo destilado entregar quase o mesmo por menos, isso importa
num cenário de CPU.

### 2.4. Modelos para o português e o problema da transferência

Um modelo pré-treinado em inglês aplicado a português enfrenta duas barreiras.
A primeira é a **tokenização**: o vocabulário de subpalavras foi construído por
frequência sobre um corpus em inglês, então palavras portuguesas se fragmentam
em muitos pedaços pouco informativos, o que gasta janela de contexto e dilui o
sinal. A segunda é a **distribuição do pré-treino**: o conhecimento linguístico
que o modelo acumulou é o do inglês, e nada garante transferência para outra
morfologia e outra sintaxe.

Por isso o projeto incorporou modelos treinados especificamente em português:

- **BERTimbau** (Souza, Nogueira & Lotufo, 2020), BERT pré-treinado em corpus
  do português brasileiro, usado aqui tanto para a sumarização extrativa quanto
  como codificador da métrica semântica;
- **PTT5** (Carmo et al., 2020), T5 pré-treinado em dados do português
  brasileiro; a variante que uso, `ptt5-base-summ`, é uma versão já ajustada
  para sumarização (*), o que a torna o único modelo do conjunto que foi
  treinado na tarefa e no idioma do problema.

A hipótese teórica implícita, que o experimento veio a confirmar de forma
robusta, é que a barreira do idioma seria mais determinante do que a diferença
de abordagem ou de tamanho entre os modelos.

### 2.5. O que o BERTimbau faz na sumarização extrativa

Vale explicitar o método, porque ele não é óbvio. O texto é segmentado em
sentenças; cada sentença é codificada pelo BERTimbau e representada por um vetor;
o documento inteiro também é representado por um vetor. A seleção usa
similaridade de cosseno entre cada sentença e o documento: escolhem-se as três
sentenças mais similares ao documento como um todo, preservando a ordem original
para não quebrar a leitura.

O pressuposto é que a sentença mais próxima do "centro semântico" do documento é
a mais representativa dele. É uma heurística razoável e barata, aparentada com a
ideia de representar sentenças em espaço vetorial explorada por Reimers &
Gurevych (2019), mas tem limitações claras: favorece sentenças genéricas, não
tem noção de redundância entre as selecionadas e não sintetiza nada — apenas
seleciona.

### 2.6. Chunking hierárquico como resposta ao limite de contexto

Diante da janela de 512 tokens e de artigos com quase 5 mil palavras,
implementei uma estratégia *map-reduce*:

1. **map** — o texto é dividido em janelas de 512 tokens, com sobreposição de 50
   tokens para não cortar informação exatamente na fronteira, e cada janela é
   resumida em cerca de 100 tokens;
2. **reduce** — os resumos parciais são concatenados e resumidos novamente; se a
   concatenação ainda exceder a janela, o processo se repete, até três níveis.

Teoricamente, isso troca o problema do truncamento por um problema de perda por
composição: nada do artigo é ignorado, mas cada nível de redução descarta
informação, e um detalhe importante pode se perder no *map* antes de chegar ao
*reduce*. A pergunta empírica é qual dos dois custos é maior.

Foi por isso que registrei o chunking como um **modelo separado**
(`ptt5-summ-chunk`) em vez de substituir o PTT5-summ. Usando o mesmo modelo, o
mesmo corpus e a mesma referência, a única variável que muda é truncar contra
ler o documento inteiro — o que transforma uma intuição em hipótese testável.

### 2.7. Métricas: o que elas medem e o que não medem

**ROUGE** (Lin, 2004) compara o resumo gerado com um resumo de referência por
sobreposição de n-gramas. ROUGE-1 e ROUGE-2 medem sobreposição de unigramas e
bigramas; ROUGE-L usa a maior subsequência comum, capturando alguma noção de
ordem. Reporto o F-measure, que equilibra precisão e cobertura.

A limitação é conceitual e importante: ROUGE mede **sobreposição léxica**, não
adequação semântica. Um resumo correto escrito com outras palavras é penalizado;
um resumo que copia vocabulário sem fazer sentido pode pontuar bem. O problema é
agravado em português pela morfologia mais rica — a mesma ideia aparece em
flexões diferentes — e, no meu caso, pelo fato de não estar usando stemming.
Isso desfavorece sistematicamente a abordagem abstrativa, que parafraseia por
natureza, em relação à extrativa, que copia.

Foi para compensar isso que adotei uma **métrica de similaridade semântica**:
representar referência e hipótese por embeddings *mean-pooled* do BERTimbau e
calcular o cosseno entre eles. A ideia é a mesma que sustenta métricas como
BERTScore (Zhang et al., 2020): comparar significado em espaço vetorial em vez
de contar palavras iguais.

Essa escolha tem um viés que reconheço e registro: o codificador da métrica é o
mesmo modelo que produz os resumos extrativos. Isso poderia favorecer o
BERTimbau na comparação, e com os dados atuais não consigo medir o tamanho desse
efeito. É uma limitação metodológica conhecida do trabalho, não um descuido.

### 2.8. Por que a média sozinha não basta

Este foi, para mim, o ponto de amadurecimento metodológico mais importante do
projeto.

Com um corpus de dezenas de artigos, a média de uma métrica é uma estimativa
ruidosa. Dois modelos podem ter médias diferentes apenas porque a amostra
específica de artigos favoreceu um deles. Afirmar "o modelo A é melhor que o B"
com base na média, sem estimar essa incerteza, é uma conclusão sem sustentação.

A ferramenta que adotei foi o **bootstrap** (Efron, 1979): reamostrar o conjunto
de artigos com reposição milhares de vezes, recalcular a métrica em cada
reamostragem e usar a distribuição resultante para estimar um intervalo de
confiança de 95%. Aplico isso de duas formas: por modelo, para conhecer a
dispersão de cada um; e sobre a **diferença pareada** entre dois modelos, o que
é mais informativo, porque cada artigo funciona como seu próprio controle.

O critério de leitura é direto: se o intervalo de confiança da diferença inclui
zero, os dados não sustentam a afirmação de que um modelo supera o outro.

Registro duas ressalvas honestas. Primeiro, isso é estatística **descritiva**:
reporto incerteza, não executo teste de hipótese formal, e não faço correção
para comparações múltiplas. Segundo, um intervalo que inclui zero significa
ausência de evidência de diferença, e não evidência de ausência de diferença —
com uma amostra maior, algumas dessas diferenças poderiam se confirmar.

### 2.9. Recuperação aumentada por geração (RAG)

A terceira frente parte de um problema distinto. Um modelo de linguagem guarda
conhecimento nos próprios pesos, o que traz duas consequências ruins: ele não
sabe nada que não estava no pré-treino, e não consegue citar a fonte do que
afirma. Para responder perguntas sobre o edital de bolsas do IFSP, nenhum modelo
aberto serve, porque esse documento nunca esteve em corpus de treino.

RAG (Lewis et al., 2020) resolve isso separando memória paramétrica de memória
não-paramétrica: os documentos são indexados em um banco vetorial, a pergunta
recupera os trechos mais relevantes, e esses trechos entram no prompt do gerador
como contexto. Atualizar a base passa a ser reindexar, não retreinar.

A implementação segue esse desenho: os documentos são fragmentados e codificados
com BERTimbau, indexados em FAISS (Johnson, Douze & Jégou, 2019) para busca por
similaridade, e os trechos recuperados alimentam um gerador.

O ponto teórico que o projeto acabou encontrando na prática está no **gerador**.
RAG pressupõe que o modelo generativo se **fundamente** no contexto fornecido em
vez de responder a partir dos próprios pesos. Essa capacidade não é automática:
ela vem de ajuste a instruções — o tipo de treinamento com supervisão e feedback
humano descrito por Ouyang et al. (2022). Um modelo de linguagem base, treinado
apenas para prever o próximo token, tende a continuar o texto de forma plausível
ignorando a instrução, que é exatamente o comportamento de alucinação
caracterizado na literatura sobre geração de linguagem natural (Ji et al., 2023)
(*). Voltarei a isso na Seção 5.

---

## 3. Trajetória do projeto

### 3.1. Fase 1 — pipeline inicial (até março de 2026)

A primeira fase estabeleceu a estrutura modular do sistema e o caminho mais
simples possível de ponta a ponta: pré-processamento, carregamento de modelo e
geração. O pré-processamento resolve problemas concretos de texto científico —
normalização Unicode, remoção de marcadores de citação e de seções de
referências, truncamento — e permaneceu essencialmente inalterado desde então,
o que considero um bom sinal sobre aquela decisão de projeto.

Os modelos daquele momento eram GPT-2 e DistilGPT-2, escolhidos por serem
abertos, pequenos o suficiente para CPU e bem documentados. A limitação de
serem modelos em inglês já era conhecida; a fase 1 os tratava como linha de
base.

O relatório da fase 1 descrevia esses quatro módulos. É honesto registrar que o
repositório, naquele momento, já continha arquivos de avaliação, comparação e do
assistente RAG — mas escritos e não executados. A distância entre "código
escrito" e "código que roda e produz resultado" acabou sendo uma das lições
práticas do projeto.

### 3.2. Retomada e consolidação do ambiente (julho de 2026)

O projeto ficou alguns meses parado, e ao retomá-lo descobri que ele não rodava
mais. As dependências estavam declaradas com faixas abertas (`>=`), e nesse
intervalo saíram as versões *major* de 2026 — transformers 5, langchain 1 — que
quebraram os imports. Somaram-se a isso um bug de cópia rasa no corpus e um
estouro da janela de posições do GPT-2 na geração do RAG.

A lição metodológica foi travar as versões em `==` e gerar um lock completo da
árvore de dependências. Reprodutibilidade não é só fixar semente aleatória: é
garantir que o ambiente que produziu os números possa ser reconstruído. Sem
isso, nenhum resultado do projeto seria verificável meses depois.

### 3.3. Fase 2 — avaliação comparativa

Com o ambiente estável, a fase 2 avançou em quatro movimentos encadeados, cada
um respondendo a um problema levantado pelo anterior.

**Primeiro, um modelo adequado ao idioma e à tarefa.** GPT-2 e DistilGPT-2 são
modelos em inglês induzidos por prompt; BERTimbau é português mas extrativo.
Faltava um abstrativo em português, e foi por isso que incluí o PTT5-summ — o
único do conjunto treinado no idioma e na tarefa.

**Segundo, determinismo.** A geração originalmente usava amostragem, o que torna
cada execução diferente da anterior. Para uma comparação entre modelos isso é
inaceitável: parte da diferença observada seria ruído de decodificação. Fixei
semente 42 e passei a forçar decodificação determinística na avaliação — greedy
nos modelos causais, beam search nos seq2seq. A partir daí, cada número da
tabela reproduz exatamente.

**Terceiro, e o mais importante, dados reais.** As dez amostras iniciais eram
sintéticas, escritas por mim. Isso serve para validar que o pipeline funciona,
mas não para concluir nada sobre desempenho: um texto que eu escrevi com um
resumo que eu também escrevi tem uma regularidade que artigos reais não têm.
Escrevi então um coletor do SciELO Brasil que baixa o XML JATS dos artigos e
usa o corpo (`<body>`) como entrada e o resumo dos próprios autores
(`<abstract>`) como referência.

Esse desenho tem uma vantagem metodológica forte — a referência é escrita por
especialistas, não por mim — e um risco específico, que precisou de tratamento:
artigos retro-digitalizados frequentemente replicam o resumo dentro do corpo do
texto. Se isso passasse, o modelo receberia a resposta na entrada e a avaliação
estaria contaminada. O coletor remove do corpo os parágrafos que replicam o
abstract, o título e o cabeçalho de autores. Controlar vazamento entre entrada e
referência é um cuidado básico de avaliação, e foi o ponto do coletor que exigiu
mais atenção.

**Quarto, honestidade estatística.** Foi ao olhar os resultados no corpus real
que percebi o problema descrito em 2.8. Eu havia escrito, com base nas médias do
corpus sintético, que o PTT5-summ era superior aos demais. Ao implementar a
análise por bootstrap, essa e outras duas afirmações do mesmo tipo não se
sustentaram. Corrigi as conclusões e passei a tratar a análise de incerteza como
etapa obrigatória antes de qualquer afirmação comparativa.

**Como desdobramento**, veio o experimento de chunking descrito em 2.6, que
exigiu também infraestrutura: as rodadas passaram a levar horas em CPU e algumas
morriam no meio, o que me levou a implementar checkpoint por artigo com retomada
automática.

### 3.4. Fase 3 — assistente RAG

O pipeline de RAG está implementado e funcional do lado da recuperação, sobre
uma base de cinco documentos institucionais simulados do IFSP. A troca do
gerador de GPT-2 para um modelo em português melhorou a fluência das respostas e
tornou visível o problema real, que é de fundamentação e não de idioma. É a
frente menos madura, e a Seção 5 detalha por quê.

---

## 4. Leitura teórica dos resultados

Os números estão no `relatorio_progresso_atual.md`. Aqui interessa o que eles
significam.

**O idioma do pré-treino domina tudo o mais.** GPT-2 e DistilGPT-2 ficaram com
ROUGE-1 em torno de 0.037 e similaridade semântica perto de 0.39, contra cerca
de 0.198 e 0.78–0.80 dos modelos em português. É a única diferença do trabalho
que os intervalos de confiança separam com folga — as faixas nem chegam perto de
se sobrepor. Isso corrobora diretamente o que a Seção 2.4 previa: fragmentação
do vocabulário e distribuição de pré-treino incompatível inviabilizam a tarefa,
e nenhuma engenharia de prompt compensa isso. Vale notar que o problema **não é
a abordagem generativa**: o PTT5-summ também é abstrativo e vai bem. O que falha
é usar modelo em inglês.

**O corpus sintético inflava os resultados, e isso valida a mudança de rumo.**
Do piloto para os artigos reais, PTT5-summ cai de 0.3913 para 0.1981 em ROUGE-1
e BERTimbau cai de 0.3429 para 0.1978. A queda é grande e vai na direção
esperada: textos científicos reais têm vocabulário técnico, estrutura longa e
resumos de autor que sintetizam o trabalho inteiro, enquanto meus textos
sintéticos tinham regularidade que os modelos exploravam. O ponto metodológico
que tiro daqui é que avaliar em dados que o próprio pesquisador produziu tende a
superestimar desempenho — e que a decisão de migrar para o SciELO foi o
movimento mais importante da fase 2.

**Extrativo e abstrativo empatam nos dados reais.** No piloto o PTT5-summ
dominava as métricas ROUGE; no corpus real, o intervalo de confiança da
diferença pareada em relação ao BERTimbau inclui zero nas quatro métricas. Duas
leituras teóricas se combinam aqui. Primeira, a limitação do ROUGE discutida em
2.7 penaliza a paráfrase e favorece a cópia, o que estreita artificialmente a
distância entre uma abordagem que gera e outra que seleciona. Segunda, a
assimetria de cobertura: o extrativo lê o artigo inteiro, o abstrativo lê 512
tokens. O empate observado é, em parte, artefato dessas duas condições — o que
significa que ele não deve ser lido como "as duas abordagens são equivalentes",
e sim como "com estas métricas e esta janela de contexto, não consigo
distingui-las".

**O chunking não produziu o salto que a teoria previa.** Esta é a parte mais
interessante do trabalho, justamente porque a hipótese não se confirmou. Se o
truncamento fosse o gargalo principal, ler o artigo inteiro deveria melhorar
muito o resultado. O PTT5-summ-chunk de fato ficou acima nas quatro métricas, e
na similaridade semântica o intervalo quase exclui zero, mas os quatro
intervalos incluem zero — e o custo é cerca de 5,6 vezes maior.

Três explicações concorrem, e o experimento atual não as separa: (a) o efeito
existe mas é pequeno; (b) o efeito existe e n = 30 não tem poder estatístico
para detectá-lo; (c) o *reduce* do map-reduce sintetiza mal, e a perda por
composição descrita em 2.6 anula o ganho de cobertura. A inspeção manual dos
resumos gerados dá alguma sustentação à terceira: o resumo final tendia a
refletir o começo do artigo em vez de integrar o todo, o que é o comportamento
esperado se os resumos parciais das primeiras janelas dominam a etapa de
redução. Distinguir entre as três hipóteses exige amostra maior e, provavelmente,
inspeção sistemática dos resumos intermediários.

**Sobre dispersão.** O desvio-padrão do PTT5-summ é sensivelmente menor que o do
BERTimbau (0.0895 contra 0.1251 em ROUGE-1), ou seja, o abstrativo varia menos
entre artigos. Isso é coerente com a natureza dos métodos: a qualidade de um
extrativo depende muito de haver, naquele artigo específico, sentenças que
funcionem como resumo, o que varia bastante entre textos. É observação
descritiva — não testei essa diferença de dispersão.

---

## 5. O RAG e o problema da fundamentação

Esta frente merece seção própria porque o que aprendi nela é conceitual, não
numérico.

A recuperação funciona: dada uma pergunta sobre os documentos institucionais, o
sistema traz os trechos corretos. Isso indica que a representação por embeddings
BERTimbau e a busca por similaridade em FAISS estão adequadas ao problema.

A geração não funciona como deveria. Troquei o gerador de GPT-2 para o
GPorTuguese-2 e o efeito foi melhorar a fluência: as respostas passaram a sair
em português coerente. Mas o modelo continua **não se fundamentando no contexto
recuperado** — ele produz texto plausível a partir dos próprios pesos, ignorando
os trechos que lhe foram fornecidos.

Isso não é um bug de implementação, e é o que torna o achado interessante. Como
descrevi em 2.9, a capacidade de seguir uma instrução do tipo "responda usando
apenas o contexto abaixo" não emerge do objetivo de modelagem de linguagem: ela
vem de ajuste a instruções. GPorTuguese-2 é um modelo de linguagem base, e um
modelo base faz exatamente o que foi treinado para fazer, que é continuar texto
de forma plausível. Trocar um modelo base em inglês por um modelo base em
português corrige o idioma e não corrige a fundamentação, porque são propriedades
independentes.

A consequência prática é que a arquitetura RAG isola bem os dois componentes: a
recuperação é responsabilidade do índice e dos embeddings, e está resolvida; a
fidelidade é responsabilidade do gerador, e exige um modelo em português ajustado
a instruções. Os candidatos são maiores e possivelmente de acesso restrito, o
que esbarra na mesma restrição de recursos que deixou o LLaMA-2 fora do projeto.

Registro com clareza o limite do que posso afirmar: **não há avaliação
quantitativa desta frente**. Não defini métrica de recuperação nem de fidelidade
da resposta ao contexto, e não guardei log de consultas. Tudo acima é observação
qualitativa de uso, e por isso a definição dessa avaliação é um dos próximos
passos.

---

## 6. Limitações e onde o trabalho está

Sintetizando as limitações que reconheço, em ordem de gravidade:

1. **Tamanho da amostra.** Com n = 30, os intervalos de confiança são largos o
   bastante para que os três modelos em português fiquem indistinguíveis. É a
   limitação que mais restringe as conclusões, e a razão de eu ter iniciado a
   ampliação para 60 artigos — rodada que está pela metade.
2. **Assimetria de cobertura entre os modelos.** Extrativo lê tudo, abstrativo
   trunca. O `ptt5-summ-chunk` foi criado para isolar essa variável, mas o
   resultado inconclusivo significa que o confundidor ainda não está resolvido.
3. **Limitações das métricas.** ROUGE mede sobreposição léxica, sem stemming
   para português, e penaliza paráfrase; a métrica semântica usa o mesmo
   codificador que gera os resumos extrativos, o que introduz viés potencial de
   magnitude desconhecida.
4. **Estatística descritiva apenas.** Intervalos por bootstrap, sem teste de
   hipótese formal e sem correção para comparações múltiplas.
5. **RAG sem avaliação quantitativa**, conforme a Seção 5.
6. **Restrição de hardware.** Tudo em CPU, o que deixou LLaMA-2 e modelos
   maiores fora do escopo e tornou o chunking caro o suficiente para limitar o
   número de execuções.
7. **Domínio do corpus.** Os artigos coletados concentram-se em saúde, educação
   e ciências humanas, que são as áreas com melhor disponibilidade de XML no
   SciELO. Generalizar para artigos de exatas exigiria verificação.

Onde o trabalho está, em uma frase: as duas primeiras frentes têm resultado
executado, reprodutível e com incerteza quantificada, e a conclusão principal —
a de que o idioma do pré-treino domina o desempenho — é sólida; o que falta é
poder estatístico para decidir os empates entre os modelos em português, e uma
avaliação quantitativa da terceira frente.

---

## 7. Referências

> Levantadas a partir da literatura consultada durante o projeto. **Conferir ano,
> veículo e grafia antes de submeter.** As marcadas com (*) são as que exigem
> verificação mais cuidadosa.

**Arquitetura e modelos**

- VASWANI, A. et al. Attention Is All You Need. *Advances in Neural Information
  Processing Systems (NeurIPS)*, 2017.
- DEVLIN, J. et al. BERT: Pre-training of Deep Bidirectional Transformers for
  Language Understanding. *NAACL-HLT*, 2019.
- RADFORD, A. et al. Language Models are Unsupervised Multitask Learners.
  Relatório técnico, OpenAI, 2019. (GPT-2)
- RAFFEL, C. et al. Exploring the Limits of Transfer Learning with a Unified
  Text-to-Text Transformer. *Journal of Machine Learning Research*, 2020. (T5)
- SANH, V. et al. DistilBERT, a distilled version of BERT: smaller, faster,
  cheaper and lighter. *arXiv:1910.01108*, 2019.
- TOUVRON, H. et al. Llama 2: Open Foundation and Fine-Tuned Chat Models.
  *arXiv:2307.09288*, 2023.

**Português brasileiro**

- SOUZA, F.; NOGUEIRA, R.; LOTUFO, R. BERTimbau: Pretrained BERT Models for
  Brazilian Portuguese. *BRACIS*, 2020.
- CARMO, D. et al. PTT5: Pretraining and validating the T5 model on Brazilian
  Portuguese data. *arXiv:2008.09144*, 2020. (*)
- PAIOLA, P. H. et al. Deep learning-based abstractive summarization for
  Brazilian Portuguese texts. *BRACIS*, 2022. (*) — referente ao
  `ptt5-base-summ`; confirmar autoria e ano no cartão do modelo.

**Sumarização e contexto longo**

- SEE, A.; LIU, P. J.; MANNING, C. D. Get To The Point: Summarization with
  Pointer-Generator Networks. *ACL*, 2017.
- COHAN, A. et al. A Discourse-Aware Attention Model for Abstractive
  Summarization of Long Documents. *NAACL-HLT*, 2018.
- BELTAGY, I.; PETERS, M. E.; COHAN, A. Longformer: The Long-Document
  Transformer. *arXiv:2004.05150*, 2020.
- ZAHEER, M. et al. Big Bird: Transformers for Longer Sequences. *NeurIPS*, 2020.

**Avaliação**

- LIN, C.-Y. ROUGE: A Package for Automatic Evaluation of Summaries. *Text
  Summarization Branches Out (workshop, ACL)*, 2004.
- ZHANG, T. et al. BERTScore: Evaluating Text Generation with BERT. *ICLR*, 2020.
- REIMERS, N.; GUREVYCH, I. Sentence-BERT: Sentence Embeddings using Siamese
  BERT-Networks. *EMNLP*, 2019.
- EFRON, B. Bootstrap Methods: Another Look at the Jackknife. *The Annals of
  Statistics*, v. 7, n. 1, 1979.

**RAG e fundamentação**

- LEWIS, P. et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP
  Tasks. *NeurIPS*, 2020.
- JOHNSON, J.; DOUZE, M.; JÉGOU, H. Billion-scale similarity search with GPUs.
  *IEEE Transactions on Big Data*, 2019. (*) (FAISS)
- OUYANG, L. et al. Training language models to follow instructions with human
  feedback. *NeurIPS*, 2022.
- JI, Z. et al. Survey of Hallucination in Natural Language Generation. *ACM
  Computing Surveys*, 2023. (*)
