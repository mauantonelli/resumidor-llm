# Relatório de Progresso — Estado Atual

**Projeto:** Resumidor Automático de Textos Científicos com Modelos de Linguagem Open-Source
**Aluno:** Maurício Antonelli de Oliveira
**Orientador:** Prof. Rodrigo Elias Bianchi
**IFSP — Campus São Carlos · Iniciação Científica (PIVICT 2025)**
**Agosto de 2026**

Este relatório cobre o que foi feito desde o relatório da Fase 1, entregue em
março. Só entram aqui resultados que saíram de execução real, e indico de onde
veio cada número. Onde alguma coisa está no código mas nunca rodou, digo isso
explicitamente em vez de deixar subentendido.

---

## 1. O que mudou desde a Fase 1

Vale corrigir uma impressão que o relatório de março pode ter deixado. Ele
descrevia quatro módulos (`preprocessing.py`, `model_loader.py` com GPT-2 e
DistilGPT-2, `summarizer.py` e a CLI), mas o repositório naquela data já tinha
os arquivos de `evaluation/metrics.py`, `experiments/compare_models.py`, o
sumarizador extrativo e o pacote `rag_assistant/` inteiro. O que não existia
era execução: o código estava escrito e não rodava de ponta a ponta.

Descobri isso ao retomar o projeto em julho, e o primeiro bloco de trabalho foi
justamente consertar o que impedia qualquer execução:

- os imports do RAG estavam na API antiga do LangChain e quebravam com a versão
  1.x (`d29068c`);
- `get_builtin_samples()` devolvia referência em vez de cópia, então um teste
  que alterasse uma amostra contaminava as outras (`3ed5478`);
- o `requirements.txt` usava faixas abertas (`>=`), e como o projeto ficou
  meses parado o pip passou a instalar as majors de 2026 (transformers 5,
  langchain 1) — travei tudo em `==` e gerei um lock completo (`8ea70fd`);
- a geração do RAG estourava a janela de posições do GPT-2 (`e78f1dc`).

Só depois disso deu para começar a experimentar de verdade. O trabalho novo,
concentrado em julho, foi:

**Um modelo abstrativo que funciona em português.** Adicionei o PTT5-summ
(`recogna-nlp/ptt5-base-summ`), um T5 já ajustado para sumarização em PT, como
quarto modelo (`summarization/seq2seq_summarizer.py`).

**Um corpus científico real.** Escrevi um coletor do SciELO Brasil
(`data/coletar_scielo.py`, 226 linhas) que baixa o XML JATS dos artigos e usa o
`<body>` como entrada e o `<abstract>` dos próprios autores como resumo de
referência. Artigos retro-digitalizados costumam replicar o resumo dentro do
corpo, então o coletor remove do `<body>` os parágrafos que repetem o abstract,
o título e o cabeçalho de autores, para não vazar a referência para dentro da
entrada.

**Reprodutibilidade.** `utils.set_seed(42)` no início da comparação e
decodificação determinística na avaliação: o harness força `do_sample=False`
(`experiments/compare_models.py:59`), greedy nos modelos causais e beam search
nos seq2seq. Com isso as métricas reproduzem exatamente entre execuções.

**Análise de incerteza.** Este foi o ponto que mais mudou a forma como leio os
resultados. Escrevi `experiments/analise_estatistica.py`, que calcula IC 95% por
bootstrap (10.000 reamostragens) por modelo e também da diferença pareada entre
dois modelos. Passei a usar isso antes de afirmar que um modelo é melhor que
outro, e o efeito prático foi derrubar afirmações que eu já tinha escrito com
base só na média.

**Chunking hierárquico.** Percebi um problema na comparação: o BERTimbau
extrativo percorre todas as sentenças do artigo, enquanto o PTT5-summ e os
modelos causais truncam a entrada em 512 tokens. Como os artigos reais têm
mediana de quase 5 mil palavras, esses modelos liam pouco mais que a introdução
enquanto o resumo de referência sintetiza o artigo inteiro. Para testar se era
isso que limitava o desempenho, implementei um sumarizador map-reduce
(`summarization/chunked_summarizer.py`) e o registrei como um modelo separado,
`ptt5-summ-chunk`, com o mesmo `model_id` e o mesmo corpus. Assim "truncar ×
ler o artigo inteiro" vira uma hipótese testável com uma variável isolada.

**Infraestrutura para rodadas longas.** As execuções no corpus real levam horas
em CPU e algumas morreram no meio. Adicionei checkpoint por artigo com retomada
automática (`--checkpoint-dir`), o que tornou viável rodar o chunking, que
sozinho custou mais de 17 minutos no corpus de 30.

Sobre o **LLaMA-2**, que estava nos próximos passos da Fase 1: continua
configurado em `model_loader.py`, mas não rodou. Exige acesso *gated* no Hugging
Face e a quantização em 4 bits só funciona em CUDA, e todo o trabalho foi feito
em CPU. Está registrado como trabalho futuro.

---

## 2. Estado de cada frente

### 2.1. Sumarização

Cinco configurações implementadas e executadas:

| Configuração | Modelo | Abordagem |
|---|---|---|
| GPT-2 | `gpt2` | gerativa (causal) |
| DistilGPT-2 | `distilgpt2` | gerativa (causal) |
| BERTimbau | `neuralmind/bert-base-portuguese-cased` | extrativa, 3 sentenças por similaridade de embeddings |
| PTT5-summ | `recogna-nlp/ptt5-base-summ` | abstrativa PT, entrada truncada em 512 tokens |
| PTT5-summ-chunk | `recogna-nlp/ptt5-base-summ` | abstrativa PT com chunking map-reduce |

Mais o LLaMA-2, que está declarado em `SUPPORTED_MODELS` mas é **implementado e
não executado**, pelo motivo já dito.

O pré-processamento continua o mesmo da Fase 1: normalização NFKC, colapso de
espaços, remoção de citações no padrão `[n]`/`[n,m]` e das seções de
referências, e truncamento por número de palavras.

Uma decisão do chunking que registro por honestidade: o resumo final usa beam
search, igual ao PTT5-summ, mas os resumos intermediários de cada pedaço usam
greedy. Com beam em todos os pedaços o custo medido foi de cerca de 10 minutos
por artigo, o que daria umas 5 horas no corpus e era inviável em CPU; com greedy
no *map* caiu para uns 24 segundos por artigo. Os resumos de pedaço são
artefatos internos e não são o que se avalia, mas a diferença existe e está
documentada.

### 2.2. Avaliação comparativa

As métricas são ROUGE-1, ROUGE-2 e ROUGE-L via `rouge-score`, sem stemming,
reportando o F-measure médio, mais uma similaridade semântica calculada como
cosseno entre embeddings *mean-pooled* do BERTimbau (`evaluation/metrics.py`).

Rodei sobre dois corpora. O primeiro é o **sintético**, com as 10 amostras de
`data/corpus.py` que eu mesmo escrevi. Ele serve para validar o pipeline e não
dá para generalizar a partir dele. O segundo é o **corpus real do SciELO**, com
30 artigos, 6 de cada um de cinco periódicos (Revista de Saúde Pública, Cadernos
de Saúde Pública, Educação & Sociedade, Interface e Estudos Avançados), cobrindo
saúde, educação e temas interdisciplinares. A mediana do corpo dos artigos é de
4.815 palavras e a dos abstracts, 144 palavras.

### 2.3. Assistente RAG

O pipeline está completo e roda: `DocumentLoader` → `VectorStore` (FAISS com
embeddings BERTimbau) → `Retriever` → `RAGGenerator`, orquestrados pelo
`RAGPipeline`, com CLI de `index`, `query` e `chat`. A base são cinco documentos
institucionais simulados do IFSP em `data/raw/` (edital de bolsas, guia do
aluno, normas de TCC, política de laboratórios e regulamento de IC), somando
2.386 palavras. A indexação rodou e o índice FAISS está gerado em
`data/vector_store/`.

Também troquei o gerador de GPT-2 para o GPorTuguese-2
(`pierreguillou/gpt2-small-portuguese`), e com isso as respostas passaram a sair
em português coerente.

Preciso ser direto sobre o estado desta frente, que é a menos madura das três:
**não existe avaliação quantitativa do RAG**. Não defini nenhuma métrica de
recuperação nem de fidelidade da resposta ao contexto, e não há log de execução
de consultas guardado. O que tenho é observação qualitativa: a recuperação
devolve as fontes certas, mas o GPorTuguese-2 é um modelo de linguagem base, sem
ajuste a instruções, e não fundamenta a resposta no trecho recuperado — ele
alucina. Isso é impressão minha ao usar, não medição.

### 2.4. Testes

A suíte cobre pré-processamento, carregamento de modelos, corpus e o loader de
documentos do RAG. São 40 testes, e o cache do pytest registra o último run sem
nenhuma falha. Ressalva: não consegui reexecutar a suíte ao montar este
relatório porque não há ambiente virtual instalado na árvore atual, então esse
número vem do cache e não de uma execução que eu tenha feito agora. O README
ainda diz 39, está desatualizado.

---

## 3. Resultados

Tudo abaixo rodou em CPU, com seed 42, em Python 3.14.

### 3.1. Corpus real do SciELO, n = 30

Fonte: `experiments/results/scielo5/tabela_comparativa.md`, gerada a partir de
`comparacao_scielo5.json` (log em `run_scielo5.log`).

| Modelo | ROUGE-1 F | ROUGE-2 F | ROUGE-L F | Sim. semântica | Tempo (s) |
|---|---|---|---|---|---|
| GPT-2 | 0.0370 | 0.0000 | 0.0277 | 0.3896 | 89.6 |
| DistilGPT-2 | 0.0380 | 0.0002 | 0.0271 | 0.3936 | 54.7 |
| BERTimbau | 0.1978 | 0.0451 | 0.1173 | 0.7727 | 156.1 |
| PTT5-summ | 0.1981 | 0.0373 | 0.1304 | 0.8030 | 184.1 |
| PTT5-summ-chunk | 0.2181 | 0.0396 | 0.1340 | 0.8305 | 1029.5 |

Os tempos variam entre execuções porque a máquina é compartilhada; as métricas
são determinísticas e reproduzem exatamente.

### 3.2. Dispersão e intervalos de confiança

Fonte: `experiments/results/scielo5/analise_estatistica.json`.

| Modelo | ROUGE-1 (média ± dp) | IC 95% ROUGE-1 | IC 95% semântica |
|---|---|---|---|
| GPT-2 | 0.0370 ± 0.0232 | [0.0292, 0.0452] | [0.3548, 0.4192] |
| DistilGPT-2 | 0.0380 ± 0.0211 | [0.0304, 0.0454] | [0.3575, 0.4262] |
| BERTimbau | 0.1978 ± 0.1251 | [0.1545, 0.2422] | [0.7217, 0.8216] |
| PTT5-summ | 0.1981 ± 0.0895 | [0.1675, 0.2310] | [0.7713, 0.8336] |
| PTT5-summ-chunk | 0.2181 ± 0.0815 | [0.1893, 0.2472] | [0.8076, 0.8507] |

Diferenças pareadas, com IC 95% por bootstrap:

| Comparação | Métrica | Diferença | IC 95% | Inclui zero? |
|---|---|---|---|---|
| PTT5-summ − BERTimbau | ROUGE-1 | +0.0003 | [−0.0395, +0.0417] | sim |
| PTT5-summ − BERTimbau | ROUGE-2 | −0.0078 | [−0.0288, +0.0112] | sim |
| PTT5-summ − BERTimbau | ROUGE-L | +0.0131 | [−0.0066, +0.0333] | sim |
| PTT5-summ − BERTimbau | Semântica | +0.0303 | [−0.0181, +0.0820] | sim |
| PTT5-chunk − PTT5-summ | ROUGE-1 | +0.0200 | [−0.0112, +0.0518] | sim |
| PTT5-chunk − PTT5-summ | ROUGE-2 | +0.0023 | [−0.0080, +0.0128] | sim |
| PTT5-chunk − PTT5-summ | ROUGE-L | +0.0036 | [−0.0134, +0.0216] | sim |
| PTT5-chunk − PTT5-summ | Semântica | +0.0275 | [−0.0019, +0.0580] | sim |

### 3.3. Corpus sintético, n = 10 (piloto)

Fonte: `experiments/results/tabela_comparativa.md`, de `comparacao.json` (log em
`run.log`).

| Modelo | ROUGE-1 F | ROUGE-2 F | ROUGE-L F | Sim. semântica | Tempo (s) |
|---|---|---|---|---|---|
| GPT-2 | 0.0212 | 0.0013 | 0.0212 | 0.4918 | 39.9 |
| DistilGPT-2 | 0.0209 | 0.0000 | 0.0209 | 0.4814 | 11.7 |
| BERTimbau | 0.3429 | 0.1318 | 0.2459 | 0.8988 | 3.3 |
| PTT5-summ | 0.3913 | 0.2250 | 0.3270 | 0.8943 | 40.2 |

### 3.4. O que eu tiro desses números

**Modelos pré-treinados em inglês não servem para PT-BR.** É o achado mais
sólido do trabalho até agora. GPT-2 e DistilGPT-2 ficam com ROUGE-1 em torno de
0.037 e similaridade semântica perto de 0.39 nos dois corpora, gerando texto
incoerente. Aqui a diferença não é ruído: os IC 95% de ROUGE-1 deles, algo como
[0.029, 0.045], não chegam perto dos do BERTimbau e do PTT5-summ, na faixa de
[0.155, 0.242]. O problema não é a abordagem gerativa em si, e sim usar modelo
pré-treinado em inglês sem ajuste para a tarefa em português.

**O corpus sintético estava inflando os resultados.** Ao sair do piloto para os
artigos reais, o PTT5-summ cai de 0.3913 para 0.1981 em ROUGE-1 e o BERTimbau
cai de 0.3429 para 0.1978. Textos científicos reais são bem mais difíceis, e um
corpus que eu mesmo escrevi favorecia artificialmente os modelos. Este é o
argumento mais forte a favor de ter migrado para dados reais, e por isso trato o
corpus SciELO como resultado principal e o sintético apenas como piloto.

**No corpus real, extrativo e abstrativo empatam.** No piloto o PTT5-summ
dominava todas as métricas ROUGE, e eu tinha escrito que ele era o melhor. Nos
artigos reais, o IC 95% da diferença pareada em relação ao BERTimbau inclui zero
nas quatro métricas, inclusive naquelas em que as médias diferem. Com n = 30 não
dá para declarar nenhum dos dois superior, e a vantagem que eu tinha observado
no piloto não se sustentou. Aconteceu três vezes de eu escrever uma conclusão
desse tipo e o bootstrap desmentir; por isso passei a rodar a análise de
incerteza antes de afirmar qualquer superioridade.

**O chunking melhora de forma consistente, mas não dá para confirmar e sai
caro.** O PTT5-summ-chunk, que lê o artigo inteiro, ficou acima do PTT5-summ
truncado nas quatro métricas, e na semântica o intervalo quase exclui zero
([−0.0019, +0.0580]). A direção ser a mesma nas quatro é sugestivo, mas os
quatro IC incluem zero, e o custo é de 1029.5 s contra 184.1 s, cerca de 5,6
vezes mais. Ou seja: remover a desvantagem de cobertura não produziu o salto que
eu esperava. As explicações possíveis são o efeito ser pequeno, n = 30 não ter
poder para detectá-lo, ou o *reduce* do map-reduce sintetizar mal — nas
inspeções que fiz à mão, o resumo final tendia a refletir o começo do artigo em
vez de integrar o todo. Separar essas hipóteses exige mais amostras.

**Duas limitações que reconheço nas métricas.** A similaridade semântica usa o
mesmo encoder (BERTimbau) que gera os resumos extrativos, o que em princípio
poderia favorecer o BERTimbau; com os dados atuais não consigo medir o tamanho
desse efeito. E o ROUGE mede sobreposição de palavras, não qualidade semântica,
além de não usar stemming para português — foi por isso que incluí a métrica
semântica como complemento, não como substituta.

Por fim, a análise que fiz é descritiva: reporto intervalos de confiança, mas
não executei teste de hipótese formal.

---

## 4. O que está em andamento ou pela metade

### 4.1. A ampliação do corpus para 60 artigos parou no meio

Como n = 30 não teve poder para separar os três modelos em português, o passo
natural era dobrar a amostra. A coleta funcionou: `corpus_scielo60.json` tem 60
artigos distribuídos em 12 periódicos, 5 de cada, com mediana de 5.888,5
palavras no corpo e 138 no abstract. Precisei ampliar a lista de periódicos do
coletor para conseguir esse volume mantendo diversidade de área.

A comparação, porém, foi interrompida:

| Modelo | Estado |
|---|---|
| GPT-2 | concluído, 60/60 |
| DistilGPT-2 | concluído, 60/60 |
| BERTimbau | **interrompido** — 3 resumos salvos, o log para em "Gerando resumo 4/60" |
| PTT5-summ | não iniciado |
| PTT5-summ-chunk | não iniciado |

Os dois modelos concluídos deram ROUGE-1 de 0.0352 (GPT-2) e 0.0379
(DistilGPT-2), com semântica de 0.4104 e 0.4160, conforme `run_scielo60.log` —
mas isoladamente esses números não permitem nenhuma comparação, já que faltam
justamente os três modelos que interessam. Não existe tabela nem análise de IC
para n = 60. Como o harness grava checkpoint por artigo, basta relançar o mesmo
comando que a rodada retoma de onde parou.

### 4.2. Notebook sem saídas salvas

O `notebooks/analise_comparativa.ipynb` tem 21 células, 10 delas de código, e
nenhuma com saída salva. Já sincronizei o código com a API atual, mas hoje o
caminho reprodutível é pelos scripts de `experiments/`, não pelo notebook.

### 4.3. RAG sem fundamentação e sem avaliação

Como descrevi em 2.3: recuperação funcionando, geração alucinando, nenhuma
métrica definida.

### 4.4. Inconsistências na documentação

Encontrei três ao revisar o repositório para escrever este relatório:

- o README diz que a geração usa `do_sample=True` e que a avaliação "ainda não é
  determinística", o que contradiz o código — o harness força `do_sample=False`.
  É um resquício de antes de eu fixar a decodificação;
- README e CLAUDE.md dizem 39 testes, e são 40;
- a verificação de "0 vazamentos em 30" está afirmada no rascunho de
  metodologia, mas não guardei nenhum artefato que comprove. E não repeti essa
  verificação no corpus de 60.

---

## 5. Próximos passos

Em ordem de impacto sobre a validade das conclusões:

1. **Terminar a rodada de n = 60**, retomando do checkpoint, e gerar tabela,
   figuras e análise de IC. É o que mais limita as conclusões hoje: com 30
   artigos não consigo separar BERTimbau, PTT5-summ e PTT5-summ-chunk, e a
   dúvida sobre o chunking depende disso. O custo é dominado pelo chunking, que
   levou mais de 17 minutos no corpus de 30.
2. **Refazer a verificação de vazamento no corpus de 60** e salvar o resultado
   como arquivo, em vez de deixar como afirmação em texto.
3. **Definir e executar uma avaliação do RAG.** Sem isso a terceira frente não
   tem resultado reportável. Gostaria de conversar sobre qual métrica adotar.
4. **Decidir o que fazer com o gerador do RAG.** Um modelo em português ajustado
   a instruções resolveria a alucinação, mas os candidatos são maiores e
   possivelmente *gated*, o que esbarra na mesma restrição do LLaMA-2. Também
   queria sua opinião aqui.
5. **Corrigir as inconsistências de documentação** listadas em 4.4.
6. **Executar e salvar o notebook** com as saídas reais, para anexar ao relatório
   final.
7. **LLaMA-2:** manter como trabalho futuro enquanto não houver GPU e acesso
   liberado, ou substituí-lo por um modelo aberto em português de porte
   parecido. É a terceira decisão que eu gostaria de discutir.

---

## Anexo — Como reproduzir os números

Corpus real do SciELO, n = 30 (seções 3.1 e 3.2):

```bash
python -m data.coletar_scielo --n 30 --out data/processed/corpus_scielo.json

python -m experiments.compare_models \
    --models gpt2 distilgpt2 bertimbau ptt5-summ ptt5-summ-chunk \
    --semantic --seed 42 \
    --corpus data/processed/corpus_scielo.json \
    --checkpoint-dir experiments/results/.ckpt \
    --output experiments/results/comparacao_scielo5.json

python -m experiments.analise_estatistica \
    --input experiments/results/comparacao_scielo5.json \
    --corpus data/processed/corpus_scielo.json \
    --comparar ptt5-summ-chunk ptt5-summ --semantic \
    --out experiments/results/scielo5/analise_estatistica.json

python -m experiments.gerar_figuras \
    --input experiments/results/comparacao_scielo5.json \
    --analise experiments/results/scielo5/analise_estatistica.json \
    --outdir experiments/results/scielo5
```

Corpus sintético, n = 10 (seção 3.3):

```bash
python -m experiments.compare_models \
    --models gpt2 distilgpt2 bertimbau ptt5-summ --semantic --seed 42 \
    --output experiments/results/comparacao.json

python -m experiments.gerar_figuras \
    --input experiments/results/comparacao.json \
    --outdir experiments/results
```

Retomada da rodada de n = 60 (seção 4.1) — o mesmo comando continua de onde
parou:

```bash
nohup python -m experiments.compare_models \
    --models gpt2 distilgpt2 bertimbau ptt5-summ ptt5-summ-chunk \
    --semantic --seed 42 \
    --corpus data/processed/corpus_scielo60.json \
    --checkpoint-dir experiments/results/.ckpt60 \
    --output experiments/results/comparacao_scielo60.json \
    > experiments/results/run_scielo60.log 2>&1 &
```

Os arquivos de `experiments/results/` e `data/processed/` não são versionados,
conforme o `.gitignore`; os artefatos citados estão na minha árvore local.
