# Resumidor Automático de Textos Científicos em Português

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25092860.svg)](https://doi.org/10.5281/zenodo.25092860)

**Maurício Antonelli de Oliveira** ([ORCID 0009-0009-5883-5362](https://orcid.org/0009-0009-5883-5362)), com orientação do Prof. Rodrigo Elias Bianchi
Iniciação Científica (PIVICT 2025), IFSP Campus São Carlos

Sumarização automática de artigos científicos em português brasileiro usando apenas modelos de linguagem abertos e CPU, com avaliação comparativa entre modelos, análise de incerteza por bootstrap e um assistente de perguntas e respostas com RAG sobre documentos institucionais do IFSP.

## Principais resultados

Avaliação em **30 artigos científicos reais do SciELO Brasil**, usando o corpo do artigo como entrada e o resumo escrito pelos próprios autores como referência (seed 42, CPU).

| Modelo | Abordagem | ROUGE-1 | ROUGE-2 | ROUGE-L | Sim. semântica |
|---|---|---|---|---|---|
| GPT-2 | gerativa, pré-treino em inglês | 0.0370 | 0.0000 | 0.0277 | 0.3896 |
| DistilGPT-2 | gerativa, pré-treino em inglês | 0.0380 | 0.0002 | 0.0271 | 0.3936 |
| BERTimbau | extrativa, português | 0.1978 | 0.0451 | 0.1173 | 0.7727 |
| PTT5-summ | abstrativa, português | 0.1981 | 0.0373 | 0.1304 | 0.8030 |
| PTT5-summ-chunk | abstrativa com chunking map-reduce | 0.2181 | 0.0396 | 0.1340 | 0.8305 |

![ROUGE por modelo com IC 95%](docs/img/fig_rouge.png)

**O que os números mostram**

- **O idioma do pré-treino domina o desempenho.** Modelos pré-treinados em inglês ficam com ROUGE-1 perto de 0.04, contra cerca de 0.20 dos modelos em português, com intervalos de confiança de 95% que não se sobrepõem.
- **Entre os modelos em português há empate.** O IC 95% da diferença pareada entre BERTimbau, PTT5-summ e PTT5-summ-chunk inclui zero em todas as métricas com n = 30.
- **Corpus sintético infla resultados.** O PTT5-summ cai de 0.391 para 0.198 em ROUGE-1 ao passar de textos sintéticos para artigos reais.
- **Ler o artigo inteiro ajuda pouco.** O chunking melhorou as quatro métricas, mas sem significância com n = 30 e com custo cerca de 5,6 vezes maior.
- **RAG:** a recuperação com BERTimbau e FAISS traz os trechos certos, mas o gerador base em português ainda não se fundamenta no contexto recuperado.

## Como citar

Relatório final publicado no Zenodo: https://doi.org/10.5281/zenodo.25092860

```
ANTONELLI DE OLIVEIRA, Maurício; BIANCHI, Rodrigo Elias. Resumidor Automático de Textos
Científicos em Português com Modelos de Linguagem Open-Source. Relatório de Iniciação
Científica, IFSP Campus São Carlos. Zenodo, 2026. DOI: 10.5281/zenodo.25092860.
```

---

## Estado atual (dez/2026)

- Ambiente reproduzível com dependências travadas (Python 3.14), seed fixa e decodificação determinística na avaliação (greedy nos modelos causais, beam search nos seq2seq).
- Suíte de testes: **40 passando**.
- Avaliação comparativa executada em dois corpora: 10 textos sintéticos (piloto) e 30 artigos reais do SciELO (principal), com IC 95% por bootstrap.
- Ampliação para 60 artigos de 12 periódicos: corpus coletado, comparação em andamento.
- Metodologia detalhada em `docs/metodologia_rascunho.md`.

---

## Requisitos

- **Python 3.14** (versão usada no desenvolvimento; ver `requirements-lock.txt`).
- Os modelos (GPT-2, DistilGPT-2, BERTimbau) são baixados do Hugging Face na
  primeira execução — é necessário acesso à internet.
- LLaMA-2 está configurado em `summarization/model_loader.py`, mas exige acesso
  gated no Hugging Face e GPU (quantização 4-bit só funciona em CUDA); não é
  utilizado por padrão.

## Instalação

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# ambiente reproduzível (versões travadas)
pip install -r requirements.txt

# para rodar os testes
pip install -r requirements-dev.txt

# alternativa: reprodução bit-a-bit de toda a árvore de dependências
# pip install -r requirements-lock.txt
```

## Uso

### Sumarização (CLI)

```bash
python main.py                          # usa texto de exemplo embutido
python main.py --model distilgpt2       # escolhe o modelo
python main.py --file artigo.txt        # resume um arquivo
python main.py --model bertimbau        # sumarização extrativa
python main.py --list-models            # lista modelos disponíveis
```

### Coletar o corpus científico real (SciELO)

```bash
python -m data.coletar_scielo --n 30 --out data/processed/corpus_scielo.json
```

Monta um corpus de artigos científicos **reais** em PT-BR do SciELO Brasil:
entrada = corpo do artigo (JATS `<body>`), referência = resumo do autor
(JATS `<abstract>`). Distribui a coleta entre periódicos de áreas variadas e
remove do corpo qualquer réplica do resumo (evita vazamento da referência).

Para conferir que nenhum resumo vazou para a entrada:

```bash
python -m data.verificar_vazamento --corpus data/processed/corpus_scielo60.json \
    --out docs/vazamento_scielo60.json
```
A saída fica em `data/processed/` (fora do versionamento).

### Comparação entre modelos

```bash
python -m experiments.compare_models \
    --models gpt2 distilgpt2 bertimbau ptt5-summ \
    --semantic --seed 42 \
    --output experiments/results/comparacao.json

# gerar tabela e figuras a partir do JSON
python -m experiments.gerar_figuras \
    --input experiments/results/comparacao.json --outdir experiments/results

# rodar sobre o corpus científico real (SciELO) em vez do sintético
python -m experiments.compare_models \
    --models gpt2 distilgpt2 bertimbau ptt5-summ ptt5-summ-chunk \
    --semantic --seed 42 \
    --corpus data/processed/corpus_scielo.json \
    --checkpoint-dir experiments/results/.ckpt \
    --output experiments/results/comparacao_scielo5.json
```

`--checkpoint-dir` grava um checkpoint após cada artigo: se a execução for
interrompida, basta rodar o mesmo comando que ela retoma de onde parou.

### Análise de incerteza (IC 95%)

```bash
python -m experiments.analise_estatistica \
    --input experiments/results/comparacao_scielo5.json \
    --corpus data/processed/corpus_scielo.json \
    --comparar ptt5-summ-chunk ptt5-summ --semantic \
    --out experiments/results/scielo5/analise_estatistica.json
```

Roda cada modelo sobre o corpus de avaliação, calcula ROUGE (e, com `--semantic`,
similaridade semântica) e imprime uma tabela comparativa. `resultados.json` fica
fora do versionamento (ver `.gitignore`).

### Assistente RAG (IFSP)

```bash
# 1. indexar os documentos institucionais (gera o índice FAISS)
python -m rag_assistant.cli index

# 2. perguntar
python -m rag_assistant.cli query "Qual o prazo para entrega do TCC?"

# 3. modo interativo
python -m rag_assistant.cli chat
```

O índice vetorial é gravado em `data/vector_store/` (fora do versionamento).

> **Estado do RAG:** a recuperação (FAISS + embeddings BERTimbau) retorna as fontes
> corretas. O gerador padrão é o GPorTuguese-2 (`pierreguillou/gpt2-small-portuguese`),
> que produz português coerente, mas por ser um LM base (não ajustado a instruções)
> **ainda não fundamenta a resposta no contexto** — tende a alucinar. Uma resposta
> fundamentada exigiria um modelo PT ajustado a instruções (trabalho futuro).

### Notebook de análise comparativa

```bash
jupyter notebook notebooks/analise_comparativa.ipynb
```

## Testes

```bash
pytest tests/
```

## Estrutura

```
resumidor-llm/
├── data/
│   ├── corpus.py              # corpus de avaliação (10 amostras + resumos de referência)
│   └── raw/                   # documentos institucionais do IFSP (.txt) para o RAG
├── summarization/            # pré-processamento, carregamento de modelos, sumarizadores
├── evaluation/               # métricas ROUGE e similaridade semântica
├── experiments/             # harness de comparação entre modelos
├── rag_assistant/           # pipeline RAG (loader, vector store, retriever, gerador, CLI)
├── utils/                    # utilitários (timer, logging)
├── notebooks/               # análise comparativa
├── tests/                    # testes unitários (pytest)
├── main.py                   # CLI de sumarização
├── requirements.txt          # deps de runtime (travadas)
├── requirements-dev.txt      # deps de teste
└── requirements-lock.txt     # freeze completo (reprodução bit-a-bit)
```

## Notas

- Não são versionados: datasets/PDFs (`data/raw/*.pdf`), dados processados
  (`data/processed/*.json`), índice FAISS (`data/vector_store/`), checkpoints de
  modelo (`*.pt/*.bin/*.safetensors`) e saídas de notebook.
