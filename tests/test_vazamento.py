import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.verificar_vazamento import normalizar, verificar_artigo, verificar_corpus


REFERENCIA = "Este estudo avaliou a cobertura vacinal em criancas menores de cinco anos no estado de Sao Paulo."


def artigo(texto):
    return {"id": "a1", "text": texto, "reference_summary": REFERENCIA}


def test_normalizar_remove_pontuacao_e_caixa():
    assert normalizar("Olá,  Mundo!") == "olá mundo"


def test_detecta_resumo_copiado_no_corpo():
    resultado = verificar_artigo(artigo("Introducao. " + REFERENCIA + " Metodos e resultados."))
    assert resultado["vazamento"]
    assert resultado["sentencas_copiadas"] == 1


def test_corpo_sem_resumo_nao_vaza():
    texto = "O trabalho descreve a metodologia de coleta de dados em unidades basicas de saude do interior."
    resultado = verificar_artigo(artigo(texto))
    assert not resultado["vazamento"]
    assert resultado["sobreposicao_ngramas"] == 0.0


def test_verificar_corpus_conta_vazamentos():
    corpus = [artigo(REFERENCIA), artigo("Texto totalmente diferente sem relacao com a referencia do estudo.")]
    relatorio = verificar_corpus(corpus)
    assert relatorio["total"] == 2
    assert relatorio["com_vazamento"] == 1
