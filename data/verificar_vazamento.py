import argparse
import json
import re
import unicodedata


def normalizar(texto):
    texto = unicodedata.normalize("NFKC", texto).lower()
    texto = re.sub(r"[^\w\s]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def ngramas(palavras, n):
    return {tuple(palavras[i:i + n]) for i in range(len(palavras) - n + 1)}


def sentencas(texto):
    partes = re.split(r"(?<=[.!?])\s+", texto)
    return [normalizar(p) for p in partes if len(p.split()) >= 8]


def verificar_artigo(artigo, n=8, limiar=0.5):
    corpo = normalizar(artigo["text"])
    referencia = normalizar(artigo["reference_summary"])
    ngr_ref = ngramas(referencia.split(), n)
    ngr_corpo = ngramas(corpo.split(), n)
    sobreposicao = len(ngr_ref & ngr_corpo) / len(ngr_ref) if ngr_ref else 0.0
    copiadas = [s for s in sentencas(artigo["reference_summary"]) if s in corpo]
    return {
        "id": artigo["id"],
        "sobreposicao_ngramas": round(sobreposicao, 4),
        "sentencas_copiadas": len(copiadas),
        "vazamento": sobreposicao >= limiar or len(copiadas) > 0,
    }


def verificar_corpus(corpus, n=8, limiar=0.5):
    resultados = [verificar_artigo(a, n, limiar) for a in corpus]
    return {
        "total": len(resultados),
        "com_vazamento": sum(r["vazamento"] for r in resultados),
        "n_grama": n,
        "limiar": limiar,
        "maior_sobreposicao": max((r["sobreposicao_ngramas"] for r in resultados), default=0.0),
        "artigos": resultados,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--out")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--limiar", type=float, default=0.5)
    args = parser.parse_args()

    with open(args.corpus, encoding="utf-8") as f:
        corpus = json.load(f)

    relatorio = verificar_corpus(corpus, args.n, args.limiar)
    print(f"{relatorio['com_vazamento']} vazamentos em {relatorio['total']} artigos "
          f"(maior sobreposicao de {args.n}-gramas: {relatorio['maior_sobreposicao']:.4f})")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(relatorio, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
