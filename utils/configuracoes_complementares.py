"""
Configuracoes de preditores da analise de sensibilidade dos blocos clinicos, definidas a partir da
configuracao final (chave 'corrigida').

Ficam fora de `configuracoes.NOMES` de proposito: os notebooks 09 e 10 percorrem essa
lista, e inclui-las ali mudaria os 30 modelos do estudo principal.

  'inicial'          -> 27 preditores: sociodemograficos, temporais, sintomas e comorbidades
  'alarme_gravidade' -> 26 preditores: 24 campos de sinais de alarme e de criterios de
                        gravidade e os 2 indicadores de bloco avaliado

As duas particionam os 53 preditores da configuracao final. 'inicial' e uma coleta inicial
PRESUMIDA: a ficha nao data o preenchimento de cada campo.
"""
from sklearn.compose import ColumnTransformer

try:  # execucao via pacote (import utils.configuracoes_complementares)
    from utils import configuracoes
    from utils.preprocessamento import preprocessador
except ImportError:  # execucao direta (python utils/configuracoes_complementares.py)
    import configuracoes
    from preprocessamento import preprocessador

CONFIG_BASE = "corrigida"

_FINAL = configuracoes.preditores(CONFIG_BASE)
_BLOCOS = [
    c for c in _FINAL if c.startswith(("ALRM_", "GRAV_"))
] + [configuracoes.BLOCO_ALARME, configuracoes.BLOCO_GRAVIDADE]

PREDITORES = {
    "inicial": [c for c in _FINAL if c not in _BLOCOS],
    "alarme_gravidade": [c for c in _FINAL if c in _BLOCOS],
}

ROTULO = {
    "inicial": "preditores iniciais",
    "alarme_gravidade": "somente alarme e gravidade",
}


def preditores(nome: str) -> list[str]:
    return list(PREDITORES[nome])


def preprocessador_restrito(preds: list[str], familia: str) -> ColumnTransformer:
    """Pre-processador da configuracao final, restrito aos preditores dados."""
    ct, _ = preprocessador(CONFIG_BASE, familia)
    blocos = [(n, t, [c for c in cols if c in preds]) for n, t, cols in ct.transformers]
    return ColumnTransformer(
        [b for b in blocos if b[2]],
        remainder=ct.remainder,
        verbose_feature_names_out=False,
    )


if __name__ == "__main__":
    for nome, preds in PREDITORES.items():
        print(f"{nome} - {len(preds)} preditores\n  {', '.join(preds)}")
