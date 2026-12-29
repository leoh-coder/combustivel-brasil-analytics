import pandas as pd

from src.eda import agrupar_bandeiras


def test_bandeiras_menores_viram_outras_com_media_ponderada():
    df = pd.DataFrame({
        "ano": 2024,
        "mes": 1,
        "bandeira": ["A", "B", "C", "D"],
        "preco_medio": [5.0, 6.0, 4.0, 8.0],
        "n_registros": [100, 50, 30, 10],
    })
    precos = agrupar_bandeiras(df, top_n=2).set_index("bandeira")["preco_medio"]
    assert precos.to_dict() == {"A": 5.0, "B": 6.0, "Outras": 5.0}
