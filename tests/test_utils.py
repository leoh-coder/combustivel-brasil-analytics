import pandas as pd

from src.utils import formatar_horario_brasilia


def test_horario_sai_no_fuso_de_brasilia():
    timestamp = pd.Timestamp("2026-01-10 02:30", tz="UTC").timestamp()
    assert formatar_horario_brasilia(timestamp) == "09/01/2026 23:30"
