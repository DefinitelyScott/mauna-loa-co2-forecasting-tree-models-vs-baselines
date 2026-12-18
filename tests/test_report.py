import pandas as pd

from co2_forecast.report import markdown_table


def test_markdown_table_keeps_integers_and_rounds_floats():
    frame = pd.DataFrame({"mae": [1.234, 5.0]}, index=pd.Index([1975, 1978], name="origin_year"))
    lines = markdown_table(frame).splitlines()
    assert lines[0] == "| origin_year | mae |"
    assert lines[2] == "| 1975 | 1.23 |"
    assert lines[3] == "| 1978 | 5.00 |"
