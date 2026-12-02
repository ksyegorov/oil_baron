"""График строится только из переданных чисел."""

import json

from backend import charts


def line(name="Brent"):
    return {
        "title": "Спот",
        "unit": "USD/барр.",
        "source": "EIA, 2024",
        "series": [
            {
                "name": name,
                "points": [
                    {"x": "2024-01", "y": 80},
                    {"x": "2024-02", "y": 82, "lower": 70, "upper": 90},
                ],
            }
        ],
    }


def test_prepare_accepts_a_line_and_a_flat_row():
    """Линия и плоский ряд принимаются"""
    prepared = charts.prepare(line())
    assert prepared["chart"]["kind"] == "line"
    assert prepared["message"]["shown"] is True
    assert prepared["message"]["band"] is True

    flat = {
        "title": "Добыча",
        "unit": "млн барр./сут",
        "source": "ОПЕК",
        "x": ["Ирак", "Саудовская Аравия"],
        "y": [4, 9],
        "kind": "bar",
    }
    prepared = charts.prepare(flat)
    assert prepared["chart"]["series"][0]["name"] == "Добыча"
    assert charts.chart_height(prepared["chart"]) == 436


def test_prepare_rejects_invented_shapes():
    """Пустой и сломанный график отвергается"""
    assert "заголовок" in charts.prepare({"unit": "x", "source": "y", "series": []})["error"]
    broken = charts.prepare({"_broken": True})
    assert "JSON" in broken["error"]
    too_long = line()
    too_long["series"][0]["points"] = [{"x": str(i), "y": i} for i in range(charts.MAX_POINTS + 1)]
    assert "Слишком много точек" in charts.prepare(too_long)["error"]
    crossed = line()
    crossed["series"][0]["points"][1]["lower"] = 95
    assert "нижняя граница" in charts.prepare(crossed)["error"]
    assert charts.prepare({**line(), "kind": "area"})["error"]


def test_option_is_a_line_chart_with_a_band():
    """Линия с интервалом становится спецификацией графика"""
    chart = charts.prepare(line())["chart"]
    spec = charts.option(chart)
    assert spec["yAxis"]["scale"] is True
    assert spec["xAxis"]["data"] == ["2024-01", "2024-02"]
    assert any(series.get("name") == "Brent" for series in spec["series"])
    assert "dataZoom" not in spec
    assert "Brent" in charts.alt_text(chart)
    assert "линия" in charts.caption(chart)


def test_tool_schema_names_saved_series():
    """Описание функции называет сохранённые ряды"""
    tool = charts.chart_tool("brent-spot — спот")
    assert tool["function"]["name"] == "draw_chart"
    assert "brent-spot" in tool["function"]["description"]
    encoded = json.dumps(tool)
    assert "points" in encoded
