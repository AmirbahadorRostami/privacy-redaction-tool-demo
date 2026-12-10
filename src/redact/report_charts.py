"""SVG charts from the same rows exported to the report CSV files."""
from xml.etree import ElementTree as ET

_INK = "#172b3a"
_GRID = "#d5dfe5"
_COLORS = ("#0b655c", "#a6431d", "#285593")


def _element(parent, kind, **attributes):
    return ET.SubElement(parent, kind, {key.replace("_", "-"): str(value)
                                         for key, value in attributes.items()})


def _text(parent, x, y, value, **style):
    _element(parent, "text", x=x, y=y, **style).text = str(value)


def _chart(title, description, height):
    root = ET.Element("svg", {"xmlns": "http://www.w3.org/2000/svg", "width": "720",
                              "height": str(height), "viewBox": f"0 0 720 {height}",
                              "role": "img", "aria-labelledby": "title description",
                              "font-family": "Arial, sans-serif", "fill": _INK})
    _element(root, "title", id="title").text = title
    _element(root, "desc", id="description").text = description
    _element(root, "rect", width=720, height=height, fill="#ffffff")
    _text(root, 32, 34, title, font_size=22, font_weight="bold")
    return root


def _color(index):
    return _COLORS[index % len(_COLORS)]


def _line(root, x1, y1, x2, y2, stroke=_GRID, stroke_width=1):
    _element(root, "line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=stroke, stroke_width=stroke_width)


def privacy_utility_chart(rows):
    root = _chart("Privacy exposure and required-detail damage",
                  "Common valid previews. Compare the two lower-is-better rates on separate axes.",
                  440 + len(rows) * 24)
    x0, y0, width, height = 100, 358, 560, 270
    _text(root, 32, 58, f"Common valid previews · {rows[0]['common_valid_prompts']} prompts",
          font_size=14)
    for percent in range(0, 101, 25):
        x = x0 + width * percent / 100
        y = y0 - height * percent / 100
        _line(root, x, y0 - height, x, y0)
        _line(root, x0, y, x0 + width, y)
        _text(root, x, y0 + 28, f"{percent}%", text_anchor="middle", font_size=12)
        _text(root, x0 - 12, y + 4, f"{percent}%", text_anchor="end", font_size=12)
    _text(root, 380, 408, "Residual sensitive-span exposure", text_anchor="middle", font_size=14)
    _text(root, 31, 223, "Required-detail damage", transform="rotate(-90 31 223)",
          text_anchor="middle", font_size=14)

    for index, row in enumerate(rows):
        x, y = row["residual_exposure_rate"], row["required_detail_damage_rate"]
        color = _color(index)
        if x is not None and y is not None:
            # Concentric outlines remain visible when detectors have exactly equal scores.
            _element(root, "circle", cx=x0 + width * x, cy=y0 - height * y, r=5 + 4 * index,
                     fill="none", stroke=color, stroke_width=2)
        else:
            _text(root, 510, 446 + index * 24, "Rate unavailable", fill=color, font_size=13)
        legend_y = 446 + index * 24
        _element(root, "circle", cx=39, cy=legend_y - 4, r=4, fill=color)
        _text(root, 51, legend_y,
              f"{row['config_id']} · {row['valid_previews']} valid · "
              f"{row['automatically_exportable']} automatically exportable", font_size=13)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def latency_chart(rows):
    root = _chart("Warm end-to-end latency",
                  "Median and 95th percentile wall time from valid, measured repetitions.",
                  158 + len(rows) * 44)
    _text(root, 32, 58, "● Median   ◆ 95th percentile   ·   Valid measured repetitions", font_size=13)
    x0, width = 205, 408
    maximum = max((row["p95_ms"] for row in rows if row["p95_ms"] is not None), default=0) or 1
    bottom = 95 + len(rows) * 44
    for index in range(5):
        x = x0 + width * index / 4
        _line(root, x, 86, x, bottom)
        _text(root, x, bottom + 19, f"{maximum * index / 4:.3g}",
              text_anchor="middle", font_size=12)
    _text(root, x0 + width / 2, bottom + 43, "Wall time (ms)", text_anchor="middle", font_size=14)
    for index, row in enumerate(rows):
        y = 108 + 44 * index
        color = _color(index)
        _text(root, 32, y + 4, row["config_id"], font_size=14)
        _text(root, 690, y + 4, f"{row['valid_timed_attempts']}/{row['attempts']}",
              text_anchor="end", font_size=13)
        if row["median_ms"] is None:
            _text(root, x0 + 9, y + 4, "N/A", font_size=13)
            continue
        median = x0 + width * row["median_ms"] / maximum
        p95 = x0 + width * row["p95_ms"] / maximum
        _line(root, x0, y, p95, y, color, 2)
        _element(root, "circle", cx=median, cy=y, r=4.5, fill=color)
        _element(root, "polygon", points=f"{p95},{y-6} {p95+6},{y} {p95},{y+6} {p95-6},{y}",
                 fill="#ffffff", stroke=color, stroke_width=2)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)
