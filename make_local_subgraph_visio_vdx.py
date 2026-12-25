from pathlib import Path
from xml.sax.saxutils import escape


W, H = 16.0, 9.2


def color_line(color: str) -> str:
    return f'<Line><LineColor>{color}</LineColor><LineWeight>0.018</LineWeight></Line>'


def fill(color: str) -> str:
    return f'<Fill><FillForegnd>{color}</FillForegnd><FillPattern>1</FillPattern></Fill>'


def xform(x, y, w, h):
    return (
        "<XForm>"
        f"<PinX>{x}</PinX><PinY>{y}</PinY><Width>{w}</Width><Height>{h}</Height>"
        f"<LocPinX>{w/2}</LocPinX><LocPinY>{h/2}</LocPinY>"
        "</XForm>"
    )


def rect(shape_id, x, y, w, h, text="", line="#B00000", fill_color="#FFFFFF", weight="0.018"):
    # x, y are center coordinates in inches, Visio origin is bottom-left.
    line_xml = f'<Line><LineColor>{line}</LineColor><LineWeight>{weight}</LineWeight></Line>'
    return f"""
    <Shape ID="{shape_id}" NameU="Rect{shape_id}" Type="Shape" LineStyle="0" FillStyle="0" TextStyle="0">
      {xform(x, y, w, h)}
      {line_xml}
      {fill(fill_color)}
      <Text>{escape(text)}</Text>
      <Geom IX="0">
        <MoveTo IX="1"><X>0</X><Y>0</Y></MoveTo>
        <LineTo IX="2"><X>1</X><Y>0</Y></LineTo>
        <LineTo IX="3"><X>1</X><Y>1</Y></LineTo>
        <LineTo IX="4"><X>0</X><Y>1</Y></LineTo>
        <LineTo IX="5"><X>0</X><Y>0</Y></LineTo>
      </Geom>
      <Char IX="0"><Font>0</Font><Color>#111111</Color><Size>0.16</Size></Char>
      <Para IX="0"><HorzAlign>1</HorzAlign></Para>
    </Shape>"""


def ellipse(shape_id, x, y, w, h, text="", line="#B00000", fill_color="#FFFFFF", weight="0.018"):
    # Approximate ellipse using shape type Foreign is not ideal; this renders as an editable oval in most Visio versions.
    return f"""
    <Shape ID="{shape_id}" NameU="Ellipse{shape_id}" Type="Shape" LineStyle="0" FillStyle="0" TextStyle="0">
      {xform(x, y, w, h)}
      <Line><LineColor>{line}</LineColor><LineWeight>{weight}</LineWeight></Line>
      {fill(fill_color)}
      <Text>{escape(text)}</Text>
      <Geom IX="0">
        <Ellipse IX="1"><X>0.5</X><Y>0.5</Y><A>0</A><B>0.5</B><C>0.5</C><D>0</D></Ellipse>
      </Geom>
      <Char IX="0"><Font>0</Font><Color>#FFFFFF</Color><Size>0.14</Size></Char>
      <Para IX="0"><HorzAlign>1</HorzAlign></Para>
    </Shape>"""


def line(shape_id, x1, y1, x2, y2, color="#B00000", weight="0.025", text="", dash=False):
    x = (x1 + x2) / 2
    y = (y1 + y2) / 2
    w = max(abs(x2 - x1), 0.01)
    h = max(abs(y2 - y1), 0.01)
    lx1 = 0 if x1 <= x2 else 1
    ly1 = 0 if y1 <= y2 else 1
    lx2 = 1 - lx1
    ly2 = 1 - ly1
    dash_xml = "<LinePattern>2</LinePattern>" if dash else ""
    return f"""
    <Shape ID="{shape_id}" NameU="Line{shape_id}" Type="Shape" LineStyle="0" FillStyle="0" TextStyle="0">
      {xform(x, y, w, h)}
      <Line><LineColor>{color}</LineColor><LineWeight>{weight}</LineWeight>{dash_xml}</Line>
      <Text>{escape(text)}</Text>
      <Geom IX="0">
        <MoveTo IX="1"><X>{lx1}</X><Y>{ly1}</Y></MoveTo>
        <LineTo IX="2"><X>{lx2}</X><Y>{ly2}</Y></LineTo>
      </Geom>
    </Shape>"""


def text_box(shape_id, x, y, w, h, text, size=0.18, color="#111111", bold=False):
    return f"""
    <Shape ID="{shape_id}" NameU="Text{shape_id}" Type="Shape" LineStyle="0" FillStyle="0" TextStyle="0">
      {xform(x, y, w, h)}
      <Line><LinePattern>0</LinePattern></Line>
      <Fill><FillPattern>0</FillPattern></Fill>
      <Text>{escape(text)}</Text>
      <Char IX="0"><Font>0</Font><Color>{color}</Color><Size>{size}</Size>{'<Style>1</Style>' if bold else ''}</Char>
      <Para IX="0"><HorzAlign>1</HorzAlign></Para>
    </Shape>"""


def main():
    shapes = []
    sid = 10
    shapes.append(text_box(sid, 8, 8.65, 12.5, 0.45, "局部时空子图构建示意图", size=0.32, color="#7A0000", bold=True)); sid += 1
    shapes.append(text_box(sid, 8, 8.25, 13.5, 0.32, "当前节点 + 一跳候选邻居 + 二跳前瞻节点 → 节点/边特征与动作掩码 → 输入 TS-GNN", size=0.16, color="#555555")); sid += 1

    # Observation ranges
    shapes.append(ellipse(sid, 7.2, 4.55, 9.8, 4.8, "", line="#F0B94D", fill_color="#FFF0C8", weight="0.02")); sid += 1
    shapes.append(ellipse(sid, 7.2, 4.55, 6.8, 3.4, "", line="#C00000", fill_color="#FFF0C8", weight="0.025")); sid += 1
    shapes.append(ellipse(sid, 7.2, 4.55, 8.8, 4.2, "", line="#2F5597", fill_color="#FFF0C8", weight="0.018")); sid += 1

    # Nodes
    nodes = {
        "vc": (7.2, 4.55, "#C00000", "vc"),
        "n1": (4.7, 5.7, "#D92F2F", "1"),
        "n2": (5.6, 3.25, "#D92F2F", "2"),
        "n3": (9.2, 5.65, "#D92F2F", "3"),
        "n4": (10.2, 3.55, "#D92F2F", "4"),
        "a": (3.45, 4.15, "#2F5597", "a"),
        "b": (6.4, 6.85, "#2F5597", "b"),
        "c": (11.0, 5.9, "#2F5597", "c"),
        "d": (11.95, 4.0, "#2F5597", "d"),
    }
    for key, (x, y, c, label) in nodes.items():
        r = 0.42 if key == "vc" else 0.34
        shapes.append(ellipse(sid, x, y, r, r, label, line="#FFFFFF", fill_color=c, weight="0.02")); sid += 1

    # Links
    for target in ["n1", "n2", "n3", "n4"]:
        x1, y1, *_ = nodes["vc"]
        x2, y2, *_ = nodes[target]
        shapes.append(line(sid, x1, y1, x2, y2, color="#C00000", weight="0.025")); sid += 1
    for src, dst in [("n1", "a"), ("n1", "b"), ("n3", "c"), ("n4", "d")]:
        x1, y1, *_ = nodes[src]
        x2, y2, *_ = nodes[dst]
        shapes.append(line(sid, x1, y1, x2, y2, color="#2F5597", weight="0.018", dash=True)); sid += 1

    # Purple external state rays, separate editable lines
    for dst in ["n1", "n2", "n3", "n4"]:
        x2, y2, *_ = nodes[dst]
        shapes.append(line(sid, 2.1, 7.25, x2, y2, color="#6A45B8", weight="0.018")); sid += 1

    # Right feature panel
    shapes.append(rect(sid, 13.75, 5.4, 3.0, 3.15, "", line="#C00000", fill_color="#FFFFFF", weight="0.02")); sid += 1
    shapes.append(rect(sid, 13.75, 6.78, 2.5, 0.45, "子图特征输出", line="#C00000", fill_color="#C00000", weight="0.02")); sid += 1
    shapes.append(rect(sid, 13.75, 6.15, 2.55, 0.58, "节点特征 Xv\n位置/速度/队列/deadline", line="#E5A2A2", fill_color="#FFF5F5")); sid += 1
    shapes.append(rect(sid, 13.75, 5.35, 2.55, 0.58, "边特征 Xe\n时延/可靠性/带宽/稳定性", line="#E5A2A2", fill_color="#FFF5F5")); sid += 1
    shapes.append(rect(sid, 13.75, 4.55, 2.55, 0.58, "动作掩码 M\n屏蔽无效邻居与填充动作", line="#E5A2A2", fill_color="#FFF5F5")); sid += 1
    shapes.append(rect(sid, 13.75, 2.7, 3.0, 0.9, "输入 TS-GNN\nGlocal=(Vlocal, Elocal)", line="#C00000", fill_color="#FFFFFF")); sid += 1
    shapes.append(line(sid, 11.9, 4.5, 12.25, 5.35, color="#C00000", weight="0.025")); sid += 1
    shapes.append(line(sid, 13.75, 3.95, 13.75, 3.15, color="#C00000", weight="0.025")); sid += 1

    # Legend and labels
    shapes.append(rect(sid, 1.1, 0.55, 5.9, 0.55, "红色节点：一跳候选动作    蓝色节点：二跳前瞻节点    红色虚线：一跳范围", line="#E5A2A2", fill_color="#FFF5F5")); sid += 1
    shapes.append(text_box(sid, 4.0, 7.2, 2.2, 0.25, "局部观测范围", size=0.16, color="#C00000", bold=True)); sid += 1
    shapes.append(text_box(sid, 7.1, 3.95, 1.2, 0.25, "当前节点", size=0.14, color="#7A0000", bold=True)); sid += 1

    xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<VisioDocument xmlns="http://schemas.microsoft.com/visio/2003/core">
  <DocumentProperties><Title>局部时空子图构建示意图</Title></DocumentProperties>
  <Fonts><Font ID="0" Name="Microsoft YaHei"/></Fonts>
  <Pages>
    <Page ID="0" NameU="Page-1" Name="局部时空子图">
      <PageSheet>
        <PageProps><PageWidth>{W}</PageWidth><PageHeight>{H}</PageHeight></PageProps>
      </PageSheet>
      <Shapes>
        {''.join(shapes)}
      </Shapes>
    </Page>
  </Pages>
</VisioDocument>
'''
    out = Path("local_spatiotemporal_subgraph_editable.vdx")
    out.write_text(xml, encoding="utf-8")
    print(out.resolve())


if __name__ == "__main__":
    main()
