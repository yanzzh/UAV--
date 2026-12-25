import html
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image


EMU_W = 12192000
EMU_H = 6858000

IMG1 = Path(r"C:\Users\ADMINI~1\AppData\Local\Temp\codex-clipboard-1d28720e-87fe-46d9-be20-075f81660e8e.png")
IMG2 = Path(r"C:\Users\ADMINI~1\AppData\Local\Temp\codex-clipboard-1709f349-2efc-432e-b643-0046e2ec0357.png")
OUT = Path("double_dqn_summary.pptx")


def esc(text):
    return html.escape(str(text), quote=True)


def emu_in(inches):
    return int(inches * 914400)


def txt(shape_id, x, y, w, h, lines, size=18, color="1F2937", bold=False, align="l", name=None):
    if isinstance(lines, str):
        lines = [lines]
    paras = []
    for line in lines:
        paras.append(
            f"""
            <a:p>
              <a:pPr algn="{align}"/>
              <a:r>
                <a:rPr lang="zh-CN" sz="{size * 100}" {'b="1"' if bold else ''}>
                  <a:solidFill><a:srgbClr val="{color}"/></a:solidFill>
                  <a:latin typeface="Microsoft YaHei"/>
                  <a:ea typeface="Microsoft YaHei"/>
                  <a:cs typeface="Microsoft YaHei"/>
                </a:rPr>
                <a:t>{esc(line)}</a:t>
              </a:r>
              <a:endParaRPr lang="zh-CN" sz="{size * 100}"/>
            </a:p>
            """
        )
    return f"""
    <p:sp>
      <p:nvSpPr>
        <p:cNvPr id="{shape_id}" name="{esc(name or f'Text {shape_id}')}"/>
        <p:cNvSpPr txBox="1"/>
        <p:nvPr/>
      </p:nvSpPr>
      <p:spPr>
        <a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>
        <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
        <a:noFill/><a:ln><a:noFill/></a:ln>
      </p:spPr>
      <p:txBody>
        <a:bodyPr wrap="square" anchor="t"><a:spAutoFit/></a:bodyPr>
        <a:lstStyle/>
        {''.join(paras)}
      </p:txBody>
    </p:sp>
    """


def rect(shape_id, x, y, w, h, fill="FFFFFF", line="D1D5DB", radius=False, name=None):
    geom = "roundRect" if radius else "rect"
    return f"""
    <p:sp>
      <p:nvSpPr><p:cNvPr id="{shape_id}" name="{esc(name or f'Rect {shape_id}')}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
      <p:spPr>
        <a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>
        <a:prstGeom prst="{geom}"><a:avLst/></a:prstGeom>
        <a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>
        <a:ln w="12700"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>
      </p:spPr>
    </p:sp>
    """


def line(shape_id, x1, y1, x2, y2, color="64748B", width=19050, arrow=False):
    x = min(x1, x2)
    y = min(y1, y2)
    w = abs(x2 - x1) or 1
    h = abs(y2 - y1) or 1
    head = '<a:headEnd type="triangle"/>' if arrow else ""
    return f"""
    <p:cxnSp>
      <p:nvCxnSpPr><p:cNvPr id="{shape_id}" name="Line {shape_id}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>
      <p:spPr>
        <a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>
        <a:prstGeom prst="line"><a:avLst/></a:prstGeom>
        <a:ln w="{width}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill>{head}</a:ln>
      </p:spPr>
    </p:cxnSp>
    """


def pic(shape_id, x, y, w, h, rid, name):
    return f"""
    <p:pic>
      <p:nvPicPr><p:cNvPr id="{shape_id}" name="{esc(name)}"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>
      <p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>
      <p:spPr>
        <a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>
        <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
      </p:spPr>
    </p:pic>
    """


def slide_xml(shapes):
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
       xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
       xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld>
    <p:bg><p:bgPr><a:solidFill><a:srgbClr val="F8FAFC"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
      {''.join(shapes)}
    </p:spTree>
  </p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sld>"""


def build_slide():
    s = []
    sid = 2

    # Title
    s.append(txt(sid, emu_in(0.45), emu_in(0.22), emu_in(7.6), emu_in(0.45),
                 "Double-DQN：目标值计算与 Q 值过估计修正", 25, "0F172A", True)); sid += 1
    s.append(txt(sid, emu_in(9.25), emu_in(0.28), emu_in(3.5), emu_in(0.38),
                 "在线网络选动作，目标网络做评价", 13, "475569", False, "r")); sid += 1
    s.append(line(sid, emu_in(0.45), emu_in(0.78), emu_in(12.9), emu_in(0.78), "CBD5E1", 12700)); sid += 1

    # Main diagram
    s.append(rect(sid, emu_in(0.45), emu_in(0.98), emu_in(8.05), emu_in(3.2), "FFFFFF", "CBD5E1")); sid += 1
    s.append(pic(sid, emu_in(0.66), emu_in(1.17), emu_in(7.64), emu_in(2.85), "rId2", "double_dqn_diagram")); sid += 1

    # Right summary panel
    s.append(rect(sid, emu_in(8.75), emu_in(0.98), emu_in(4.15), emu_in(3.2), "FFFFFF", "CBD5E1")); sid += 1
    s.append(txt(sid, emu_in(9.0), emu_in(1.18), emu_in(3.65), emu_in(0.35),
                 "核心梳理", 18, "1D4ED8", True)); sid += 1
    s.append(txt(sid, emu_in(9.0), emu_in(1.62), emu_in(3.65), emu_in(2.1), [
        "1. 传统 DQN：同一网络既选择动作又估计价值，容易把噪声放大为 Q 值高估。",
        "2. Double-DQN：把“选择”和“评价”拆开，降低目标值偏差。",
        "3. 训练时只更新在线网络；目标网络定期/软更新，提供更稳定的目标。"
    ], 12, "334155")); sid += 1
    s.append(rect(sid, emu_in(9.0), emu_in(3.55), emu_in(3.65), emu_in(0.42), "EFF6FF", "BFDBFE", True)); sid += 1
    s.append(txt(sid, emu_in(9.15), emu_in(3.64), emu_in(3.35), emu_in(0.25),
                 "效果：提升训练稳定性与收敛性能", 12, "1E40AF", True, "c")); sid += 1

    # Formula strip
    s.append(rect(sid, emu_in(0.45), emu_in(4.45), emu_in(12.45), emu_in(1.03), "FFFFFF", "CBD5E1")); sid += 1
    s.append(txt(sid, emu_in(0.72), emu_in(4.62), emu_in(2.5), emu_in(0.25),
                 "公式链", 16, "0F766E", True)); sid += 1
    formula = [
        "a* = argmax_a Q_online(s', a)",
        "y = r + γ Q_target(s', a*)",
        "L(θ) = 1/N Σ_i ( y_i - Q(s_i, a_i; θ) )²"
    ]
    s.append(txt(sid, emu_in(0.72), emu_in(4.98), emu_in(11.85), emu_in(0.32),
                 "  →  ".join(formula), 15, "111827", True, "c")); sid += 1

    # Step flow
    steps = [
        ("输入下一状态 s'", "进入在线 Q 网络"),
        ("在线网络选动作", "得到 a*"),
        ("目标网络估值", "计算 Q_target(s', a*)"),
        ("构造 TD 目标", "y = r + γQ_target"),
        ("最小化损失", "反向更新在线网络"),
    ]
    x0 = 0.58
    y = 5.85
    bw = 2.22
    gap = 0.22
    for i, (head, body) in enumerate(steps):
        x = emu_in(x0 + i * (bw + gap))
        fill = ["ECFEFF", "F0FDF4", "FFF7ED", "FEEF2F", "EEF2FF"][i]
        edge = ["67E8F9", "86EFAC", "FDBA74", "FCA5A5", "C7D2FE"][i]
        s.append(rect(sid, x, emu_in(y), emu_in(bw), emu_in(0.83), fill, edge, True)); sid += 1
        s.append(txt(sid, x + emu_in(0.1), emu_in(y + 0.12), emu_in(bw - 0.2), emu_in(0.25),
                     head, 12, "0F172A", True, "c")); sid += 1
        s.append(txt(sid, x + emu_in(0.1), emu_in(y + 0.43), emu_in(bw - 0.2), emu_in(0.25),
                     body, 10, "475569", False, "c")); sid += 1
        if i < len(steps) - 1:
            s.append(line(sid, emu_in(x0 + (i + 1) * bw + i * gap + 0.02), emu_in(y + 0.42),
                          emu_in(x0 + (i + 1) * (bw + gap) - 0.04), emu_in(y + 0.42),
                          "94A3B8", 12700, True)); sid += 1

    return s


def write_package(out_path):
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    media_dir = Path("_ppt_media_tmp")
    media_dir.mkdir(exist_ok=True)
    copied_img1 = media_dir / "double_dqn_diagram.png"
    copied_img2 = media_dir / "double_dqn_formula_source.png"
    shutil.copyfile(IMG1, copied_img1)
    shutil.copyfile(IMG2, copied_img2)
    # Touch images to ensure the files are valid before packaging.
    Image.open(copied_img1).verify()
    Image.open(copied_img2).verify()

    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
  <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>
  <Override PartName="/ppt/slides/slide1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>
  <Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>
  <Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>
  <Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>
</Types>"""

    root_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>"""

    core = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
 xmlns:dc="http://purl.org/dc/elements/1.1/"
 xmlns:dcterms="http://purl.org/dc/terms/"
 xmlns:dcmitype="http://purl.org/dc/dcmitype/"
 xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:title>Double-DQN 原理梳理</dc:title>
  <dc:creator>Codex</dc:creator>
  <cp:lastModifiedBy>Codex</cp:lastModifiedBy>
  <dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created>
  <dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified>
</cp:coreProperties>"""

    app = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"
 xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
  <Application>Microsoft PowerPoint</Application>
  <PresentationFormat>On-screen Show (16:9)</PresentationFormat>
  <Slides>1</Slides>
</Properties>"""

    presentation = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
 xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>
  <p:sldIdLst><p:sldId id="256" r:id="rId2"/></p:sldIdLst>
  <p:sldSz cx="{EMU_W}" cy="{EMU_H}" type="screen16x9"/>
  <p:notesSz cx="6858000" cy="9144000"/>
  <p:defaultTextStyle/>
</p:presentation>"""

    pres_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide1.xml"/>
</Relationships>"""

    slide_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/double_dqn_diagram.png"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/double_dqn_formula_source.png"/>
</Relationships>"""

    master = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
 xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld><p:spTree>
    <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
    <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{EMU_W}" cy="{EMU_H}"/><a:chOff x="0" y="0"/><a:chExt cx="{EMU_W}" cy="{EMU_H}"/></a:xfrm></p:grpSpPr>
  </p:spTree></p:cSld>
  <p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>
  <p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>
  <p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles>
</p:sldMaster>"""

    master_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>
</Relationships>"""

    layout = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
 xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank" preserve="1">
  <p:cSld name="Blank"><p:spTree>
    <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
    <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{EMU_W}" cy="{EMU_H}"/><a:chOff x="0" y="0"/><a:chExt cx="{EMU_W}" cy="{EMU_H}"/></a:xfrm></p:grpSpPr>
  </p:spTree></p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sldLayout>"""

    layout_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>
</Relationships>"""

    theme = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="Office Theme">
  <a:themeElements>
    <a:clrScheme name="Office">
      <a:dk1><a:sysClr val="windowText" lastClr="000000"/></a:dk1>
      <a:lt1><a:sysClr val="window" lastClr="FFFFFF"/></a:lt1>
      <a:dk2><a:srgbClr val="1F2937"/></a:dk2>
      <a:lt2><a:srgbClr val="F8FAFC"/></a:lt2>
      <a:accent1><a:srgbClr val="2563EB"/></a:accent1>
      <a:accent2><a:srgbClr val="0F766E"/></a:accent2>
      <a:accent3><a:srgbClr val="F97316"/></a:accent3>
      <a:accent4><a:srgbClr val="DC2626"/></a:accent4>
      <a:accent5><a:srgbClr val="7C3AED"/></a:accent5>
      <a:accent6><a:srgbClr val="0891B2"/></a:accent6>
      <a:hlink><a:srgbClr val="0000FF"/></a:hlink>
      <a:folHlink><a:srgbClr val="800080"/></a:folHlink>
    </a:clrScheme>
    <a:fontScheme name="Office"><a:majorFont><a:latin typeface="Microsoft YaHei"/></a:majorFont><a:minorFont><a:latin typeface="Microsoft YaHei"/></a:minorFont></a:fontScheme>
    <a:fmtScheme name="Office"><a:fillStyleLst/><a:lnStyleLst/><a:effectStyleLst/><a:bgFillStyleLst/></a:fmtScheme>
  </a:themeElements>
</a:theme>"""

    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", root_rels)
        z.writestr("docProps/core.xml", core)
        z.writestr("docProps/app.xml", app)
        z.writestr("ppt/presentation.xml", presentation)
        z.writestr("ppt/_rels/presentation.xml.rels", pres_rels)
        z.writestr("ppt/slides/slide1.xml", slide_xml(build_slide()))
        z.writestr("ppt/slides/_rels/slide1.xml.rels", slide_rels)
        z.writestr("ppt/slideMasters/slideMaster1.xml", master)
        z.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", master_rels)
        z.writestr("ppt/slideLayouts/slideLayout1.xml", layout)
        z.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", layout_rels)
        z.writestr("ppt/theme/theme1.xml", theme)
        z.write(copied_img1, "ppt/media/double_dqn_diagram.png")
        z.write(copied_img2, "ppt/media/double_dqn_formula_source.png")

    shutil.rmtree(media_dir, ignore_errors=True)
    print(out_path.resolve())


if __name__ == "__main__":
    write_package(OUT)
