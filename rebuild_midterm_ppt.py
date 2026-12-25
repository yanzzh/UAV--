import html
import os
import posixpath
import re
import shutil
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path


EMU_W = 12192000
EMU_H = 6858000

NS = {
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
}

for prefix, uri in NS.items():
    if prefix != "rel":
        ET.register_namespace(prefix, uri)


def emu(x):
    return int(x)


def escape(text):
    return html.escape(str(text), quote=True)


def shape_text(shape_id, x, y, w, h, lines, font_size=24, bold=False, color="222222",
               name=None, align="l", line_gap=1.05):
    if isinstance(lines, str):
        lines = [lines]
    name = name or f"TextBox {shape_id}"
    body_pr = '<a:bodyPr wrap="square"><a:spAutoFit/></a:bodyPr>'
    paras = []
    for idx, line in enumerate(lines):
        line = "" if line is None else str(line)
        end_para = "" if idx == 0 else ""
        run = (
            f'<a:r><a:rPr lang="zh-CN" sz="{int(font_size * 100)}" '
            f'{"b=\"1\" " if bold else ""}>'
            f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
            f'<a:latin typeface="Microsoft YaHei"/><a:ea typeface="Microsoft YaHei"/>'
            f'</a:rPr><a:t>{escape(line)}</a:t></a:r>'
        )
        paras.append(
            f'<a:p><a:pPr algn="{align}" marL="0" indent="0">'
            f'<a:lnSpc><a:spcPct val="{int(line_gap * 100000)}"/></a:lnSpc>'
            f'</a:pPr>{run}<a:endParaRPr lang="zh-CN" sz="{int(font_size * 100)}"/></a:p>'
        )
    return f"""
    <p:sp>
      <p:nvSpPr>
        <p:cNvPr id="{shape_id}" name="{escape(name)}"/>
        <p:cNvSpPr txBox="1"/>
        <p:nvPr/>
      </p:nvSpPr>
      <p:spPr>
        <a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>
        <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
        <a:noFill/><a:ln><a:noFill/></a:ln>
      </p:spPr>
      <p:txBody>{body_pr}<a:lstStyle/>{''.join(paras)}</p:txBody>
    </p:sp>
    """


def rect(shape_id, x, y, w, h, fill="FFFFFF", line=None, alpha=None, name=None):
    name = name or f"Rect {shape_id}"
    alpha_xml = f'<a:alpha val="{alpha}"/>' if alpha is not None else ""
    line_xml = '<a:ln><a:noFill/></a:ln>' if line is None else f'<a:ln w="12700"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>'
    return f"""
    <p:sp>
      <p:nvSpPr><p:cNvPr id="{shape_id}" name="{escape(name)}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
      <p:spPr>
        <a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>
        <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
        <a:solidFill><a:srgbClr val="{fill}">{alpha_xml}</a:srgbClr></a:solidFill>
        {line_xml}
      </p:spPr>
    </p:sp>
    """


def line(shape_id, x1, y1, x2, y2, color="1F4E79", width=25400):
    x = min(x1, x2)
    y = min(y1, y2)
    w = abs(x2 - x1)
    h = abs(y2 - y1)
    return f"""
    <p:cxnSp>
      <p:nvCxnSpPr><p:cNvPr id="{shape_id}" name="Line {shape_id}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>
      <p:spPr>
        <a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>
        <a:prstGeom prst="line"><a:avLst/></a:prstGeom>
        <a:ln w="{width}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill></a:ln>
      </p:spPr>
    </p:cxnSp>
    """


def picture(shape_id, x, y, w, h, rid, name):
    return f"""
    <p:pic>
      <p:nvPicPr><p:cNvPr id="{shape_id}" name="{escape(name)}"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr>
      <p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>
      <p:spPr>
        <a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>
        <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
      </p:spPr>
    </p:pic>
    """


def title_slide(main, subtitle, speaker, sid_start=10):
    shapes = [
        rect(sid_start, 0, 0, EMU_W, EMU_H, fill="F7F9FC"),
        rect(sid_start + 1, 0, 0, EMU_W, 540000, fill="1F4E79"),
        rect(sid_start + 2, 820000, 1280000, 8400000, 160000, fill="1F4E79"),
        shape_text(sid_start + 3, 820000, 1680000, 9000000, 920000, main, font_size=38, bold=True, color="1A1A1A"),
        shape_text(sid_start + 4, 830000, 2760000, 9000000, 520000, subtitle, font_size=24, color="3A3A3A"),
        shape_text(sid_start + 5, 830000, 4300000, 5200000, 900000, speaker, font_size=22, color="333333"),
        shape_text(sid_start + 6, 830000, 6150000, 9000000, 260000, "BEIJING JIAOTONG UNIVERSITY", font_size=13, color="666666"),
    ]
    return shapes


def standard_slide(title, bullets=None, subtitle=None, images=None, cards=None, footer=None, sid_start=10):
    bullets = bullets or []
    images = images or []
    cards = cards or []
    shapes = [
        rect(sid_start, 0, 0, EMU_W, EMU_H, fill="FFFFFF"),
        rect(sid_start + 1, 0, 0, 330000, EMU_H, fill="1F4E79"),
        shape_text(sid_start + 2, 620000, 330000, 9800000, 520000, title, font_size=26, bold=True, color="1F4E79"),
        line(sid_start + 3, 620000, 950000, 11250000, 950000, color="D9E5F2", width=19050),
    ]
    next_id = sid_start + 4
    if subtitle:
        shapes.append(shape_text(next_id, 700000, 1030000, 10300000, 340000, subtitle, font_size=15, color="666666"))
        next_id += 1
        bullet_y = 1450000
    else:
        bullet_y = 1180000
    if bullets:
        bullet_lines = []
        for item in bullets:
            bullet_lines.append(item if item.startswith("•") else f"• {item}")
        shapes.append(shape_text(next_id, 760000, bullet_y, 6000000 if images else 10300000, 4650000, bullet_lines, font_size=18, color="202020", line_gap=1.2))
        next_id += 1
    for card in cards:
        x, y, w, h, head, body = card
        shapes.append(rect(next_id, x, y, w, h, fill="F5F8FB", line="C9D8E8"))
        next_id += 1
        shapes.append(shape_text(next_id, x + 170000, y + 130000, w - 320000, 260000, head, font_size=16, bold=True, color="1F4E79"))
        next_id += 1
        shapes.append(shape_text(next_id, x + 170000, y + 520000, w - 320000, h - 610000, body, font_size=13, color="333333", line_gap=1.15))
        next_id += 1
    for img in images:
        x, y, w, h, rid, name = img
        shapes.append(picture(next_id, x, y, w, h, rid, name))
        next_id += 1
    if footer:
        shapes.append(shape_text(next_id, 780000, 6420000, 10500000, 250000, footer, font_size=11, color="777777"))
    return shapes


def diagram_slide(title, steps):
    shapes = standard_slide(title, bullets=[])
    next_id = 100
    x0, y0 = 900000, 2100000
    box_w, box_h, gap = 1850000, 700000, 260000
    for i, step in enumerate(steps):
        x = x0 + i * (box_w + gap)
        shapes.append(rect(next_id, x, y0, box_w, box_h, fill="EAF2FB", line="8AAED6"))
        next_id += 1
        shapes.append(shape_text(next_id, x + 110000, y0 + 135000, box_w - 220000, box_h - 160000, step, font_size=13, bold=True, color="1F4E79", align="ctr"))
        next_id += 1
        if i < len(steps) - 1:
            shapes.append(line(next_id, x + box_w + 30000, y0 + box_h // 2, x + box_w + gap - 30000, y0 + box_h // 2, color="1F4E79", width=25400))
            next_id += 1
    return shapes


def make_slide_xml(shapes):
    body = "\n".join(shapes)
    xml = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="{NS["a"]}" xmlns:r="{NS["r"]}" xmlns:p="{NS["p"]}">
  <p:cSld>
    <p:spTree>
      <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
      <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
      {body}
    </p:spTree>
  </p:cSld>
  <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
</p:sld>'''
    return xml.encode("utf-8")


def extract_layout_rels(zip_in, slide_idx):
    rel_name = f"ppt/slides/_rels/slide{slide_idx}.xml.rels"
    if rel_name not in zip_in.namelist():
        return []
    root = ET.fromstring(zip_in.read(rel_name))
    keep = []
    for rel in root:
        typ = rel.attrib.get("Type", "")
        if typ.endswith("/slideLayout"):
            keep.append((rel.attrib.get("Id", "rId1"), typ, rel.attrib.get("Target", "")))
    return keep or [("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout", "../slideLayouts/slideLayout1.xml")]


def make_rels_xml(base_rels, image_rels):
    rels = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
            f'<Relationships xmlns="{NS["rel"]}">']
    for rid, typ, target in base_rels:
        rels.append(f'<Relationship Id="{escape(rid)}" Type="{escape(typ)}" Target="{escape(target)}"/>')
    for rid, target in image_rels:
        rels.append(f'<Relationship Id="{escape(rid)}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{escape(target)}"/>')
    rels.append("</Relationships>")
    return "\n".join(rels).encode("utf-8")


def ensure_png_content_type(content):
    root = ET.fromstring(content)
    ns = "http://schemas.openxmlformats.org/package/2006/content-types"
    has_png = any(el.tag.endswith("Default") and el.attrib.get("Extension") == "png" for el in root)
    if not has_png:
        ET.SubElement(root, f"{{{ns}}}Default", {"Extension": "png", "ContentType": "image/png"})
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def main():
    src = Path("midterm_template.pptx")
    out = Path("飞行器自组网时间敏感性路由技术研究-张艺文-中期报告_修改版.pptx")
    if not src.exists():
        raise FileNotFoundError(src)

    stage1_dir = Path("runs/stage1_routing_compare/20260628_211810")
    stage2_dir = Path("runs/stage2_frer_scheduling/20260629_105224")
    img_paths = {
        "stage1_reward": stage1_dir / "stage1_training_reward.png",
        "stage1_load_delay": stage1_dir / "stage1_load_avg_delay.png",
        "stage1_speed_ontime": stage1_dir / "stage1_speed_on_time_rate.png",
        "stage2_delay": stage2_dir / "stage2_flow_count_delay.png",
        "stage2_slot": stage2_dir / "stage2_slot_cost.png",
    }
    media_items = {}
    media_counter = 1
    for key, path in img_paths.items():
        if path.exists():
            media_name = f"ppt/media/codex_{media_counter}_{path.name}"
            media_items[key] = media_name
            media_counter += 1

    def rid(key, rid_num):
        return f"rId{rid_num}", f"../media/{posixpath.basename(media_items[key])}"

    slides = []
    slides.append(title_slide(
        "飞行器自组网时间敏感性路由技术研究",
        "中期检查汇报",
        "报告人：张艺文    学号：24120152"
    ))
    slides.append(standard_slide("报告内容", cards=[
        (900000, 1600000, 3100000, 1050000, "01 研究意义与目标", "飞行器自组网动态拓扑、链路波动和时间敏感业务传输需求"),
        (4400000, 1600000, 3100000, 1050000, "02 研究内容与进展", "时间敏感路径选择、多业务流调度、路由调度联合优化"),
        (7900000, 1600000, 3100000, 1050000, "03 下一步工作计划", "完善超帧结构、动态调度机制和联合优化仿真验证"),
    ], bullets=[
        "面向飞行器自组网的时间敏感性路径选择算法",
        "面向时间敏感业务的多业务流资源调度机制",
        "飞行器自组网时间敏感性路由与调度联合优化",
    ]))
    slides.append(standard_slide("研究背景与意义", bullets=[
        "飞行器自组网节点高速移动，网络拓扑频繁变化，传统静态路由难以保证路径稳定性。",
        "控制、遥测、视频等业务并发传输，对端到端时延、可靠性和资源利用效率提出差异化要求。",
        "时间敏感业务不仅需要“能到达”，还需要在 deadline 内可靠到达。",
        "研究面向动态拓扑的时间敏感路由与调度机制，对提升飞行器自组网确定性传输能力具有重要意义。",
    ]))
    slides.append(standard_slide("研究目标与技术路线", bullets=[
        "构建飞行器自组网动态图模型，描述节点移动、链路质量和局部邻居状态。",
        "设计基于 TS-GNN/DDQN 的时间敏感路径选择算法，实现动态拓扑下的逐跳路由决策。",
        "设计面向多业务流的 FRER 与优先级时隙调度机制，提高关键业务传输可靠性。",
        "进一步建立路由、FRER 与调度的联合优化框架，实现路径选择与资源分配协同。",
    ]))
    slides.append(standard_slide("研究内容与阶段进展", cards=[
        (780000, 1450000, 3150000, 1100000, "研究内容 1：路径选择", "已完成模型构建、TS-GNN/DDQN 算法设计和对比仿真。"),
        (4380000, 1450000, 3150000, 1100000, "研究内容 2：FRER 与调度", "已完成业务流模型、优先级调度、源端/局部 FRER 初步仿真。"),
        (7980000, 1450000, 3150000, 1100000, "研究内容 3：联合优化", "已形成联合优化框架，后续重点完善反馈机制与实验验证。"),
    ], bullets=[
        "当前进展：第一部分仿真结果较完整；第二部分机制已实现但实验参数仍需优化；第三部分以联合决策框架为后续工作重点。",
    ]))
    slides.append(standard_slide("研究内容 1：时间敏感路径选择算法", bullets=[
        "问题：节点高速移动、链路质量波动和拓扑变化导致路径不稳定。",
        "目标：在满足业务 deadline 的前提下，综合考虑时延、链路可靠性、可用带宽、邻居状态和路径跳数。",
        "方法：将网络表示为动态图结构，采用 TS-GNN 提取局部拓扑特征，并结合 DDQN 进行逐跳下一跳选择。",
    ]))
    slides.append(standard_slide("网络模型与局部观测", bullets=[
        "网络建模为动态图，节点表示飞行器通信节点，边表示满足通信半径和链路质量条件的无线链路。",
        "每个路由决策时刻，当前节点仅观测自身、一跳邻居和部分二跳候选节点，构建局部时空子图。",
        "节点特征包含位置、速度、队列状态、到目的节点距离、剩余时延裕度等信息。",
        "链路特征包含链路质量、传输时延、可靠性、带宽、稳定性和向目的节点推进度。",
    ]))
    slides.append(standard_slide("MDP 路由决策建模", bullets=[
        "状态空间：由局部拓扑结构、节点特征、链路特征、候选邻居集合和业务剩余 deadline 共同描述。",
        "动作空间：当前节点可达邻居集合中的候选下一跳节点。",
        "状态转移：由路由动作、节点移动、链路质量变化和队列状态共同决定。",
        "奖励机制：综合考虑目的节点推进度、链路质量、时延余量、路径稳定性和重复访问惩罚。",
    ]))
    slides.append(standard_slide("TS-GNN/DDQN 路由模型", bullets=[
        "TS-GNN 对局部时空子图进行编码，提取节点状态、邻居关系和链路质量的联合表示。",
        "DDQN 根据候选邻居动作掩码输出下一跳动作价值，避免选择不可达节点。",
        "训练过程中通过经验回放和目标网络更新提高学习稳定性。",
        "路由过程采用逐跳决策方式，直到到达目的节点、超过 deadline 或达到最大跳数。",
    ]))
    slides.append(diagram_slide("路径选择算法流程", [
        "输入动态图状态\\n与业务约束",
        "构建局部\\n时空子图",
        "TS-GNN 提取\\n节点/链路特征",
        "DDQN 计算\\n候选动作价值",
        "选择下一跳\\n并更新路径",
        "判断到达\\n或失败条件",
    ]))
    img_rels_11 = []
    images_11 = []
    if "stage1_reward" in media_items:
        ridv, target = rid("stage1_reward", 10)
        img_rels_11.append((ridv, target))
        images_11.append((6400000, 1500000, 5000000, 3600000, ridv, "stage1_training_reward"))
    slides.append(standard_slide("路径选择算法训练结果", bullets=[
        "训练奖励整体由低到高提升，说明智能体逐渐学习到更稳定的下一跳选择策略。",
        "训练后期奖励在较高水平附近波动，符合动态拓扑和随机业务场景下强化学习训练特征。",
        "该结果表明 TS-GNN/DDQN 模型能够从局部拓扑状态中学习时间敏感路由策略。",
    ], images=images_11))
    img_rels_12 = []
    images_12 = []
    if "stage1_load_delay" in media_items:
        ridv, target = rid("stage1_load_delay", 10)
        img_rels_12.append((ridv, target))
        images_12.append((6200000, 1250000, 5200000, 2450000, ridv, "stage1_load_delay"))
    if "stage1_speed_ontime" in media_items:
        ridv, target = rid("stage1_speed_ontime", 11)
        img_rels_12.append((ridv, target))
        images_12.append((6200000, 3900000, 5200000, 2450000, ridv, "stage1_speed_ontime"))
    slides.append(standard_slide("路径选择算法对比仿真", bullets=[
        "与 Greedy、Shortest-Hop 和 AODV-like 方法相比，TS-GNN-Router 在不同网络负载下保持较低平均端到端时延。",
        "随着节点移动速度变化，TS-GNN-Router 的按时到达率整体保持较高水平。",
        "结果说明该算法能够在动态拓扑下兼顾路径时延、链路质量和业务 deadline。",
    ], images=images_12))
    slides.append(standard_slide("研究内容 2：多业务流资源调度机制", bullets=[
        "问题：多业务流并发传输时存在资源竞争、时延冲突和可靠性不足。",
        "目标：在既定路径结果基础上，为不同业务流分配时隙资源，并通过 FRER 提升关键业务可靠性。",
        "定位：第二部分属于路径结果驱动的调度优化，主要解决路径之后的复制与资源分配问题。",
    ]))
    slides.append(standard_slide("业务流模型与时隙资源模型", bullets=[
        "业务流属性包括源节点、目的节点、deadline、优先级、带宽需求、报文大小、业务类型和可靠性目标。",
        "业务类型包括控制、遥测和视频，不同业务具有差异化的时延与可靠性需求。",
        "调度周期划分为若干固定时隙，业务传输需要占用路径上相应链路的发送时隙。",
        "端到端时延由路径传输时延、排队时延和时隙等待时延共同决定。",
    ]))
    slides.append(standard_slide("FRER 复制与消除机制", bullets=[
        "FRER 通过主副本和备用副本并行传输，提高链路失效或丢包场景下的业务交付概率。",
        "系统根据业务优先级、链路风险、可靠性目标和 deadline 紧迫程度判断是否触发复制。",
        "目的节点依据数据包标识进行重复副本消除，避免上层业务重复接收。",
        "当前已实现源端 FRER 和局部风险触发 FRER 两种方案。",
    ]))
    slides.append(standard_slide("优先级时隙调度机制", bullets=[
        "调度器按照业务优先级、deadline 紧迫程度和路径时延对业务流进行排序。",
        "高优先级且时限紧迫的控制/遥测业务优先分配靠前时隙。",
        "对启用 FRER 的业务，需要同时考虑主副本与备用副本的时隙占用和资源开销。",
        "输出业务是否成功送达、是否满足 deadline、平均等待时延和资源占用情况。",
    ]))
    img_rels_17 = []
    images_17 = []
    if "stage2_delay" in media_items:
        ridv, target = rid("stage2_delay", 10)
        img_rels_17.append((ridv, target))
        images_17.append((6400000, 1350000, 5000000, 2500000, ridv, "stage2_delay"))
    if "stage2_slot" in media_items:
        ridv, target = rid("stage2_slot", 11)
        img_rels_17.append((ridv, target))
        images_17.append((6400000, 4050000, 5000000, 2200000, ridv, "stage2_slot"))
    slides.append(standard_slide("第二部分初步仿真结果与分析", bullets=[
        "初步结果表明，FRER 类方案会带来更高平均时延和时隙开销，这是冗余复制机制的正常代价。",
        "当前 deadline 设置偏紧，且随机丢包场景尚未充分开启，导致 FRER 的可靠性优势没有完全体现。",
        "后续将调整业务 deadline、链路风险和评价指标，重点验证关键业务可靠性提升效果。",
    ], images=images_17))
    slides.append(standard_slide("第二部分后续升级方向", bullets=[
        "设计面向飞行器自组网的周期性超帧结构。",
        "在超帧中划分控制时隙、时间敏感业务时隙、普通业务时隙、FRER 冗余时隙和保护间隔。",
        "由静态优先级调度扩展为动态时隙调度，根据 deadline、链路风险和时隙占用实时调整发送位置。",
        "针对不同业务类型分别统计性能指标，突出关键业务保障效果。",
    ]))
    slides.append(standard_slide("研究内容 3：路由与调度联合优化", bullets=[
        "第三部分不重复建立网络模型，而是在前两部分基础上构建联合决策模型。",
        "第二部分是“路径结果驱动的调度”，第三部分进一步研究“路径选择与时隙资源协同决策”。",
        "核心思想：路径选择不仅考虑链路质量，也提前考虑时隙可用性、FRER 开销和主备路径独立性。",
    ]))
    slides.append(standard_slide("联合优化变量、目标与约束", cards=[
        (780000, 1450000, 3250000, 1200000, "联合决策变量", "主路径选择、FRER 是否触发、备用路径选择、主副本/备用副本时隙分配。"),
        (4350000, 1450000, 3250000, 1200000, "优化目标", "降低端到端时延，提高 deadline 满足率和交付可靠性，控制冗余时隙开销。"),
        (7920000, 1450000, 3250000, 1200000, "约束条件", "路径连通性、业务 deadline、链路可靠性、时隙冲突、FRER 资源开销和主备路径独立性。"),
    ], bullets=[
        "联合优化的关键是将路由层的路径评价与调度层的资源状态统一到一个综合评价函数中。",
    ]))
    slides.append(diagram_slide("联合优化算法流程", [
        "生成候选\\n主路径集合",
        "评估路径时延\\n与时隙可用性",
        "判断 FRER\\n触发条件",
        "选择主备路径\\n与复制策略",
        "联合分配\\n发送时隙",
        "反馈拥塞\\n修正路径评价",
    ]))
    slides.append(standard_slide("联合优化仿真设计", bullets=[
        "对比方案：单路径无调度、单路径优先级调度、源端 FRER、局部风险 FRER、局部风险 FRER + 动态调度。",
        "评价指标：业务成功交付率、deadline 满足率、平均端到端时延、FRER 触发率、平均时隙开销、主备路径重叠率。",
        "实验变量：业务流数量、节点移动速度、链路丢包率、风险触发阈值、时隙数量和业务 deadline。",
        "重点验证：联合优化是否能够在高动态和高风险场景下提升关键业务确定性传输能力。",
    ]))
    slides.append(standard_slide("已取得的进展与成果", bullets=[
        "构建了飞行器自组网动态路由仿真环境，完成节点移动、拓扑更新和链路质量建模。",
        "设计并实现了基于 TS-GNN/DDQN 的时间敏感路径选择算法。",
        "完成了路径选择算法与 Greedy、Shortest-Hop、AODV-like 等方法的对比仿真。",
        "构建了多业务流模型，并初步实现优先级时隙调度、源端 FRER 和局部风险 FRER。",
        "初步形成路由、FRER 与时隙调度协同优化框架，为后续联合优化奠定基础。",
    ]))
    slides.append(standard_slide("下一步工作计划", bullets=[
        "优化第二部分实验设置，调整业务 deadline、链路丢包条件和评价指标，使结果更能体现 FRER 可靠性收益。",
        "完善超帧结构与动态时隙调度机制，增强对控制类和遥测类关键业务的保障能力。",
        "建立路径选择与时隙调度反馈机制，使时隙拥塞状态能够影响路由评价。",
        "完成第三部分联合优化算法仿真，对比不同网络负载和链路风险下的综合性能。",
        "整理中期报告和后续论文材料，完善理论建模、算法描述和仿真分析。",
    ]))
    slides.append(title_slide(
        "谢谢老师",
        "请各位老师批评指正！",
        "飞行器自组网时间敏感性路由技术研究"
    ))

    slide_image_rels = {
        11: img_rels_11,
        12: img_rels_12,
        17: img_rels_17,
    }

    with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        slide_names = {f"ppt/slides/slide{i}.xml" for i in range(1, 26)}
        slide_rel_names = {f"ppt/slides/_rels/slide{i}.xml.rels" for i in range(1, 26)}
        for item in zin.infolist():
            if item.filename in slide_names or item.filename in slide_rel_names:
                continue
            data = zin.read(item.filename)
            if item.filename == "[Content_Types].xml":
                data = ensure_png_content_type(data)
            zout.writestr(item, data)
        for key, media_name in media_items.items():
            source_path = img_paths[key]
            zout.write(source_path, media_name)
        for idx, shapes in enumerate(slides, 1):
            zout.writestr(f"ppt/slides/slide{idx}.xml", make_slide_xml(shapes))
            base_rels = extract_layout_rels(zin, idx)
            zout.writestr(
                f"ppt/slides/_rels/slide{idx}.xml.rels",
                make_rels_xml(base_rels, slide_image_rels.get(idx, [])),
            )
    print(out.resolve())


if __name__ == "__main__":
    main()
