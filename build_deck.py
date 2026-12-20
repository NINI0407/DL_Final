"""Build the Chinese presentation deck (python-pptx). Run: python build_deck.py"""
import random
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

ROOT = Path(__file__).parent
FIG = ROOT / "figures"
OUT = ROOT / "GDSC_藥物敏感度預測_簡報.pptx"
FONT = "Microsoft JhengHei"

NAVY = RGBColor(0x17, 0x23, 0x4A)
RED = RGBColor(0xBA, 0x3A, 0x3C)
BLUE = RGBColor(0x28, 0x5F, 0xA8)
LBLUE = RGBColor(0xDC, 0xE9, 0xF8)
GOLD = RGBColor(0xFF, 0xD8, 0x1F)
INK = RGBColor(0x22, 0x2B, 0x3A)
GRAY = RGBColor(0x6B, 0x74, 0x82)
LGRAY = RGBColor(0xE4, 0xE7, 0xEC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x2E, 0x8B, 0x57)
ORANGE = RGBColor(0xF2, 0x7A, 0x30)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
page = [0]


# ---------- helpers ----------
def rect(s, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line; sh.line.width = Pt(1.25)
    sh.shadow.inherit = False
    return sh


def text(s, x, y, w, h, content, size=20, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, shape=None):
    """content: str or list of str / (str, dict) paragraphs."""
    tb = shape or s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.08)
    tf.margin_top = tf.margin_bottom = Inches(0.04)
    paras = content if isinstance(content, list) else [content]
    for i, p in enumerate(paras):
        opts = {}
        if isinstance(p, tuple):
            p, opts = p
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = opts.get("align", align)
        para.space_after = Pt(opts.get("after", 6))
        r = para.add_run(); r.text = p
        r.font.name = FONT
        r.font.size = Pt(opts.get("size", size))
        r.font.bold = opts.get("bold", bold)
        r.font.color.rgb = opts.get("color", color)
    return tb


def box(s, x, y, w, h, fill, content, size=18, color=WHITE, bold=False, line=None,
        shape=MSO_SHAPE.ROUNDED_RECTANGLE, align=PP_ALIGN.CENTER):
    sh = rect(s, x, y, w, h, fill, line, shape)
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = 0.12
    text(s, 0, 0, 0, 0, content, size, color, bold, align, MSO_ANCHOR.MIDDLE, shape=sh)
    return sh


def arrow(s, x, y, w, h, fill=GRAY, shape=MSO_SHAPE.RIGHT_ARROW):
    return rect(s, x, y, w, h, fill, shape=shape)


def pic(s, name, x, y, w, h):
    """Place picture inside box (x,y,w,h), keep aspect, centred."""
    path = FIG / name
    iw, ih = Image.open(path).size
    sc = min(w / iw, h / ih)
    pw, ph = iw * sc, ih * sc
    s.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2),
                         Inches(pw), Inches(ph))


def new_slide(title, notes=None):
    s = prs.slides.add_slide(BLANK)
    page[0] += 1
    rect(s, 0, 0, 13.333, 1.05, NAVY)
    rect(s, 0, 1.05, 13.333, 0.07, RED)
    text(s, 0.55, 0.12, 12.2, 0.85, title, 32, WHITE, True, anchor=MSO_ANCHOR.MIDDLE)
    rect(s, 0, 7.18, 13.333, 0.32, NAVY)
    text(s, 0.5, 7.18, 9, 0.32, "CE6146 深度學習導論 期末專題｜預測癌症藥物敏感度", 11, WHITE,
         anchor=MSO_ANCHOR.MIDDLE)
    text(s, 12.0, 7.18, 1.0, 0.32, str(page[0]), 11, WHITE, align=PP_ALIGN.RIGHT,
         anchor=MSO_ANCHOR.MIDDLE)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def takeaway(s, msg, y=6.45):
    box(s, 0.55, y, 12.2, 0.6, LBLUE, msg, 20, NAVY, True, shape=MSO_SHAPE.ROUNDED_RECTANGLE)


# ---------- 1. title ----------
s = prs.slides.add_slide(BLANK); page[0] += 1
rect(s, 0, 1.6, 13.333, 2.6, NAVY)
rect(s, 0, 4.2, 13.333, 0.9, RED)
rect(s, 0, 5.1, 13.333, 1.5, BLUE)
text(s, 0.8, 1.75, 11.7, 1.4, "用 AI 預測：抗癌藥對這顆癌細胞有沒有效？", 42, WHITE, True,
     PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
text(s, 0.8, 3.1, 11.7, 0.9, "Predicting Cancer Drug Sensitivity with Entity Embeddings", 24, LBLUE,
     False, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
text(s, 0.8, 4.2, 11.7, 0.9, "GDSC 癌症藥物敏感度資料集 × 深度學習", 28, GOLD, True,
     PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
text(s, 0.8, 5.3, 11.7, 1.1, ["CE6146 深度學習導論｜期末專題報告", "2026/12/24"], 20, WHITE,
     False, PP_ALIGN.CENTER)
s.notes_slide.notes_text_frame.text = "開場：今天要講的是用深度學習幫忙預測藥物對癌細胞的效果。"

# ---------- 2. why ----------
s = new_slide("為什麼要預測？——實驗室試藥又貴又慢",
              "969 種癌細胞 × 295 種藥 = 約 28.6 萬種組合，實際只做了 84.7%。")
text(s, 0.55, 1.35, 6.0, 0.5, "把整個實驗想成一張大表格", 24, BLUE, True)
random.seed(7)
cols, rows, cw, ch = 24, 14, 0.235, 0.235
gx, gy = 0.8, 1.95
for r in range(rows):
    for c in range(cols):
        known = random.random() < 0.847
        cell = rect(s, gx + c * cw, gy + r * ch, cw - 0.03, ch - 0.03, BLUE if known else LGRAY)
text(s, gx, gy + rows * ch + 0.02, cols * cw, 0.4, "295 種藥物 →", 16, GRAY, align=PP_ALIGN.CENTER)
text(s, 0.0, gy + 0.3, 0.75, 1.6, ["969", "種", "癌", "細", "胞"], 14, GRAY, align=PP_ALIGN.CENTER)
# legend
rect(s, 0.8, 5.95, 0.25, 0.25, BLUE); text(s, 1.1, 5.87, 3.2, 0.4, "已做過實驗（84.7%）", 16)
rect(s, 4.1, 5.95, 0.25, 0.25, LGRAY); text(s, 4.4, 5.87, 3.2, 0.4, "沒做過 → 想預測", 16)
# right: bullets
box(s, 7.3, 1.45, 5.5, 1.35, LBLUE,
    [("真實世界的困擾", {"bold": True, "color": RED, "size": 20}),
     ("每一種藥 × 每一種癌細胞都要做實驗：花錢、花時間，永遠做不完。", {"color": INK, "size": 18})],
    shape=MSO_SHAPE.ROUNDED_RECTANGLE, align=PP_ALIGN.LEFT)
box(s, 7.3, 3.0, 5.5, 1.35, LBLUE,
    [("我們的做法", {"bold": True, "color": RED, "size": 20}),
     ("拿「已經做過的實驗」教電腦，再請它猜「還沒做的格子」。", {"color": INK, "size": 18})],
    shape=MSO_SHAPE.ROUNDED_RECTANGLE, align=PP_ALIGN.LEFT)
box(s, 7.3, 4.55, 5.5, 1.35, LBLUE,
    [("研究問題", {"bold": True, "color": RED, "size": 20}),
     ("只知道「是哪顆細胞、哪種藥」，能猜多準？神經網路比傳統方法強嗎？",
      {"color": INK, "size": 18})],
    shape=MSO_SHAPE.ROUNDED_RECTANGLE, align=PP_ALIGN.LEFT)
takeaway(s, "目標：補完那些「灰色格子」，幫研究者先篩出值得做的實驗（左圖為示意）")

# ---------- 3. data ----------
s = new_slide("資料長什麼樣？——一筆資料 = 一次試藥實驗",
              "LN_IC50 是取對數的 IC50；IC50 = 殺死一半癌細胞所需的藥物濃度。")
box(s, 0.55, 1.5, 3.3, 1.5, BLUE, [("癌細胞株", {"size": 22, "bold": True}), ("969 種", {"size": 30, "bold": True}),
                                   ("例：乳癌、肺癌、血癌…", {"size": 14})])
text(s, 3.9, 1.85, 0.6, 0.8, "＋", 40, GRAY, True, PP_ALIGN.CENTER)
box(s, 4.55, 1.5, 3.3, 1.5, BLUE, [("抗癌藥物", {"size": 22, "bold": True}), ("295 種", {"size": 30, "bold": True}),
                                   ("例：作用在細胞分裂的藥", {"size": 14})])
text(s, 7.9, 1.85, 0.6, 0.8, "→", 40, GRAY, True, PP_ALIGN.CENTER)
box(s, 8.55, 1.5, 4.2, 1.5, RED, [("要預測的答案：LN_IC50", {"size": 22, "bold": True}),
                                  ("一個「藥效分數」", {"size": 16})])
box(s, 0.55, 3.35, 12.2, 1.15, LBLUE,
    [("242,035 筆實驗紀錄", {"size": 26, "bold": True, "color": NAVY}),
     ("（約 24 萬次「某顆癌細胞 + 某種藥」的實驗結果）", {"size": 16, "color": GRAY})],
    shape=MSO_SHAPE.ROUNDED_RECTANGLE)
# score scale
text(s, 0.55, 4.65, 12, 0.5, "藥效分數怎麼看？—— 數字越小，藥越有效", 22, NAVY, True)
bar = rect(s, 0.9, 5.25, 11.5, 0.35, BLUE)
bar.fill.gradient(); bar.fill.gradient_angle = 0
bar.fill.gradient_stops[0].color.rgb = BLUE
bar.fill.gradient_stops[1].color.rgb = RED
text(s, 0.7, 5.65, 4.5, 0.8, ["−8", "很小的藥量就有效 ✔"], 16, BLUE, True)
text(s, 5.2, 5.65, 3.0, 0.8, ["平均 2.8"], 16, GRAY, True, PP_ALIGN.CENTER)
text(s, 8.1, 5.65, 4.4, 0.8, ["+13", "要很大藥量才有效 ✘（抗藥）"], 16, RED, True, PP_ALIGN.RIGHT)
takeaway(s, "資料只有「類別」（是哪顆細胞、哪種藥、什麼組織…），沒有基因數值", y=6.5)

# ---------- 4. distribution ----------
s = new_slide("資料觀察①：大多數藥「不太有效」，少數很強",
              "SD=2.76 就是『每次都猜平均值』的誤差，是之後比較的底線。")
pic(s, "01_target_distribution.png", 0.4, 1.35, 7.6, 5.0)
box(s, 8.3, 1.5, 4.5, 1.5, LBLUE,
    [("看圖重點", {"bold": True, "color": RED, "size": 20}),
     ("多數實驗集中在 2～6，左邊拖著一條長尾：那些是「超有效」的案例。", {"size": 17, "color": INK})],
    align=PP_ALIGN.LEFT)
box(s, 8.3, 3.2, 4.5, 1.7, LBLUE,
    [("什麼是「笨方法」？", {"bold": True, "color": RED, "size": 20}),
     ("永遠猜平均值 2.8。誤差（標準差）= 2.76，這是我們要超越的「及格線」。",
      {"size": 17, "color": INK})], align=PP_ALIGN.LEFT)
box(s, 8.3, 5.1, 4.5, 1.2, NAVY, [("笨方法誤差 2.76", {"size": 24, "bold": True, "color": GOLD}),
                                  ("越低越好", {"size": 16})])
takeaway(s, "任何聰明的模型，誤差都要明顯小於 2.76 才有意義")

# ---------- 5. pathway ----------
s = new_slide("資料觀察②：不同「作用機制」的藥，效果差很多",
              "模型之後要自己學會這件事。")
pic(s, "03_pathway_response.png", 0.4, 1.3, 7.2, 5.5)
box(s, 7.9, 1.5, 4.9, 1.6, BLUE,
    [("最有效：干擾細胞分裂", {"size": 21, "bold": True}),
     ("（Mitosis、蛋白質降解）\n癌細胞一直分裂，抓住這點就很致命", {"size": 16})])
box(s, 7.9, 3.3, 4.9, 1.6, RED,
    [("最沒效：JNK/p38、代謝類", {"size": 21, "bold": True}),
     ("多數癌細胞不太理會這類藥", {"size": 16})])
box(s, 7.9, 5.1, 4.9, 1.2, LBLUE,
    [("藍色往左 = 更敏感；紅色往右 = 更抗藥", {"size": 17, "color": NAVY, "bold": True})])
takeaway(s, "「哪一種藥」本身就帶有很多資訊 → 模型需要把它記起來", y=6.5)

# ---------- 6. leakage ----------
s = new_slide("兩個刻意「不用」的欄位：避免作弊",
              "AUC 與 Z_SCORE 來自同一條劑量反應曲線。")
text(s, 0.55, 1.35, 12.2, 0.5, "想像考試：不能把「答案的另一種寫法」一起給學生看", 24, NAVY, True)
box(s, 0.7, 2.2, 3.6, 1.6, LBLUE, [("題目", {"size": 20, "bold": True, "color": NAVY}),
                                   ("細胞 + 藥物", {"size": 20, "color": INK})])
box(s, 4.9, 2.2, 3.6, 1.6, RED, [("標準答案", {"size": 20, "bold": True}),
                                 ("LN_IC50", {"size": 24, "bold": True})])
box(s, 9.1, 2.2, 3.6, 1.6, GRAY, [("AUC / Z_SCORE", {"size": 22, "bold": True}),
                                  ("同一份實驗的「答案變形」", {"size": 15})])
text(s, 4.25, 2.6, 0.7, 0.8, "→", 32, GRAY, True, PP_ALIGN.CENTER)
text(s, 8.45, 2.6, 0.7, 0.8, "≈", 32, GRAY, True, PP_ALIGN.CENTER)
box(s, 0.7, 4.2, 5.9, 1.8, LBLUE,
    [("✘ 如果把它們當輸入", {"size": 21, "bold": True, "color": RED}),
     ("等於偷看答案，分數會虛高（R² 逼近 1.0），但那不是真的「預測」", {"size": 17, "color": INK})],
    align=PP_ALIGN.LEFT)
box(s, 6.8, 4.2, 5.9, 1.8, LBLUE,
    [("✔ 我們的做法", {"size": 21, "bold": True, "color": GREEN}),
     ("只用「題目」資訊：細胞與藥物的身分與標籤，成績才可信", {"size": 17, "color": INK})],
    align=PP_ALIGN.LEFT)
takeaway(s, "誠實的評估，比漂亮的分數更重要")

# ---------- 7. split ----------
s = new_slide("怎麼考試才公平？——資料分成三份",
              "先切資料、再編碼；編碼器只用訓練集學，避免測試集洩漏。")
text(s, 0.55, 1.35, 12.2, 0.5, "242,035 筆實驗，隨機切成 70 / 15 / 15", 24, NAVY, True)
x0, W = 0.7, 11.9
box(s, x0, 2.1, W * 0.70, 1.3, BLUE, [("訓練集 70%", {"size": 24, "bold": True}),
                                      ("課本＋習題：模型從這裡學", {"size": 16})],
    shape=MSO_SHAPE.RECTANGLE)
box(s, x0 + W * 0.70, 2.1, W * 0.15, 1.3, ORANGE, [("驗證 15%", {"size": 18, "bold": True}),
                                                  ("模擬考", {"size": 14})], shape=MSO_SHAPE.RECTANGLE)
box(s, x0 + W * 0.85, 2.1, W * 0.15, 1.3, RED, [("測試 15%", {"size": 18, "bold": True}),
                                                ("期末考", {"size": 14})], shape=MSO_SHAPE.RECTANGLE)
box(s, 0.7, 3.8, 3.8, 2.3, LBLUE,
    [("訓練集", {"size": 20, "bold": True, "color": BLUE}),
     ("調整模型的內部數字", {"size": 17, "color": INK})], align=PP_ALIGN.LEFT)
box(s, 4.75, 3.8, 3.8, 2.3, LBLUE,
    [("驗證集", {"size": 20, "bold": True, "color": ORANGE}),
     ("訓練中途檢查，成績不再進步就喊停（早停）", {"size": 17, "color": INK})], align=PP_ALIGN.LEFT)
box(s, 8.8, 3.8, 3.8, 2.3, LBLUE,
    [("測試集", {"size": 20, "bold": True, "color": RED}),
     ("全程鎖起來，最後只考一次。所有模型都用同一份，比較才公平", {"size": 17, "color": INK})],
    align=PP_ALIGN.LEFT)
takeaway(s, "測試集 36,306 筆，從沒被模型「看過」")

# ---------- 7b. three exam types ----------
s = new_slide("但「考法」不只一種：三種難度的考試",
              "random / cell / drug 三種切分；三種都實際跑過。")
exams = [("① 隨機補格子", "random", "隨機抽走一些實驗當考題", "模型都「認識」這些細胞和藥，只是這一格沒做過", "補完實驗表格的空格", GREEN, "較簡單"),
         ("② 沒見過的細胞株", "cell", "整顆細胞的所有實驗都不給看", "像是來了一位全新的病人", "對新病患有效嗎？", ORANGE, "中等"),
         ("③ 沒見過的藥物", "drug", "整種藥的所有實驗都不給看", "像是研發出一種全新的藥", "對新藥有效嗎？", RED, "最難")]
for i, (h, k, a, b, q, col, lv) in enumerate(exams):
    x = 0.55 + i * 4.15
    box(s, x, 1.45, 3.95, 0.85, col, h, 22, bold=True, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    box(s, x, 2.4, 3.95, 3.0, LBLUE,
        [(a, {"size": 18, "bold": True, "color": NAVY}),
         (b, {"size": 16, "color": INK}),
         ("要回答：" + q, {"size": 16, "bold": True, "color": col}),
         ("難度：" + lv, {"size": 16, "color": GRAY})],
        align=PP_ALIGN.LEFT)
box(s, 0.55, 5.6, 12.2, 0.7, WHITE,
    "考試越接近真實情境（新病人、新藥），越難；只看第一種會高估模型的實力", 18, NAVY, True, line=BLUE)
takeaway(s, "接下來先看第 ① 種的成績，再看另外兩種")

# ---------- 8. embedding ----------
s = new_slide("核心概念：Embedding ＝ 幫每個東西寫一份「個性檔案」",
              "示意圖：不是真實模型輸出。")
box(s, 0.55, 1.4, 5.9, 0.7, GRAY, "傳統：one-hot（只是編號）", 22, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, 0.65, 2.2, 5.8, 2.3,
     ["• 969 顆癌細胞 = 969 個互相獨立的開關",
      "• 「乳癌 A」和「乳癌 B」被當成毫無關係",
      "• 每顆細胞只能靠自己那一點資料學習"], 18)
box(s, 6.9, 1.4, 5.9, 0.7, BLUE, "本專題：Embedding（有座標）", 22, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, 7.0, 2.2, 5.8, 1.2,
     ["• 每顆細胞 = 32 個數字組成的「座標」",
      "• 反應相似的細胞，會自己住得很近"], 18)
# scatter map
mx, my, mw, mh = 7.2, 3.3, 5.3, 2.75
rect(s, mx, my, mw, mh, WHITE, line=LGRAY)
random.seed(3)
clusters = [(1.2, 0.8, BLUE, "A 類細胞"), (3.9, 0.8, RED, "B 類細胞"), (2.5, 1.85, GREEN, "C 類細胞")]
for cx, cy, col, name in clusters:
    for _ in range(11):
        dx, dy = random.gauss(0, 0.28), random.gauss(0, 0.22)
        rect(s, mx + cx + dx, my + cy + dy, 0.16, 0.16, col, shape=MSO_SHAPE.OVAL)
    text(s, mx + cx - 0.6, my + cy + 0.4, 1.4, 0.35, name, 13, col, True, PP_ALIGN.CENTER)
text(s, mx, my + mh - 0.02, mw, 0.3, "（示意：越近 = 對藥物反應越像）", 12, GRAY, align=PP_ALIGN.CENTER)
box(s, 0.55, 4.0, 5.9, 1.9, LBLUE,
    [("白話比喻", {"size": 20, "bold": True, "color": RED}),
     ("one-hot 像只給學生「學號」；embedding 像替每位學生寫一份「個性與專長檔案」，"
      "個性像的人自然分在同一組。", {"size": 16, "color": INK})], align=PP_ALIGN.LEFT)
takeaway(s, "相似的細胞/藥物可以「互相借力」，資料少也學得動")

# ---------- 9. architecture ----------
s = new_slide("模型怎麼運作？——三步驟的神經網路",
              "總參數 122,166。每個隱藏層：Linear + BatchNorm + ReLU + Dropout(0.3)。")
# step labels
for x, lab in [(0.55, "① 每項資訊換成「座標」"), (5.05, "② 全部接起來"), (8.2, "③ 逐層思考，輸出答案")]:
    text(s, x, 1.3, 4.4, 0.45, lab, 20, NAVY, True)
ins = [("細胞株編號", "969 → 32 個數字", BLUE), ("藥物編號", "295 → 32 個數字", RED),
       ("組織類型", "54 → 15 個數字", BLUE), ("癌症類型", "32 → 12 個數字", BLUE),
       ("其他 7 項標籤", "各 4～11 個數字", GRAY)]
for i, (a, b, col) in enumerate(ins):
    y = 1.85 + i * 0.9
    box(s, 0.55, y, 2.1, 0.75, col, a, 15, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    box(s, 2.8, y, 1.9, 0.75, LBLUE, b, 13, NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
arrow(s, 4.75, 3.7, 0.4, 0.4)
box(s, 5.25, 2.6, 2.3, 2.6, NAVY, [("合併成一長串", {"size": 18, "bold": True}),
                                   ("144 個數字", {"size": 26, "bold": True, "color": GOLD}),
                                   ("＝ 這次實驗的完整描述", {"size": 13})])
arrow(s, 7.6, 3.7, 0.4, 0.4)
for i, (n, w) in enumerate([("256", 2.3), ("128", 1.8), ("64", 1.4)]):
    y = 2.0 + i * 1.0
    box(s, 8.2 + (2.3 - w) / 2, y, w, 0.8, BLUE, f"隱藏層 {n}", 15, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    if i < 2:
        arrow(s, 9.2, y + 0.82, 0.3, 0.17, GRAY, MSO_SHAPE.DOWN_ARROW)
arrow(s, 9.2, 4.99, 0.3, 0.17, GRAY, MSO_SHAPE.DOWN_ARROW)
box(s, 8.2, 5.2, 2.3, 0.85, RED, "預測 LN_IC50", 17, bold=True, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
box(s, 10.75, 2.0, 2.05, 4.05, LBLUE,
    [("訓練設定", {"size": 16, "bold": True, "color": RED}),
     ("AdamW 優化器", {"size": 14, "color": INK}),
     ("Dropout 0.3\n（隨機關掉神經元防死背）", {"size": 14, "color": INK}),
     ("早停：連 12 次沒進步就停", {"size": 14, "color": INK}),
     ("122,166 個參數", {"size": 14, "color": INK, "bold": True})],
    align=PP_ALIGN.LEFT)
takeaway(s, "輸入全是「類別」，網路自己學會把它們變成有意義的數字", y=6.4)

# ---------- 10. baselines ----------
s = new_slide("對手是誰？——四種「傳統」方法當比較基準",
              "所有模型同一份切分、同一把尺。")
rows = [("平均值預測", "永遠猜 2.8", "笨方法，及格線", GRAY),
        ("Ridge 線性模型", "藥的基本分 ＋ 細胞的基本分", "只能「相加」，看不到搭配", BLUE),
        ("隨機森林", "很多棵決策樹投票", "經典、穩定", BLUE),
        ("梯度提升樹 HistGB", "一棵棵樹接力修正錯誤", "表格資料常勝軍", BLUE)]
for i, (n, how, note, col) in enumerate(rows):
    y = 1.5 + i * 1.0
    box(s, 0.55, y, 3.4, 0.85, col, n, 20, bold=True)
    box(s, 4.1, y, 4.6, 0.85, LBLUE, how, 18, INK)
    box(s, 8.85, y, 3.9, 0.85, LBLUE, note, 17, INK)
box(s, 0.55, 5.5, 12.2, 0.85, WHITE,
    "關鍵觀察：只會「相加」的 Ridge 已經幾乎追平梯度提升樹 → 大部分資訊是「加總」，剩下的進步空間在「搭配」",
    16, NAVY, True, line=BLUE)
takeaway(s, "「這種藥對這類細胞特別有效」＝ 藥 × 細胞的交互作用，正是神經網路的強項")

# ---------- 11. results ----------
s = new_slide("成績單①（隨機補格子）：神經網路誤差最小",
              "RMSE=平均預測誤差，單位與 LN_IC50 相同。")
pic(s, "10_model_comparison_random.png", 0.4, 1.3, 7.4, 4.95)
box(s, 8.1, 1.45, 4.7, 1.45, BLUE, [("0.88", {"size": 44, "bold": True, "color": GOLD}),
                                    ("神經網路的平均誤差（RMSE）", {"size": 16})])
box(s, 8.1, 3.05, 4.7, 1.45, RED, [("−23%", {"size": 44, "bold": True, "color": GOLD}),
                                   ("比最好的傳統方法再少 23% 誤差", {"size": 16})])
box(s, 8.1, 4.65, 4.7, 1.45, NAVY, [("−68%", {"size": 44, "bold": True, "color": GOLD}),
                                    ("比「永遠猜平均」少 68% 誤差", {"size": 16})])
takeaway(s, "R² = 0.90：解釋了約 90% 的藥效變化（傳統最佳 0.83）——但這只是最簡單的考法", y=6.4)

# ---------- 12. pred vs actual ----------
s = new_slide("預測準不準？——點越貼近虛線越準",
              "測試集 36,306 筆；Pearson r = 0.948。")
pic(s, "08_pred_vs_actual_random.png", 0.4, 1.25, 6.2, 5.1)
box(s, 6.9, 1.45, 5.9, 1.35, LBLUE,
    [("怎麼看這張圖", {"size": 20, "bold": True, "color": RED}),
     ("橫軸＝真實藥效，縱軸＝模型猜的。猜得完美，點會全落在虛線上。",
      {"size": 17, "color": INK})], align=PP_ALIGN.LEFT)
box(s, 6.9, 3.0, 5.9, 1.35, LBLUE,
    [("結果", {"size": 20, "bold": True, "color": GREEN}),
     ("點雲沿著虛線排開，相關係數 0.948，整個範圍都跟得上。", {"size": 17, "color": INK})],
    align=PP_ALIGN.LEFT)
box(s, 6.9, 4.55, 5.9, 1.55, LBLUE,
    [("仔細看會發現", {"size": 20, "bold": True, "color": ORANGE}),
     ("兩端（最有效、最抗藥）的點，會略往中間縮，這是模型的弱點（見「限制」頁）。",
      {"size": 17, "color": INK})], align=PP_ALIGN.LEFT)
takeaway(s, "整體預測相當貼近真實實驗結果")

# ---------- 13. training ----------
s = new_slide("學習過程（隨機補格子）：沒有死背，越學越穩",
              "驗證誤差低於訓練誤差是因為 Dropout 與 weight decay；第 106 輪的模型被保存。")
pic(s, "07_training_curve_random.png", 0.4, 1.3, 7.6, 5.05)
box(s, 8.3, 1.45, 4.5, 1.5, LBLUE,
    [("橘線＝平常練習，藍線＝模擬考", {"size": 18, "bold": True, "color": NAVY}),
     ("兩條線一起往下降，最後幾乎重合", {"size": 16, "color": INK})], align=PP_ALIGN.LEFT)
box(s, 8.3, 3.15, 4.5, 1.5, LBLUE,
    [("沒有「過度擬合」", {"size": 18, "bold": True, "color": GREEN}),
     ("模擬考沒有變差，代表不是死背題目", {"size": 16, "color": INK})], align=PP_ALIGN.LEFT)
box(s, 8.3, 4.85, 4.5, 1.4, LBLUE,
    [("共訓練 118 輪", {"size": 18, "bold": True, "color": BLUE}),
     ("一般電腦（CPU）約 7.5 分鐘", {"size": 16, "color": INK})], align=PP_ALIGN.LEFT)
takeaway(s, "訓練穩定；甚至還有一點「練不夠」的空間")

# ---------- gap ----------
s = new_slide("成績單②：換考法，神經網路的優勢就消失了",
              "用 R² 比較，因為三種切分的測試集不同，原始 RMSE 無法跨切分比較（平均值基準分別為 2.77 / 2.75 / 2.43）。")
pic(s, "13_generalisation_gap.png", 0.4, 1.3, 7.6, 5.0)
box(s, 8.2, 1.4, 4.6, 1.55, GREEN,
    [("① 隨機補格子", {"size": 19, "bold": True}),
     ("神經網路 R² 0.90，最強", {"size": 16})])
box(s, 8.2, 3.1, 4.6, 1.55, ORANGE,
    [("② 沒見過的細胞株", {"size": 19, "bold": True}),
     ("神經網路 0.77 ≈ 隨機森林 0.77\n實務上打平", {"size": 16})])
box(s, 8.2, 4.8, 4.6, 1.55, RED,
    [("③ 沒見過的藥物", {"size": 19, "bold": True}),
     ("神經網路 −0.15（比猜平均還差）\n只有 HistGB 勉強為正（0.08）", {"size": 16})])
takeaway(s, "那 23% 的勝利，只在最簡單的「隨機補格子」成立", y=6.45)

# ---------- unseen drug ----------
s = new_slide("最難的一關：沒見過的新藥，模型就「不會了」",
              "RandomForest 把 UNK 的整數碼當一般數值切分，外推失控，R² = −5.3。")
pic(s, "07_training_curve_drug.png", 0.4, 1.3, 6.9, 4.95)
box(s, 7.5, 1.4, 5.3, 1.6, LBLUE,
    [("訓練曲線說明了一切", {"size": 19, "bold": True, "color": RED}),
     ("橘線（練習）一直降，藍線（考試）卡住不動，差距 1.56 → 典型的「死記硬背」", {"size": 16, "color": INK})],
    align=PP_ALIGN.LEFT)
box(s, 7.5, 3.15, 5.3, 1.5, LBLUE,
    [("為什麼學不會？", {"size": 19, "bold": True, "color": RED}),
     ("新藥在 embedding 表裡沒有自己的那一列；而且資料沒有分子結構，只有「24 選 1」的通路標籤，不夠描述一個全新的化合物。", {"size": 15, "color": INK})],
    align=PP_ALIGN.LEFT)
box(s, 7.5, 4.8, 5.3, 1.45, LBLUE,
    [("隨機森林崩得最慘", {"size": 19, "bold": True, "color": ORANGE}),
     ("新藥被編成同一個「未知」數字，森林卻把它當普通數值切分，亂外推（R² −5.3）", {"size": 15, "color": INK})],
    align=PP_ALIGN.LEFT)
takeaway(s, "只有「身分 + 標籤」，不足以預測從沒見過的藥", y=6.45)

# ---------- embedding biology ----------
s = new_slide("Embedding 有學到生物學嗎？——藥物有，細胞株沒有",
              "k-NN 純度：在 32 維空間中，每個點的 10 個最近鄰裡有多少比例帶相同標籤，再和隨機期望值相比。")
pic(s, "11_tsne_drug_random.png", 0.35, 1.3, 7.9, 4.15)
text(s, 0.4, 5.5, 7.8, 0.8, "藍點＝同一作用機制的藥；若它們聚在一起，代表模型自己學到了「機制相同的藥作用類似」",
     15, GRAY)
box(s, 8.5, 1.4, 4.3, 1.7, GREEN,
    [("藥物：3.1 倍", {"size": 26, "bold": True, "color": GOLD}),
     ("同機制的藥互為鄰居的機率是隨機的 3.1 倍 ✔", {"size": 15})])
box(s, 8.5, 3.25, 4.3, 1.7, GRAY,
    [("細胞株：只有 1.5 倍", {"size": 26, "bold": True, "color": GOLD}),
     ("沒有學到「來自哪個器官」", {"size": 15})])
box(s, 8.5, 5.1, 4.3, 1.2, LBLUE,
    [("藥效是個別細胞株的性質，兩個肺癌細胞的反應可以完全不同", {"size": 14, "color": NAVY, "bold": True})])
takeaway(s, "模型沒看過分子結構，卻自己把「機制相同的藥」放在一起", y=6.45)

# ---------- 14. limits ----------
s = new_slide("誠實面對：這個模型的限制",
              "對應 README.zh-TW 的「限制」。")
items = [("頭條數字無法泛化", "23% 的勝利只在隨機切分成立；新細胞株只是打平，新藥則沒有任何模型勝過平均值。"),
         ("沒有真正的基因數據", "資料只說「有沒有基因檢測」，沒有數值。模型靠身分與標籤，不是基因本身。"),
         ("極端值被「拉向平均」", "最有效、最抗藥的案例預測偏保守，而它們正是臨床上最想知道的。"),
         ("單次執行、單一隨機種子", "所有數字來自 seed 42 一次訓練；細胞株切分上 1.322 對 1.317 應視為平手。"),
         ("癌別標籤不完整", "「未分類」佔最多（4.6 萬筆，約為第二名 3 倍），不利於分析各癌別。")]
for i, (h, d) in enumerate(items):
    y = 1.35 + i * 1.02
    box(s, 0.55, y, 0.8, 0.88, RED, str(i + 1), 26, bold=True, shape=MSO_SHAPE.OVAL)
    box(s, 1.55, y, 11.2, 0.88, LBLUE,
        [(h, {"size": 19, "bold": True, "color": NAVY, "after": 1}), (d, {"size": 15, "color": INK})],
        align=PP_ALIGN.LEFT)
takeaway(s, "這是「補完實驗表格」的工具，還不能直接替新病人或新藥做判斷", y=6.55)

# ---------- 15. conclusion ----------
s = new_slide("結論與下一步")
text(s, 0.55, 1.3, 6, 0.5, "我們學到了", 26, BLUE, True)
for i, t_ in enumerate(["補實驗空格：神經網路 R² 0.90，比傳統方法誤差少 23%",
                        "但遇到新細胞株只是打平，遇到新藥完全失效",
                        "藥物 embedding 自己學到作用機制（3.1×）；細胞株沒有（1.5×）",
                        "避開 AUC 洩漏、三種考法都測，結論才誠實"]):
    box(s, 0.55, 1.9 + i * 1.05, 0.6, 0.6, BLUE, "✔", 20, bold=True, shape=MSO_SHAPE.OVAL)
    text(s, 1.3, 1.85 + i * 1.05, 5.6, 0.95, t_, 18, INK, anchor=MSO_ANCHOR.MIDDLE)
text(s, 7.2, 1.3, 6, 0.5, "未來可以做", 26, RED, True)
for i, t_ in enumerate(["加入完整基因表現矩陣，改善新細胞株的預測",
                        "替藥物加入分子指紋（ECFP），改善新藥的預測",
                        "多個隨機種子重跑，報告平均值 ± 標準差",
                        "加重極端值的損失，或用 AUC 當輔助任務"]):
    box(s, 7.2, 1.9 + i * 1.05, 0.6, 0.6, RED, str(i + 1), 20, bold=True, shape=MSO_SHAPE.OVAL)
    text(s, 7.95, 1.85 + i * 1.05, 4.9, 0.95, t_, 18, INK, anchor=MSO_ANCHOR.MIDDLE)
takeaway(s, "一句話：能幫忙補實驗表格的空格，但還不能預測全新藥物或全新病患", y=6.4)

# ---------- 16. Q&A ----------
s = prs.slides.add_slide(BLANK); page[0] += 1
rect(s, 0, 2.4, 13.333, 2.3, NAVY)
rect(s, 0, 4.7, 13.333, 0.2, RED)
rect(s, 0, 4.9, 13.333, 0.2, BLUE)
text(s, 0.8, 2.5, 11.7, 1.4, "Q & A", 54, GOLD, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
text(s, 0.8, 3.7, 11.7, 0.8, "謝謝大家！", 28, WHITE, False, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)

prs.save(OUT)
print("saved", OUT)
