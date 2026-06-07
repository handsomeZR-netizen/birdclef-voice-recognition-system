from __future__ import annotations

import math
import shutil
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont


ROOT = Path(__file__).resolve().parents[1]
PPT_DIR = ROOT / "report" / "答辩ppt"
FIG_DIR = ROOT / "report" / "jcip_course_report" / "figures"
ASSET_DIR = ROOT / "report" / "jcip_course_report" / "assets"

W, H = 1672, 941
FOOTER_H = 58

FONT_REG = "C:/Windows/Fonts/msyh.ttc"
FONT_BOLD = "C:/Windows/Fonts/msyhbd.ttc"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)


F_TITLE = font(54, True)
F_SUB = font(28, True)
F_H2 = font(27, True)
F_H3 = font(23, True)
F_BODY = font(21)
F_BODY_B = font(21, True)
F_SMALL = font(18)
F_FOOT = font(18, True)


COL = {
    "navy": (12, 58, 128),
    "blue": (31, 92, 190),
    "teal": (0, 142, 148),
    "green": (0, 142, 102),
    "cyan": (0, 177, 197),
    "violet": (97, 76, 196),
    "orange": (230, 139, 48),
    "red": (208, 72, 72),
    "ink": (35, 55, 88),
    "muted": (88, 113, 148),
    "line": (198, 223, 237),
    "card": (250, 254, 255),
    "footer": (8, 56, 126),
}


def rounded(draw: ImageDraw.ImageDraw, box, radius=22, fill=(255, 255, 255), outline=None, width=2, shadow=True):
    x1, y1, x2, y2 = box
    if shadow:
        sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh)
        sd.rounded_rectangle((x1 + 5, y1 + 7, x2 + 5, y2 + 7), radius, fill=(0, 70, 120, 28))
        sh = sh.filter(ImageFilter.GaussianBlur(8))
        base.alpha_composite(sh)
    draw.rounded_rectangle(box, radius, fill=fill, outline=outline or COL["line"], width=width)


def text(draw: ImageDraw.ImageDraw, xy, s: str, fnt, fill=COL["ink"], anchor=None):
    draw.text(xy, s, font=fnt, fill=fill, anchor=anchor)


def wrap(draw: ImageDraw.ImageDraw, s: str, fnt, max_w: int):
    lines = []
    cur = ""
    for ch in s:
        cand = cur + ch
        if draw.textlength(cand, font=fnt) <= max_w:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = ch
    if cur:
        lines.append(cur)
    return lines


def bullets(draw: ImageDraw.ImageDraw, items, x, y, max_w, color=COL["ink"], leading=34, bullet_color=COL["teal"], fnt=F_BODY):
    cy = y
    for item in items:
        draw.ellipse((x, cy + 8, x + 10, cy + 18), fill=bullet_color)
        lines = wrap(draw, item, fnt, max_w - 24)
        for j, line in enumerate(lines):
            text(draw, (x + 24, cy + j * leading), line, fnt, color)
        cy += max(1, len(lines)) * leading + 8
    return cy


def fit_paste(canvas: Image.Image, path: Path, box, bg=(255, 255, 255)):
    img = Image.open(path).convert("RGBA")
    x1, y1, x2, y2 = map(int, box)
    bw, bh = x2 - x1, y2 - y1
    img.thumbnail((bw, bh), Image.Resampling.LANCZOS)
    plate = Image.new("RGBA", (bw, bh), bg + (255,))
    px = (bw - img.width) // 2
    py = (bh - img.height) // 2
    plate.alpha_composite(img, (px, py))
    canvas.alpha_composite(plate, (x1, y1))


def background(title: str, subtitle: str, page: int) -> Image.Image:
    global base
    base = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    pix = base.load()
    for y in range(H):
        t = y / H
        r = int(245 * (1 - t) + 219 * t)
        g = int(251 * (1 - t) + 241 * t)
        b = int(255 * (1 - t) + 248 * t)
        for x in range(W):
            pix[x, y] = (r, g, b, 255)
    d = ImageDraw.Draw(base)

    # Soft mountain bands and wave decoration.
    d.polygon([(0, 745), (180, 690), (360, 735), (560, 668), (785, 742), (1040, 664), (1330, 720), (1672, 655), (1672, H), (0, H)],
              fill=(210, 232, 244, 135))
    d.polygon([(0, 795), (255, 740), (540, 798), (790, 725), (1040, 805), (1260, 725), (1672, 760), (1672, H), (0, H)],
              fill=(187, 222, 239, 155))
    for r in (260, 420, 610):
        d.arc((W - r - 130, 20, W + r - 130, 20 + 2 * r), 195, 350, fill=(190, 221, 238, 95), width=3)
    pts = []
    for i in range(280):
        x = 1110 + i * 1.35
        y = 92 + 18 * math.sin(i / 11) + 7 * math.sin(i / 3.5)
        pts.append((x, y))
    d.line(pts, fill=(0, 163, 190, 185), width=4)
    d.line([(55, 148), (290, 148)], fill=COL["teal"], width=4)
    d.ellipse((55, 143, 66, 154), fill=COL["teal"])

    logo = ASSET_DIR / "njnu_logo.png"
    if logo.exists():
        lg = Image.open(logo).convert("RGBA")
        lg.thumbnail((112, 112), Image.Resampling.LANCZOS)
        base.alpha_composite(lg, (W - 165, 44))

    text(d, (55, 58), title, F_TITLE, COL["navy"])
    text(d, (57, 122), subtitle, F_SUB, COL["teal"])
    draw_footer(base, page)
    return base


def draw_footer(img: Image.Image, page: int):
    d = ImageDraw.Draw(img)
    y = H - FOOTER_H
    d.rectangle((0, y, W, H), fill=COL["footer"])
    tabs = [("课程答辩汇报", 58), ("实验设计", 360), ("消融实验", 560), ("性能对比", 760), ("结论与思考", 960)]
    for label, x in tabs:
        d.ellipse((x, y + 18, x + 21, y + 39), outline=(210, 236, 255), width=2)
        text(d, (x + 34, y + 17), label, F_SMALL, (226, 243, 255))
    text(d, (W - 88, y + 15), f"{page:02d}/25", F_FOOT, (255, 255, 255))


def add_card_header(d, box, label, color=COL["blue"]):
    x1, y1, x2, _ = box
    d.rounded_rectangle((x1 + 18, y1 + 16, x1 + 54, y1 + 52), 18, fill=color)
    text(d, (x1 + 31, y1 + 19), "●", F_SMALL, (255, 255, 255))
    text(d, (x1 + 66, y1 + 18), label, F_H3, COL["navy"])


def metric_card(d, box, title, value, caption, color):
    rounded(d, box, 18, fill=(255, 255, 255), outline=(199, 226, 238))
    x1, y1, x2, y2 = box
    text(d, (x1 + 24, y1 + 20), title, F_H3, COL["navy"])
    text(d, (x1 + 24, y1 + 68), value, font(42, True), color)
    text(d, (x1 + 24, y1 + 124), caption, F_SMALL, COL["muted"])


def slide_17(path: Path):
    img = background("性能优化与 SpecAugment 反向结果", "不是所有增强都会变好：CRNN 有效，强掩蔽在小样本下失效", 17)
    d = ImageDraw.Draw(img)

    metric_card(d, (55, 190, 360, 355), "CRNN 相比 CNN", "AUC +0.0201", "加入时间建模，排序指标提升", COL["green"])
    metric_card(d, (55, 378, 360, 543), "CRNN 相比 CNN", "mAP +0.1026", "更适合 5 秒声音事件", COL["teal"])
    metric_card(d, (55, 566, 360, 731), "训练时间", "减少约 325 s", "模型更轻，推理链路更短", COL["blue"])

    rounded(d, (395, 190, 1056, 535), 24, fill=COL["card"], outline=(185, 219, 236))
    add_card_header(d, (395, 190, 1056, 535), "A  CRNN 与 SpecAugment 指标对比", COL["blue"])
    fit_paste(img, FIG_DIR / "crnn_vs_specaug.png", (425, 250, 1025, 512))

    rounded(d, (395, 565, 1056, 810), 24, fill=COL["card"], outline=(185, 219, 236))
    add_card_header(d, (395, 565, 1056, 810), "B  SpecAugment 训练曲线", COL["violet"])
    fit_paste(img, FIG_DIR / "specaug_training_curves.png", (425, 624, 1025, 790))

    rounded(d, (1090, 190, 1608, 538), 24, fill=(255, 255, 255), outline=(185, 219, 236))
    add_card_header(d, (1090, 190, 1608, 538), "增强设置", COL["orange"])
    bullets(d, [
        "频率掩蔽 2 段：遮挡部分关键频带。",
        "时间掩蔽 2 段：可能遮住短促鸣叫。",
        "CRNN mAP 从 0.5053 降到 0.3176。",
        "结论只针对当前配置，不否定频谱增强方法本身。"
    ], 1124, 268, 438, fnt=F_BODY)

    rounded(d, (1090, 570, 1608, 810), 24, fill=(246, 253, 255), outline=(185, 219, 236))
    add_card_header(d, (1090, 570, 1608, 810), "答辩解释", COL["teal"])
    bullets(d, [
        "优化不等于堆方法，而是要看验证指标。",
        "小样本长尾任务更怕破坏局部谱形。",
        "后续可尝试更轻掩蔽、时间平移、噪声和混合增强。"
    ], 1124, 648, 438, bullet_color=COL["green"], fnt=F_BODY)

    rounded(d, (55, 830, 1608, 872), 16, fill=(237, 250, 252), outline=(160, 220, 225), shadow=False)
    text(d, (86, 838), "结论：CRNN 是有效优化；当前 2 段频率 + 2 段时间掩蔽强度过高，反而降低小样本声景识别表现。", F_BODY_B, COL["navy"])
    img.convert("RGB").save(path, quality=95)


def slide_21(path: Path):
    img = background("语音识别流程可视化", "把预处理、时频变换、Mel 滤波、MFCC 和动态差分做成可观察链路", 21)
    d = ImageDraw.Draw(img)

    steps = ["原始波形", "预加重", "STFT", "Mel 滤波", "MFCC", "Δ / ΔΔ", "音色与节奏"]
    x0, y0, sw, gap = 70, 180, 190, 22
    for i, s in enumerate(steps):
        x = x0 + i * (sw + gap)
        rounded(d, (x, y0, x + sw, y0 + 86), 18, fill=(255, 255, 255), outline=(184, 219, 236))
        d.ellipse((x + 18, y0 + 24, x + 54, y0 + 60), fill=COL["teal"] if i < 4 else COL["blue"])
        text(d, (x + 72, y0 + 27), s, F_H3, COL["navy"])
        if i < len(steps) - 1:
            ax = x + sw + 4
            d.line((ax, y0 + 43, ax + gap - 8, y0 + 43), fill=COL["blue"], width=4)
            d.polygon([(ax + gap - 8, y0 + 34), (ax + gap + 4, y0 + 43), (ax + gap - 8, y0 + 52)], fill=COL["blue"])

    cards = [
        ("A  预加重前后波形", FIG_DIR / "browser_api" / "api_preemphasis.png", (55, 305, 815, 535)),
        ("B  STFT 与 Mel 滤波器组", FIG_DIR / "browser_api" / "api_stft_mel.png", (855, 305, 1608, 535)),
        ("C  MFCC 及一、二阶差分", FIG_DIR / "browser_api" / "api_mfcc_delta.png", (55, 570, 815, 810)),
        ("D  音色与节奏特征", FIG_DIR / "browser_api" / "api_timbre_rhythm.png", (855, 570, 1608, 810)),
    ]
    colors = [COL["teal"], COL["blue"], COL["violet"], COL["green"]]
    for idx, (label, fig, box) in enumerate(cards):
        rounded(d, box, 24, fill=COL["card"], outline=(185, 219, 236))
        add_card_header(d, box, label, colors[idx])
        x1, y1, x2, y2 = box
        fit_paste(img, fig, (x1 + 28, y1 + 62, x2 - 28, y2 - 24))

    rounded(d, (55, 830, 1608, 872), 16, fill=(237, 250, 252), outline=(160, 220, 225), shadow=False)
    text(d, (86, 838), "重点：虽然对象是鸟鸣，底层仍是语音识别课程中的短时分析、Mel 频率尺度和 MFCC 表示。", F_BODY_B, COL["navy"])
    img.convert("RGB").save(path, quality=95)


def slide_22(path: Path):
    img = background("现场演示安排", "用 1--2 分钟证明系统能从上传音频走到模型分数与可解释图", 22)
    d = ImageDraw.Draw(img)

    left = (55, 190, 445, 810)
    rounded(d, left, 24, fill=(255, 255, 255), outline=(185, 219, 236))
    add_card_header(d, left, "演示顺序", COL["green"])
    steps = [
        ("01", "启动本地服务", "打开 http://127.0.0.1:7860/"),
        ("02", "选择样例音频", "点击验证音频按钮快速载入"),
        ("03", "运行识别", "查看 Top-3、学名、类别和模型分数"),
        ("04", "切换特征页", "解释波形、log-Mel、MFCC、基音与 RMS"),
        ("05", "切换流程页", "展示预加重、STFT、Mel、MFCC 链路"),
    ]
    y = 270
    for no, title, desc in steps:
        d.rounded_rectangle((86, y, 139, y + 44), 22, fill=COL["blue"])
        text(d, (112, y + 8), no, F_SMALL, (255, 255, 255), anchor="ma")
        text(d, (160, y - 1), title, F_BODY_B, COL["navy"])
        for k, line in enumerate(wrap(d, desc, F_SMALL, 230)):
            text(d, (160, y + 29 + k * 24), line, F_SMALL, COL["muted"])
        y += 100

    main_box = (480, 190, 1608, 700)
    rounded(d, main_box, 24, fill=COL["card"], outline=(185, 219, 236))
    add_card_header(d, main_box, "网页端实操证据：上传、推理、Top-3 与可解释图", COL["blue"])
    fit_paste(img, FIG_DIR / "ui_mockup.png", (510, 258, 1578, 676))

    rounded(d, (480, 730, 1608, 810), 18, fill=(246, 253, 255), outline=(160, 220, 225))
    d.rounded_rectangle((505, 750, 548, 792), 21, fill=COL["teal"])
    text(d, (526, 759), "备", F_BODY_B, (255, 255, 255), anchor="ma")
    text(d, (570, 745), "备选方案：如果现场浏览器或音频环境异常，展示报告中的网页截图、接口返回图和流程页截图。", F_BODY_B, COL["navy"])
    text(d, (570, 778), "演示时重点说明：Top-3 是多标签模型分数，不是三类相加为 1 的互斥概率。", F_SMALL, COL["muted"])
    rounded(d, (55, 830, 1608, 872), 16, fill=(237, 250, 252), outline=(160, 220, 225), shadow=False)
    text(d, (86, 838), "重点：演示不是只看分类分数，而是把上传、推理、Top-3 输出和语音特征可视化完整串起来。", F_BODY_B, COL["navy"])
    img.convert("RGB").save(path, quality=95)


def overlay_footer_on_existing(path: Path, page: int):
    img = Image.open(path).convert("RGBA")
    if img.size != (W, H):
        img = img.resize((W, H), Image.Resampling.LANCZOS)
    draw_footer(img, page)
    img.convert("RGB").save(path, quality=95)


def backup_images(images: list[Path]) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = ROOT / "report" / f"答辩ppt_原始备份_{stamp}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for p in images:
        shutil.copy2(p, backup_dir / p.name)
    return backup_dir


def main():
    images = sorted(PPT_DIR.glob("*.png"), key=lambda p: p.name)
    if len(images) != 25:
        raise RuntimeError(f"Expected 25 page PNGs, found {len(images)}")

    backup_dir = backup_images(images)

    replacements = {
        17: slide_17,
        21: slide_21,
        22: slide_22,
    }
    for page, maker in replacements.items():
        maker(images[page - 1])

    for page, img_path in enumerate(images, start=1):
        overlay_footer_on_existing(img_path, page)

    print(f"Backed up originals to: {backup_dir}")
    print("Replaced pages: 17, 21, 22")
    print("Unified footers: 01/25 -- 25/25")


if __name__ == "__main__":
    main()
