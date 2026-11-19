"""Procedural schematic faces, not photographs or pretrained detector validation data."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from xlerobot_mahjong.layouts import tile_set
from xlerobot_mahjong.scene import ROOT


def main():
    dest = ROOT / "assets/textures/mahjong"
    dest.mkdir(parents=True, exist_ok=True)
    font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if not font_path.exists():
        raise FileNotFoundError(
            "Noto CJK font required to regenerate these checked-in textures"
        )
    font = ImageFont.truetype(str(font_path), 76)
    small = ImageFont.truetype(str(font_path), 20)
    for tile in sorted(set(tile_set())):
        rank = int(tile[0])
        suit = tile[1]
        image = Image.new("RGB", (160, 220), (248, 245, 232))
        d = ImageDraw.Draw(image)
        if suit == "m":
            d.text(
                (80, 60),
                "一二三四五六七八九"[rank - 1],
                font=font,
                anchor="mm",
                fill=(35, 35, 35),
            )
            d.text((80, 148), "萬", font=font, anchor="mm", fill=(175, 35, 30))
        elif suit in "ps":
            coordinates = {
                1: [(80, 105)],
                2: [(80, 55), (80, 155)],
                3: [(40, 45), (80, 105), (120, 165)],
                4: [(45, 55), (115, 55), (45, 155), (115, 155)],
                5: [(45, 50), (115, 50), (80, 105), (45, 160), (115, 160)],
                6: [(50, y) for y in [50, 105, 160]]
                + [(110, y) for y in [50, 105, 160]],
                7: [(80, 30)] + [(x, y) for x in [45, 115] for y in [80, 130, 180]],
                8: [(x, y) for x in [45, 115] for y in [40, 85, 130, 175]],
                9: [(x, y) for x in [35, 80, 125] for y in [50, 105, 160]],
            }[rank]
            for i, (x, y) in enumerate(coordinates):
                color = (
                    (30, 110, 65)
                    if suit == "s"
                    else [(30, 65, 120), (160, 35, 30), (30, 110, 65)][i % 3]
                )
                if suit == "p":
                    d.ellipse((x - 14, y - 14, x + 14, y + 14), outline=color, width=5)
                else:
                    d.line((x, y - 15, x, y + 15), fill=color, width=7)
                    d.line((x - 7, y, x + 7, y), fill=color, width=3)
        elif suit == "z":
            glyph = ["東", "南", "西", "北", "白", "發", "中"][rank - 1]
            color = (
                (160, 35, 30)
                if rank == 7
                else (30, 110, 65)
                if rank == 6
                else (35, 35, 35)
            )
            if rank == 5:
                d.rectangle((30, 35, 130, 180), outline=(35, 65, 120), width=7)
            else:
                d.text((80, 110), glyph, font=font, anchor="mm", fill=color)
        else:
            d.text(
                (80, 110),
                "春夏秋冬梅蘭菊竹"[rank - 1],
                font=font,
                anchor="mm",
                fill=(155, 65, 115),
            )
        d.text((80, 205), tile, font=small, anchor="mm", fill=(55, 55, 55))
        image.save(dest / (tile + ".png"))
    print("Generated", len(set(tile_set())), "schematic tile faces")


if __name__ == "__main__":
    main()
