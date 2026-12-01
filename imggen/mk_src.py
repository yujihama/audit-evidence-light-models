"""画像編集の試験に使う元のページ(字を正確に描いた帳票)を作る。 usage: python mk_src.py OUT.png"""
import sys
from PIL import Image, ImageDraw, ImageFont
ITEMS = [("番号", "N9333"), ("日付", "2024.09.08"), ("取引先", "橋沢北通商"), ("担当者", "木村 太誠"), ("承認者", "清水 織康"), ("合計金額", "¥587,500"), ("数量", "832"), ("部署", "情報システム課"), ("品名", "ベアリング"), ("備考", "要対応")]
W, H = 960, 1344; im = Image.new("L", (W, H), 255); d = ImageDraw.Draw(im); f = ImageFont.truetype("C:/Windows/Fonts/BIZ-UDGothicR.ttc", 34); ft = ImageFont.truetype("C:/Windows/Fonts/BIZ-UDGothicB.ttc", 54)
d.text((W // 2, 130), "支払依頼書", font=ft, fill=0, anchor="mm"); y0 = 230; rh = 92
for i, (k, v) in enumerate(ITEMS):
    y = y0 + i * rh; d.rectangle([90, y, W - 90, y + rh], outline=0, width=2); d.line([340, y, 340, y + rh], fill=0, width=2); d.text((115, y + rh // 2), k, font=f, fill=0, anchor="lm"); d.text((370, y + rh // 2), v, font=f, fill=0, anchor="lm")
im.save(sys.argv[1])
