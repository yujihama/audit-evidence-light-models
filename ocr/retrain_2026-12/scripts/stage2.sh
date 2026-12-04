#!/bin/bash
# 文の検査 → ページを描く → 画像編集(FLUX.2 klein)。できた分は飛ばすので、切れたら同じコマンドで再開できる。
cd /content/w/ocr
[ -s /content/data/sent.txt ] || python law_filter.py /content/law/gen /content/law/law_all.txt models/g3f/chars.txt /content/data/sent.txt > /content/law/filter.log 2>&1
[ -s /content/law/src/p0399.json ] || python law_pages.py /content/data/sent.txt /content/law/src 400 > /content/law/pages.log 2>&1
python law_edit.py /content/law/src /content/law/edit > /content/law/edit.log 2>&1
