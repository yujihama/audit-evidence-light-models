"""採点結果から、対応しなかった表の一覧を出す。usage: python tab_unm.py NAME(tablegt/NAME_dev.json と _test.json を読む)"""
import json, sys
for part in ("dev", "test"):
    R = json.load(open(f"tablegt/{sys.argv[1]}_{part}.json", encoding="utf-8")); U = R["unm"]; print(part, {k: v for k, v in R["stats"].items() if "罫線" in k or "モデル" in k})
    print("  モデルだけ・対応(ページ, 行, 列, 点数)", [(u[0], u[5], u[6], u[7]) for u in U if u[1] == "対応"])
    print("  モデルだけ・余分", [(u[0], u[5], u[6], u[7]) for u in U if u[1] == "余分" and not u[2]])
    print("  罫線・余分", [(u[0], u[5], u[6], u[7]) for u in U if u[1] == "余分" and u[2]])
    print("  見落とし(ページ, 重なり, 行, 列)", [(u[0], u[3], u[5], u[6]) for u in U if u[1] == "見落とし"])
