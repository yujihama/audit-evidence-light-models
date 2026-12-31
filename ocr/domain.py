"""分野ごとの決めごと(プロファイル)を、モデルや本体のコードから切り離して持つ。
  決めごと = 読んだ後の直しの規則、行を探すときの画像の大きさ、要確認・押印の基準の数値、日付・金額・会社名の書き方、苦手の目安の基準。
  profiles/NAME.json に書く。"base" を書くと、その設定に差分だけを重ねる。
    audit   : 内部監査の証跡ページ向け(既定)。2026-12-05 から、読んだ後の直しの規則と、照合の決めごと(和暦・税込の倍率・会社の種類の語)は使わない(管理簿 7-26 節)
    audit_prev : ひとつ前の audit(読んだ後の直し 2 つ + 照合の決めごと)。比べるとき・戻すとき用
    general : 証跡以外の日本語の業務文書向け(統合報告書での実測で選んだ値。管理簿 7-17 節、7-25 節)。行検出と読み手のモデル・検出の倍率も、このプロファイルが決める。読んだ後の直しと、照合の決めごとの上書きは持たない(照合は audit と同じ = 使わない)
    general_prev : ひとつ前の general(今までのモデルで 2 回検出 + 読んだ後の直し 4 つ + 広げた照合の決めごと)。比べるとき・戻すとき用
    commercial : 100% 商用利用しやすい来歴のみで学習し直したモデル一式(d4_clean、g3f_clean、g1_clean、h1_clean、c2_clean、v4_clean、s3_clean + s3_clean_s1)。既定の規則なし(管理簿 7-30 節)

  import domain
  p = domain.load("general")            # 名前、JSON ファイルのパス、dict のどれでも。None なら環境変数 OCR_PROFILE、無ければ audit
  ocr = OcrPlus(..., profile=p)          # checks.OcrPlus / SealPlus は profile= で受け取る
  domain.use_match(p)                    # 関連判定(rel/relcore.py、qsplit.py)の書き方の決めごとを切り替える

usage(単体): python domain.py [NAME]   → 中身を表示する"""
import copy, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); DIR = os.path.join(HERE, "profiles")


def _merge(a, b):
    """a に b を重ねる(dict の中は項目ごと。それ以外は b で置き換え)。"""
    out = copy.deepcopy(a)
    for k, v in b.items(): out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def _read(name):
    path = name if os.path.exists(name) else os.path.join(DIR, name + ".json")
    if not os.path.exists(path): raise FileNotFoundError(f"プロファイル {name!r} がありません(あるもの: {names()})")
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def names(): return sorted(os.path.splitext(f)[0] for f in os.listdir(DIR) if f.endswith(".json"))


def load(p=None):
    """→ 決めごとの dict(すべての項目が入った形)。p = 名前 / JSON のパス / dict(audit との差分)/ None。"""
    if isinstance(p, dict) and p.get("_full"): return p
    d = p if isinstance(p, dict) else _read(p or os.environ.get("OCR_PROFILE") or "audit"); chain = [d]
    while chain[0].get("base"): chain.insert(0, _read(chain[0]["base"]))
    if chain[0].get("name") != "audit": chain.insert(0, _read("audit"))   # 書いていない項目は audit の値
    out = {}
    for c in chain: out = _merge(out, c)
    # OCR_FULL_INT8=1: commercial の主認識・補完認識を全段 INT8 版(read.models.main_int8 / second_int8)に切り替える(既定は切り替えない)。
    m = out.get("read", {}).get("models") or {}
    if os.environ.get("OCR_FULL_INT8") == "1" and out.get("name") == "commercial":
        if isinstance(m.get("main_int8"), str): m["main"] = m["main_int8"]
        if isinstance(m.get("second_int8"), str): m["second"] = m["second_int8"]
    out.pop("base", None); out["_full"] = True; return out


def without_models(p=None, all=False):
    """読み手をプロファイルで決めない形にした決めごと(read.models を空にする → main・hard・second・ver がすべて外れる)。軽い読み手など、呼び出し側が渡した読み手を使いたいときに OcrPlus(profile=…) へ渡す。all=True なら detect.model・check.model・seal.models も外す。"""
    out = copy.deepcopy(load(p)); out["read"]["models"] = {}
    if all:
        if isinstance(out.get("detect"), dict): out["detect"]["model"] = None
        if isinstance(out.get("check"), dict): out["check"]["model"] = None
        if isinstance(out.get("seal"), dict): out["seal"]["models"] = None
    return out


def use_match(p=None):
    """関連判定の「書き方の決めごと」(和暦、税込の倍率、会社の種類の語)を切り替える。→ 決めごとの dict"""
    p = load(p); sys.path.insert(0, os.path.join(HERE, "..", "rel"))
    import relcore; relcore.set_conventions(p["match"]); return p


if __name__ == "__main__":
    p = load(sys.argv[1] if len(sys.argv) > 1 else None); print("あるもの:", names()); print(json.dumps({k: v for k, v in p.items() if k not in ("_full", "項目の意味")}, ensure_ascii=False, indent=1))
