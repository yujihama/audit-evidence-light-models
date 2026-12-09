"""100% commercial-clean synthetic text, font, and lineage guard module.

Policy enforced by this module:
- Fonts: ONLY open-licensed Google Fonts via ocr/free_fonts.py (SIL OFL-1.1 / Apache-2.0)
  plus optional SIL OFL-1.1 non-JP script fonts in OTHER_FONT_DIR for c2_clean.
  NEVER Windows/Office system fonts.
- Real data pools: ONLY permissive real pools:
  u_tern (CC0), u_pol (MIT), u_kat (MIT), u_ptinv (Apache-2.0), u_nwpo (Apache-2.0),
  u_cord (CC BY 4.0), u_sroie (CC BY 4.0), u_cuad (CC BY 4.0), u_invjp (CC BY 4.0),
  u_dln (CDLA-Permissive-1.0).
  FORBIDDEN: u_ir, u_rvl, u_jdoc, wordfreq/wordfreq.json, imggen/src, imggen/editj,
  Wikipedia, corporate IR PDFs.
- Synthetic text: 100% code-generated business/audit/IT phrases, katakana/kanji homoglyph
  contexts, and O/0 code patterns (WEB01, MON01, PO2504-0002, CEO, etc.). Zero wordfreq.
"""
import os
import sys
import unicodedata
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FONT_DIR = os.path.abspath(os.path.join(HERE, "..", "data", "fonts_free"))
DEFAULT_OTHER_FONT_DIR = os.path.abspath(os.path.join(HERE, "..", "data", "fonts_other"))

if not os.environ.get("FONT_DIR"):
    if os.path.isdir(DEFAULT_FONT_DIR):
        os.environ["FONT_DIR"] = DEFAULT_FONT_DIR
    else:
        raise RuntimeError(
            f"FONT_DIR is not set and default {DEFAULT_FONT_DIR} does not exist. "
            "Run: python free_fonts.py get ../data/fonts_free"
        )

os.environ.setdefault("EXCLUDE_POOLS", "u_ir,u_rvl,u_jdoc")

if HERE not in sys.path:
    sys.path.insert(0, HERE)
REL_DIR = os.path.abspath(os.path.join(HERE, "..", "rel"))
if REL_DIR not in sys.path:
    sys.path.insert(0, REL_DIR)

import free_fonts
import ocrsynth as S
import synth_rel as G

ALLOWED_POOLS = (
    "u_tern", "u_pol", "u_kat", "u_ptinv", "u_nwpo",
    "u_cord", "u_sroie", "u_cuad", "u_invjp", "u_dln",
)
FORBIDDEN_POOLS = ("u_ir", "u_rvl", "u_jdoc")
FORBIDDEN_SUBSTRS = ("u_ir", "u_rvl", "u_jdoc", "wordfreq", "windows/fonts", "editj", "imggen/src")

# Verify ocrsynth loaded ONLY FONT_DIR open fonts (never Windows/system fonts)
def verify_clean_lineage():
    font_dir = os.path.abspath(os.environ["FONT_DIR"])
    if S.FD != "":
        raise RuntimeError(f"Unsafe ocrsynth font directory S.FD={S.FD!r}; expected '' with FONT_DIR")
    for path, _ in S.JP_FONTS:
        if not os.path.abspath(path).startswith(font_dir):
            raise RuntimeError(f"Non-FONT_DIR JP font detected: {path}")
    for path in S.LAT_FONTS:
        if not os.path.abspath(path).startswith(font_dir):
            raise RuntimeError(f"Non-FONT_DIR Latin font detected: {path}")
    if S.JA or S.EN:
        raise RuntimeError("wordfreq data detected in ocrsynth; forbidden for commercial-clean lineage")


verify_clean_lineage()


def assert_clean_keys(keys):
    """Raise RuntimeError if any dataset key belongs to a forbidden pool or source."""
    for k in keys:
        s = "/".join(map(str, k)) if isinstance(k, (tuple, list)) else str(k)
        sl = s.lower().replace("\\", "/")
        for bad in FORBIDDEN_SUBSTRS:
            if bad in sl:
                raise RuntimeError(f"Forbidden data source detected in key {k!r}: {bad}")
        pool = k[0] if isinstance(k, (tuple, list)) else s.split("/")[0]
        if pool in FORBIDDEN_POOLS:
            raise RuntimeError(f"Forbidden pool {pool!r} in key {k!r}")
        if pool.startswith("u_") and pool not in ALLOWED_POOLS:
            raise RuntimeError(f"Unapproved pool {pool!r} in key {k!r}")


# Commercial-clean charset: identical deterministic construction to ocrsynth v3 base WITHOUT wordfreq.json
_seen = set(S.KEEP + S.LOWER)
CLEAN_CHARS = (
    S.KEEP
    + S.LOWER
    + "".join(
        c for c in S.PUNCT + list("{}^`" + S.SYM3) + S.KANA + S.KANJI1 + S.NAME_EXTRA
        if not (c in _seen or _seen.add(c))
    )
    + S.OTHER
)

CLEAN_V2_EXTRA = (
    "糀髙﨑麴學體關煕堯瑤鷗楷曖炒傲刹睨揉罠埃瞼餡餃壺〆〇"
    "δεζηθικλνξοπρστυχψωΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΧΨ≤≥∞∴∵‰"
    "憑稟閾①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"
    "捺遡毀瑕疵竄蔽賄捗貼剥罫齟齬忖汎"
)
_seen_v2 = set(CLEAN_CHARS)
CLEAN_V2_CHARS = CLEAN_CHARS[:-1] + "".join(c for c in CLEAN_V2_EXTRA if not (c in _seen_v2 or _seen_v2.add(c))) + S.OTHER

_seen_full = set(S.KEEP)
CLEAN_FULL_CHARS = (
    S.KEEP
    + "".join(
        c for c in S.PUNCT + S.KANA + S.KANJI1 + S.NAME_EXTRA
        if not (c in _seen_full or _seen_full.add(c))
    )
    + S.OTHER
)


def set_clean_charset(mode="clean"):
    """Configure ocrsynth charset without touching wordfreq.json.
    mode='clean':    3,595 chars (uppercase + lowercase + symbols + kana + JIS-1 + NAME_EXTRA + □)
    mode='clean_v2': 3,693 chars (+ circled 1..20 + verified modern JIS-2/name/business symbols)
    mode='full':     3,297 chars (uppercase + symbols + kana + JIS-1 + NAME_EXTRA + □, for g1 diversity)
    mode='digit':    59 chars
    """
    if mode == "clean":
        S.MODE = "v3"
        S.CHARS = CLEAN_CHARS
    elif mode == "clean_v2":
        S.MODE = "v3"
        S.CHARS = CLEAN_V2_CHARS
    elif mode == "full":
        S.MODE = "full"
        S.CHARS = CLEAN_FULL_CHARS
    elif mode == "digit":
        S.MODE = "digit"
        S.CHARS = S.KEEP + S.OTHER
    else:
        raise ValueError(f"Unsupported clean charset mode: {mode!r}")
    S.C2I = {c: i + 1 for i, c in enumerate(S.CHARS)}
    S.KEEPSET = set(S.CHARS) - {S.OTHER}
    return S.CHARS


set_clean_charset("clean")

# Fonts in FONT_DIR where 'O' and '0' are visually close (for contextual disambiguation training)
_O0_CLOSE_NAMES = {
    "DotGothic16-Regular.ttf", "Kosugi-Regular.ttf", "KosugiMaru-Regular.ttf",
    "BIZUDMincho-Regular.ttf", "BIZUDMincho-Bold.ttf", "BIZUDPGothic-Regular.ttf",
    "BIZUDGothic-Regular.ttf", "BIZUDGothic-Bold.ttf", "Cousine-Regular.ttf",
    "MPLUS1Code_wght.ttf", "ZenKakuGothicNew-Regular.ttf", "Arimo_wght.ttf", "Carlito-Regular.ttf",
}
JP_O0_FONTS = [f for f in S.JP_FONTS if os.path.basename(f[0]) in _O0_CLOSE_NAMES] or S.JP_FONTS
LAT_O0_FONTS = [f for f in S.LAT_FONTS if os.path.basename(f) in _O0_CLOSE_NAMES] or S.LAT_FONTS

# Code-generated commercial-clean Japanese vocabulary & contextual templates (zero wordfreq)
KATA_WORDS = [
    "データ", "ユーザー", "サーバー", "システム", "ネットワーク", "データベース", "アプリケーション",
    "メンテナンス", "セキュリティ", "ソフトウェア", "ハードウェア", "ドキュメント", "プロジェクト",
    "アカウント", "パスワード", "インターフェース", "バックアップ", "スケジュール", "チェックリスト",
    "モニタリング", "インシデント", "コンプライアンス", "ガバナンス", "マネジメント", "リスク",
    "コスト", "プロセス", "サービス", "ベアリング", "コーポレート", "メンバー", "レポート",
    "フォーマット", "テーブル", "ファイル", "フォルダ", "テキスト", "コード", "テスト", "ログ",
    "エラー", "リスト", "ラベル", "ボタン", "ページ", "ライン", "チェック", "ルート", "グループ",
    "パターン", "サンプル", "モデル", "メール", "アドレス", "ドメイン", "ライセンス", "クラウド",
    "オンプレミス", "トラフィック", "プロキシ", "ファイアウォール", "ストレージ", "メモリ",
    "スレッド", "バッチ", "ジョブ", "タスク", "ワークフロー", "ダッシュボード", "ターミナル",
    "デバイス", "モジュール", "コンポーネント", "バージョン", "リリース", "アップデート", "インストール",
    "ダウンロード", "アップロード", "インポート", "エクスポート", "マニュアル", "ガイドライン",
    "ポリシー", "ルール", "ステータス", "アラート", "ログオン", "ログイン", "ログアウト", "アクセス",
    "コントローラ", "センサー", "パネル", "モーター", "バルブ", "ポンプ", "ベルト", "リング",
    "シート", "ケース", "ボックス", "カバー", "フレーム", "パイプ", "プレート", "ボルト", "ナット",
    "ビス", "ピン", "シール", "テープ", "フィルム", "ペースト", "オイル", "グリス", "フィルター",
    "ユニット", "キット", "セット", "パーツ", "ツール", "ゲージ", "メーター", "タイマー", "ヒーター",
    "クーラー", "ファン", "ダクト", "ケーブル", "コネクタ", "スイッチ", "リレー", "ブレーカー",
    "トランス", "インバータ", "バッテリー", "チャージャー", "アダプター", "アンテナ", "ルーター",
    "ハブ", "ブリッジ", "ゲートウェイ", "バランス", "エネルギー", "ロボット", "カロリー", "セミナー",
    "トータル", "タイミング", "タイムアウト", "パソコン", "オフィス", "ビジネス", "デジタル",
    "オンライン", "オフライン", "リアルタイム", "オートメーション", "プラットフォーム", "ソリューション",
]

PHRASES_JA = [
    "請求書", "御請求書", "見積書", "御見積書", "納品書", "領収書", "注文書", "発注書", "検収書",
    "契約書", "覚書", "報告書", "申請書", "承認書", "稟議書", "決裁稟議", "証憑", "監査証憑", "原本証憑", "証憑番号", "閾値", "仕様書", "設計書", "手順書",
    "システム監査報告書", "内部監査調書", "業務委託契約書", "秘密保持契約書", "保守運用報告書",
    "請求金額合計", "御見積金額", "小計", "消費税", "合計金額", "税込金額", "税抜金額", "振込手数料",
    "支払期限", "支払条件", "振込先口座", "普通預金", "当座預金", "口座番号", "口座名義",
    "納期確認", "納品場所", "検収完了", "出荷予定日", "発注番号", "注文番号", "見積番号", "請求番号",
    "管理番号", "伝票番号", "顧客番号", "契約番号", "案件番号", "受付番号", "登録番号", "整理番号",
    "対象期間", "適用開始日", "有効期限", "作成日時", "更新日時", "出力日時", "入力日時", "承認日時",
    "入力確認", "出力確認", "データ出力", "データ入力", "入力データ", "出力結果", "一方通行", "同一方向",
    "作業工程", "工場設備", "窓口担当", "担当者", "承認者", "作成者", "確認者", "責任者", "部門長",
    "代表取締役", "取締役", "監査役", "部長", "課長", "係長", "主任", "社長", "本社", "支店", "営業所",
    "データセンター", "サーバ室", "開発環境", "検証環境", "本番環境", "テスト環境", "予備機", "監視対象",
    "セキュリティ対策", "アクセス権限", "権限一覧", "アカウント管理", "パスワード変更", "認証方式",
    "バックアップ実行", "定期点検", "障害対応", "復旧手順", "変更履歴", "構成管理", "稼働状況",
    "月額利用料", "年間保守料", "初期設定費用", "ライセンス費用", "作業工数", "単価", "数量", "単位",
    "備考", "特記事項", "注意事項", "確認事項", "添付資料", "別紙参照", "上記のとおり", "以下のとおり",
    "ご連絡ください", "ご確認ください", "ご査収ください", "よろしくお願いいたします", "御中", "様", "殿",
    "記", "以上", "合計", "小計", "残高", "差引", "前月繰越", "当月売上", "入金済", "未入金", "処理済",
    "未処理", "承認済", "却下", "保留", "取消", "再提出", "要確認", "該当なし", "変更なし", "問題なし",
    "夕方以降", "午前中", "本日中", "来月末", "今期末", "翌営業日", "土日祝日", "営業時間",
    "個の力", "技術力", "競争力", "生産力", "販売力", "開発力", "営業力", "対応力", "組織力",
]

EN_WORDS = [
    "system", "server", "client", "web", "app", "db", "dmz", "lan", "wan", "vpn", "ssl", "tls",
    "http", "https", "ssh", "ftp", "sftp", "smtp", "dns", "ntp", "snmp", "rdp", "sql", "ldap",
    "proxy", "firewall", "router", "switch", "host", "node", "port", "root", "admin", "user",
    "group", "role", "policy", "rule", "allow", "deny", "permit", "drop", "block", "open", "closed",
    "filtered", "active", "inactive", "online", "offline", "enable", "disable", "true", "false", "null",
    "ok", "ng", "error", "warn", "warning", "info", "debug", "log", "audit", "check", "verify",
    "approved", "pending", "rejected", "draft", "final", "void", "paid", "copy", "original", "invoice",
    "order", "purchase", "amount", "total", "subtotal", "tax", "date", "time", "code", "name", "type",
    "status", "level", "mode", "version", "release", "build", "patch", "backup", "batch", "job", "task",
    "report", "summary", "detail", "table", "file", "folder", "path", "data", "config", "setting",
    "network", "storage", "memory", "cpu", "disk", "cloud", "local", "remote", "public", "private",
    "internal", "external", "company", "corp", "inc", "ltd", "co", "dept", "office", "tokyo", "osaka",
    "account", "control", "security", "access", "login", "logout", "session", "token", "key", "cert",
    "monitor", "alert", "event", "record", "entry", "item", "unit", "list", "page", "line", "row", "col",
]

# Contextual O/0 disambiguation templates:
# Group 1 (0 in code): 2-4 uppercase letters + 0 + digits, or 1 letter + 0 + 2-3 digits
_O0_PREFIXES = [
    "WEB", "MON", "APP", "FS", "DB", "SV", "SRV", "SYS", "FW", "PC", "VM", "API", "GW",
    "NS", "LB", "MQ", "ID", "NW", "BK", "DC", "HQ", "DEV", "STG", "PRD", "ADM", "LOG",
    "MNT", "SEC", "NET", "CPU", "MEM", "DSK", "LAN", "WAN", "VPN", "DNS", "NTP", "SQL",
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "M", "N", "P", "R", "S", "T", "U", "V", "W",
]
# Group 2 (O in code): O-ending prefix + YYMM or non-zero serial (never starts with 0)
_O_END_PREFIXES = ["PO", "SO", "MO", "DO", "QO", "NO", "WO", "CO", "IO", "AO", "BO", "RO", "TO", "FO"]
# Group 3 (all-alpha words containing O — always letter O)
_ALPHA_O_WORDS = [
    "CEO", "COO", "CTO", "CFO", "CIO", "CISO", "CMO", "ISO", "OS", "IO", "OK", "DOC", "LOT",
    "NO", "PO", "SO", "MO", "DO", "CO", "TO", "FROM", "CC", "ROM", "BIOS", "CMOS", "JSON",
    "SOAP", "LOOP", "ROOT", "BOOT", "PORT", "HOST", "NODE", "MODE", "CODE", "LOG", "INFO",
    "OPEN", "ALLOW", "LOCAL", "TOTAL", "ORDER", "GROUP", "CLOUD", "TOOLS", "GOOD", "POOL",
    "ZERO", "ONE", "TWO", "FOUR", "CORP", "TOKYO", "OSAKA", "NOTE", "DONE", "NONE", "ONLY",
    "MORE", "WORK", "FORM", "FONT", "COPY", "POST", "STOP", "SHOW", "FLOW", "BOTH", "HOLD",
]


def ident_o0(rng):
    """Generate realistic alphanumeric codes targeting O vs 0 disambiguation without rules."""
    r = rng.random
    L = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    D = list("0123456789")
    lt = lambda a, b: "".join(rng.choice(L, int(rng.integers(a, b))))

    def serial(min_d=2, max_d=5):
        n = int(rng.choice([2, 2, 3, 3, 4, 4, 5][: max_d - min_d + 4]))
        n = max(min_d, min(max_d, n))
        v = int(rng.integers(0, 10 ** n) if r() < 0.4 else rng.integers(1, 10 ** int(rng.integers(1, n + 1))))
        return f"{v:0{n}d}"

    def yymm():
        y = int(rng.integers(20, 28))
        mo = int(rng.integers(1, 13))
        return f"{y:02d}{mo:02d}"

    k = r()
    if k < 0.34:
        # WEB01, MON01, APP01, FS01, S003, WEB-01
        pre = str(rng.choice(_O0_PREFIXES)) if r() < 0.7 else lt(2, 5)
        n_d = 2 if len(pre) == 1 else int(rng.choice([2, 2, 2, 3, 4]))
        val = int(rng.integers(0, 10 ** max(1, n_d - 1))) if r() < 0.75 else int(rng.integers(0, 10 ** n_d))
        sep = str(rng.choice(["", "", "", "", "-"]))
        suf = "" if r() < 0.85 else str(rng.choice(["", "-A", "-B", ".local", ".jp"]))
        return f"{pre}{sep}{val:0{n_d}d}{suf}"
    if k < 0.50:
        # PO2504-0002, SO2503-0105, PO12345 (O followed by YYMM or nonzero 4+ digit)
        po = str(rng.choice(_O_END_PREFIXES)) if r() < 0.8 else (lt(1, 3) + "O")
        nz = str(int(rng.integers(1, 10))) + "".join(rng.choice(D, int(rng.integers(3, 7))))
        m = r()
        if m < 0.45:
            return f"{po}{yymm()}-{serial(3, 4)}"
        if m < 0.65:
            return f"{po}-{yymm()}-{serial(3, 4)}"
        if m < 0.85:
            return f"{po}{nz}"
        return f"{po}-{nz}"
    if k < 0.68:
        # CEO, COO, ISO, OS, IO, ROOT, PORT (all-alpha O words)
        w = str(rng.choice(_ALPHA_O_WORDS))
        if r() < 0.25:
            return w + str(rng.choice(["", " ", "/"])) + str(rng.choice(_ALPHA_O_WORDS))
        return w
    if k < 0.80:
        # Pure numeric / zero-padded / decimal / IP / time / phone (always 0)
        m = r()
        if m < 0.25:
            return str(int(rng.choice([0, 10, 20, 30, 50, 100, 200, 500, 1000, 10000])))
        if m < 0.45:
            return f"{int(rng.integers(0, 100)):02d}:{int(rng.integers(0, 60)):02d}"
        if m < 0.65:
            return f"192.168.{int(rng.integers(0, 256))}.{int(rng.integers(0, 256))}"
        if m < 0.82:
            return f"0{int(rng.integers(1, 99))}-{int(rng.integers(100, 9999))}-{int(rng.integers(1000, 9999))}"
        return f"{int(rng.integers(0, 1000)):0{int(rng.choice([2, 3, 4]))}d}"
    if k < 0.90:
        # Single letter + katakana/kanji (Oリング, O型, Vベルト, Tシャツ) or alphanumeric mix
        if r() < 0.4:
            return str(rng.choice(["Oリング", "O型", "Tシャツ", "Vベルト", "A4", "B5", "O脚", "0件", "0円", "100%"]))
        return lt(1, 4) + str(rng.choice(["-", "_", "/"])) + serial(2, 4)
    # Random mixed code with explicit 0s and Os
    return "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ00000123456789"), int(rng.integers(3, 10))))


def jp_word_clean(rng):
    """Commercial-clean Japanese word/phrase generator (zero wordfreq)."""
    k = rng.random()
    pool = S.KANJI1 if rng.random() < 0.85 else S.NAME_EXTRA
    if k < 0.24:
        return str(rng.choice(PHRASES_JA))
    if k < 0.36:
        return str(rng.choice(KATA_WORDS))
    if k < 0.48:
        return str(rng.choice(S.KEIGO))
    if k < 0.58:
        return str(rng.choice(G.T1)) + (str(rng.choice(G.T2)) if rng.random() < 0.5 else "")
    if k < 0.64:
        return str(rng.choice(G.FILL if rng.random() < 0.5 else G.DEPT + G.ITEM))
    if k < 0.70:
        return G.company(rng) if rng.random() < 0.65 else "".join(rng.choice(pool, int(rng.integers(2, 5)))) + str(rng.choice(G.CO_SUF))
    if k < 0.78:
        sur = str(rng.choice(G.SUR)) if rng.random() < 0.65 else "".join(rng.choice(pool, int(rng.integers(1, 4))))
        giv = "".join(rng.choice(S.GIVEN if rng.random() < 0.65 else pool, int(rng.integers(1, 3))))
        return sur + str(rng.choice(["", "", " "])) + (giv if rng.random() < 0.75 else "")
    if k < 0.86:
        head = "".join(str(rng.choice(pool)) if rng.random() < 0.55 else str(rng.choice(S.T_WORDS)) for _ in range(int(rng.integers(1, 3))))
        return head + str(rng.choice(S.PART)) + ("".join(rng.choice(pool, int(rng.integers(1, 3)))) + str(rng.choice(S.PART)) if rng.random() < 0.5 else "")
    if k < 0.94:
        return "".join(rng.choice(pool, int(rng.integers(1, 7))))
    return "".join(rng.choice(S.KANA[:83] if rng.random() < 0.5 else S.KANA[83:], int(rng.integers(2, 8))))


def en_word_clean(rng):
    w = str(rng.choice(EN_WORDS))
    k = rng.random()
    return w if k < 0.45 else w.capitalize() if k < 0.75 else w.upper()


def code_clean(rng):
    """Commercial-clean code/number/date/amount generator without wordfreq."""
    k = rng.random()
    D = "0123456789"
    if k < 0.42:
        s = ident_o0(rng)
    elif k < 0.54:
        s = G.date_str(rng, G.rand_date(rng, int(rng.integers(2019, 2028))))
    elif k < 0.66:
        a = int(rng.integers(1, 99999)) * int(rng.choice([1, 1, 10, 100, 1000]))
        s = str(rng.choice(["{:,}", "{:,}", "{:,}円", "¥{:,}", "{}", "{:,}-", "{:,}.00"])).format(a)
    elif k < 0.74:
        s = "".join(rng.choice(list(D), int(rng.choice([1, 1, 2, 2, 3, 4, 5, 6, 7, 8]))))
    elif k < 0.80:
        s = f"{rng.uniform(0, 100):.{int(rng.integers(0, 3))}f}%"
    elif k < 0.85:
        s = str(rng.choice(["V", "v", "Ver.", "ver"])) + ".".join(str(int(rng.integers(0, 20))) for _ in range(int(rng.integers(2, 4))))
    elif k < 0.90:
        e1, e2, e3 = en_word_clean(rng).lower(), en_word_clean(rng).lower(), en_word_clean(rng).lower()
        s = f"{e1}{str(rng.choice(['.', '_', '']))}{e2}@{e3}.{str(rng.choice(['co.jp', 'com', 'jp', 'ne.jp']))}" if rng.random() < 0.5 else f"https://www.{e1}.{str(rng.choice(['co.jp', 'com', 'jp']))}/{e2}"
    elif k < 0.95:
        s = f"({int(rng.integers(1, 99))})" if rng.random() < 0.5 else f"#{int(rng.integers(1, 9999))}"
    else:
        s = f"{int(rng.integers(1, 13))}月{int(rng.integers(1, 29))}日" if rng.random() < 0.5 else f"第{int(rng.integers(1, 99))}{str(rng.choice(['条', '回', '期', '号', '版', '章']))}"
    r = rng.random()
    if r < 0.05:
        n1, n2 = int(rng.integers(1, 99999)), int(rng.integers(0, 10))
        s = str(rng.choice(["+", "-", "▲", "△", "±", "▼"])) + str(rng.choice(["{:,}", "{}.{}%", "{:,}円"])).format(n1, n2)
    elif r < 0.09:
        s = str(rng.choice(["", "Φ", "φ", "M", "R", "t"])) + str(int(rng.integers(1, 999))) + str(rng.choice(["×", "x", "X", "*"])) + str(int(rng.integers(1, 999))) + str(rng.choice(["", "mm", "L"]))
    elif r < 0.13:
        s = s + str(rng.choice(["〜", "~", "-", "→"])) + (ident_o0(rng) if rng.random() < 0.5 else "")
    elif r < 0.17:
        w = str(rng.choice(S.ITW))
        s = w if rng.random() < 0.45 else w.upper() if rng.random() < 0.8 else w.capitalize()
    elif r < 0.19:
        w = str(rng.choice(["tcp", "udp", "TCP", "UDP"]))
        s = f"{int(rng.integers(1, 65536))}/{w}"
    if rng.random() < 0.03:
        s = unicodedata.normalize("NFKC", s).translate({c: c + 0xFEE0 for c in range(0x30, 0x3A)})
    return s


def sentence_clean(rng):
    """Code-generated Japanese business/audit sentence without wordfreq."""
    s = str(rng.choice(["※", "・", "注)", "(注)", "*", "①", "(1)", "1.", "■", "●"])) + str(rng.choice(["", " "])) if rng.random() < 0.08 else ""
    n = int(rng.integers(2, 6))
    for i in range(n):
        s += jp_word_clean(rng)
        if i < n - 1 and rng.random() < 0.35:
            s += str(rng.choice(["の", "を", "に", "は", "が", "で", "と", "、"]))
    return s + ("。" if rng.random() < 0.35 else "")


_SHORT_CELLS = [
    "0", "00", "01", "02", "1", "10", "100", "O", "A", "B", "OK", "NG", "NO", "PO", "SO", "ID",
    "済", "無", "有", "円", "個", "式", "本", "件", "名", "社", "○", "×", "△", "-", "※", "以上",
]


_CONF_JP = [
    "ポート状態:閉", "ポート状態:開", "バルブ閉鎖確認", "シャッター閉", "開閉確認:閉", "開閉確認:開",
    "FW01:遮断", "不正通信遮断", "外部アクセス遮断", "区画間の通信許可", "接続元", "接続元固定",
    "出力元:FW01", "順番が前後", "順番が前後しているものがあります。", "備考", "業務サーバ区画",
    "未適用", "今期末", "ボールねじ", "パルス計数", "関連規約", "添付別紙", "団体登録",
    "エラー=0", "エラー=1", "件数=0", "差分=0", "結果=0", "判定=OK", "状態=閉", "状態=開",
    "東糀谷九丁目", "物流センター(東京都大田区東糀谷九丁目88番1号)",
]
_CONF_CODE = [
    "BK_APP01", "DB_PRD01", "SV_002", "APP_01", "SYS_LOG_01", "NETBIOS-SSN", "HTTP-ALT",
    "MS-WBT-SERVER", "MS-SQL-S", "SUBMISSION", "SMTP", "IMAP", "VNC", "SNMP(161)・ICMP",
    "JMP01(10.10.90.5)", "DMZ(172.16.10.0/24)", "LAN(10.10.50.0/24)", "APP01:8443", "MX01",
    "01:19:06", "02:54:38", "23:59:59", "1,234.56", "12,345", "32,800", "15", "35", "-",
]
_CIRCLED = list("①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳")


def hard_confusion_line(rng, max_chars=48):
    """Target top Audit C confusion pairs (閉/開/関, 遮/進, B/8, 0/O, =/-, _, 1/T/I, circled numbers, JIS-2)."""
    k = rng.random()
    if k < 0.34:
        s = str(rng.choice(_CONF_JP))
        if rng.random() < 0.4:
            s = s + " " + str(rng.choice(_CONF_CODE))
    elif k < 0.62:
        p1 = str(rng.choice(_CONF_CODE))
        p2 = str(rng.choice(_CONF_CODE))
        sep = str(rng.choice([" ", "・", " / ", "=", ":"]))
        s = f"{p1}{sep}{p2}" if rng.random() < 0.65 else p1
    elif k < 0.80:
        # Synthetic high-confusion codes targeting 0/O, B/8, 1/I/T, X/K, M/N, P/D, _, =, ,/.
        cset = list("0123456789OBITXKMNPDB800-_=/.,:")
        pre = "".join(rng.choice(list("ABDFGHIKMNOPRSTVWXYZ018"), int(rng.integers(2, 5))))
        mid = "".join(rng.choice(["_", "-", "=", ":", "."], 1))
        suf = "".join(rng.choice(cset, int(rng.integers(2, 7))))
        s = f"{pre}{mid}{suf}"
    else:
        cn = str(rng.choice(_CIRCLED))
        if rng.random() < 0.35:
            s = cn
        else:
            s = f"{cn} {str(rng.choice(_CONF_JP + _CONF_CODE))}"
    if any(S.OTHER == c or c not in S.KEEPSET for c in S.to_label(s)):
        s = "".join(c for c in s if S.to_label(c) and S.OTHER not in S.to_label(c)) or code_clean(rng)
    return s[:max_chars]


def rand_line_clean(rng, max_chars=38, p_code=0.42):
    """Generate a single commercial-clean synthetic text line."""
    k = rng.random()
    if k < 0.24:
        return hard_confusion_line(rng, max_chars=max_chars)
    sp = lambda: " " * int(rng.choice([0, 1, 1, 2]))
    if k < 0.265:
        kat = "".join(str(rng.choice(KATA_WORDS)) if rng.random() < 0.7 else "".join(rng.choice(S.KANA[83:], int(rng.integers(2, 7)))) for _ in range(int(rng.integers(1, 4))))
        return S.to_half(str(rng.choice(["カ)", "(カ)", "ユ)", "", "フリコミ "])) + kat)[:max_chars]
    if k < 0.32:
        return str(rng.choice(_SHORT_CELLS))
    if k < 0.32 + p_code * 0.45:
        # Pure O/0 code or spaced list of codes (very common in Audit C tables)
        parts = [ident_o0(rng) for _ in range(int(rng.integers(1, 4)))]
        s = (" " * int(rng.choice([1, 2, 3]))).join(parts)
        return s[:max_chars] or ident_o0(rng)
    if k < p_code:
        if rng.random() < 0.45:
            parts = [code_clean(rng)]
        elif rng.random() < 0.5:
            parts = [ident_o0(rng), jp_word_clean(rng), code_clean(rng)]
        else:
            parts = [jp_word_clean(rng), str(rng.choice(["", ":", " ", "No.", "#"])), code_clean(rng)]
    elif k < p_code + 0.16:
        return sentence_clean(rng)[:max_chars]
    elif k < p_code + 0.34:
        parts = [jp_word_clean(rng) for _ in range(int(rng.integers(1, 5)))]
    elif k < p_code + 0.48:
        parts = [(code_clean, jp_word_clean, en_word_clean, ident_o0)[int(rng.integers(4))](rng) for _ in range(int(rng.integers(2, 6)))]
    else:
        parts = [en_word_clean(rng) for _ in range(int(rng.integers(1, 6)))]
    s = ""
    for p in parts:
        if len(s) + len(p) > max_chars:
            break
        if s and rng.random() < 0.12:
            s += str(rng.choice(S.PUNCT[:12] + ["(", ")", ":", "/"]))
        s += (sp() if s else "") + p
    return s or code_clean(rng)


def lowres(rng, a, hi=20):
    """Simulate small-point text cropped and upscaled to height 32."""
    h2 = int(rng.integers(9, hi))
    w2 = max(8, int(round(a.shape[1] * h2 / 32)))
    return cv2.resize(cv2.resize(a, (w2, h2), interpolation=cv2.INTER_AREA), (a.shape[1], 32), interpolation=cv2.INTER_AREA)


def line_sample_clean(rng, H=32, max_w=640, text=None, p_code=0.42, p_lowres=0.18, p_o0_font=0.45, max_chars=38):
    """Render a commercial-clean synthetic line image [32, w] + label string."""
    orig_jp, orig_lat = S.JP_FONTS, S.LAT_FONTS
    s = text if text is not None else rand_line_clean(rng, max_chars=max_chars, p_code=p_code)
    has_o0 = any(c in "O0o" for c in s)
    if has_o0 and rng.random() < p_o0_font:
        # Bias toward fonts where O and 0 are visually ambiguous so context must disambiguate
        S.JP_FONTS = JP_O0_FONTS
        S.LAT_FONTS = LAT_O0_FONTS
    try:
        a, lab = S.line_sample_v3(rng, H=H, max_w=max_w, text=s)
    finally:
        S.JP_FONTS, S.LAT_FONTS = orig_jp, orig_lat
    if p_lowres > 0 and rng.random() < p_lowres and a.shape[1] >= 24:
        a = lowres(rng, a)
    return a, lab


def install_into_ocrsynth(p_code=0.42):
    """Monkey-patch ocrsynth.rand_line_v3 and ocrsynth.line_sample_v3 to use 100% commercial-clean generators."""
    verify_clean_lineage()
    set_clean_charset("clean")
    S.rand_line_v3 = lambda rng, max_chars=38: rand_line_clean(rng, max_chars=max_chars, p_code=p_code)
    S.jp_word_v3 = jp_word_clean
    S.ja_word = jp_word_clean
    S.en_word = en_word_clean
    S.code_v3 = code_clean
    S.sentence = sentence_clean
    S.KATA = KATA_WORDS
    return S


install_into_ocrsynth()


if __name__ == "__main__":
    verify_clean_lineage()
    rng = np.random.default_rng(0)
    print("Clean charset len:", len(S.CHARS), "| JP fonts:", len(S.JP_FONTS), "| LAT fonts:", len(S.LAT_FONTS))
    for _ in range(12):
        a, lab = line_sample_clean(rng)
        print(f"  {a.shape} -> {lab}")
