"""法令の文を材料に、手元の文書生成 LLM で学習用の文を作る(GPU)。元の文はそのままは使わない。
  LLM: Qwen/Qwen2.5-7B-Instruct(Apache-2.0)。この機械の中で動かす(外のサービスには送らない)。
  作り方は 2 通り(束 4 つのうち 1 つが mask、3 つが gen。mask は 1 つ頼んで 1 文、gen は 5 文なので、文の数では gen が 9 割強):
    伏せて埋める(mask): 元の文の「漢字の語・カタカナの語・数」のまとまりを全部 〔 〕 に伏せ、残った骨組み(助詞・つなぎの言葉)を生かして、LLM に統合報告書の文として埋めさせる(1 つ頼んで 1 文)。法令調の文末は直させる。
    参考にして書く(gen): 元の文は「文の組み立て方」の参考としてだけ渡し、統合報告書のある節に載る文を新しく 5 つ書かせる。
  どちらも、形の似た字(一 / ー、口 / ロ、力 / カ など)の漢字の側を含む語を 2 つ、使えれば入れるよう頼む(カタカナの側は、統合報告書の文に自然にたくさん出る)。
  語は法令の文に 100 回以上出る 2〜3 字の漢字の語から機械的に選び、OUT_DIR/words.json に置く(LLM に語を作らせると、実在しない語が混ざるため)。
  出力は OUT_DIR/gen_<K>.jsonl({"i": 頼んだ番号, "mode", "src": 元の文, "out": [文…]})。途中で止めても、同じコマンドで続きから進む。重なりの検査は law_filter.py。
usage: python law_gen.py LAW_DIR(law_src.txt と law_all.txt のある所) OUT_DIR [頼む数 N=40000] [束の大きさ BATCH=96]
  環境変数 MAX_MIN(この分数を過ぎたら止まる)、SHARD="K/M"(M 台で分けて作るときの K 台目。束を順番に割り振る)"""
import collections, json, os, random, re, sys, time, unicodedata
law, out = sys.argv[1:3]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 40000; BS = int(sys.argv[4]) if len(sys.argv) > 4 else 96; MAX_MIN = float(os.environ.get("MAX_MIN", 1e9)); MODEL = os.environ.get("LLM", "Qwen/Qwen2.5-7B-Instruct"); K, M = map(int, os.environ.get("SHARD", "0/1").split("/"))
os.makedirs(out, exist_ok=True); SRC = [s for s in open(f"{law}/law_src.txt", encoding="utf-8").read().split("\n") if s]; random.Random(0).shuffle(SRC)
KANJI = "一口力夕二工八才千土士末未大太人入"   # 形の似た字の組(一 / ー、口 / ロ、力 / カ、夕 / タ、二 / ニ、工 / エ、八 / ハ、才 / オ、千 / チ、土 / 士、末 / 未、大 / 太、人 / 入)の、漢字の側
TOPICS = "トップメッセージ 価値創造プロセス 中期経営計画 事業の概況 財務ハイライト 非財務ハイライト コーポレート・ガバナンス 取締役会の実効性 リスクマネジメント コンプライアンス 人的資本・人材育成 ダイバーシティ 労働安全衛生 気候変動への対応 環境マネジメント サプライチェーン 研究開発・知的財産 デジタル化・DX 品質と製品安全 顧客・地域社会との関わり 株主還元・資本政策 サステナビリティ推進体制 人権の尊重 情報セキュリティ 沿革と事業モデル 社外取締役の対談 セグメント別の業績 設備投資と生産体制".split()
STYLES = ["です・ます体で", "である体で", "数値(金額・割合・年度)と英字の略語(ROE、CO2、ESG など)を交えて", "体言止めを交えた短めの文で", "表や図の注記のような短い説明文で", "です・ます体で、取り組みと成果を具体的に", "カタカナ語(サービス、エネルギー、プロセスなど)を多めに使って"]
SYS = "あなたは日本企業の統合報告書を書く編集者です。指示された文だけを出力します。"
SPAN = re.compile(r"第?[0-9〇一二三四五六七八九十百千]+(?:条|項|号|年|月|日|円|人|歳|個|倍|割|パーセント)(?:の[0-9〇一二三四五六七八九十]+)?|[一-龥々〆ヶ]+|[ァ-ヴー]{2,}|[0-9]+(?:\.[0-9]+)?")
norm = lambda s: unicodedata.normalize("NFKC", s).strip()


def prompt(i, words):
    """i 番目に頼む内容(i だけで決まる)→ (mode, 元の文, 指示文)"""
    rng = random.Random(i); s = SRC[i % len(SRC)]; mode = "mask" if i // BS % 4 == 0 else "gen"; ws = "、".join(rng.choice(words[c]) for c in rng.sample([c for c in KANJI if words.get(c)], 2)); use = f"次の語のうち使えるものは、自然な形で入れてください(無理なら入れなくて構いません): {ws}。"
    if mode == "mask": return mode, s, f"次の文の型(〔 〕の外に残っている助詞やつなぎの言葉)をできるだけ生かしながら、〔 〕を埋めて、企業の統合報告書に載る自然な一文にしてください。文末や言い回しが法令の調子(「〜ものとする」「〜しなければならない」「この限りでない」など)のときは、統合報告書の調子(です・ます体 か である体)に直してください。法令や官庁の言葉は使わないでください。{use}出力は出来上がった文だけを 1 行で。\n\n文の型: {SPAN.sub('〔 〕', s)}"
    return mode, s, f"次の「参考の文」の、文の組み立て方(長さや節のつなぎ方)だけを参考にして、企業の統合報告書の「{rng.choice(TOPICS)}」の節に載る文を 5 つ、{rng.choice(STYLES)}新しく書いてください。参考の文の語句は使わず、内容は企業の取り組みや実績にしてください。5 つの文は、書き出しも話題もそれぞれ変えてください。{use}1 行に 1 文ずつ、番号や記号は付けずに出力してください。\n\n参考の文: {s}"


def word_table():
    """形の似た字(漢字の側)を含む語: 法令の文に 100 回以上出る、2〜3 字の漢字のまとまり。字ごとに、多い順に 60 個まで"""
    cnt = collections.Counter(); run = re.compile(r"[一-龥々]+")
    for ln in open(f"{law}/law_all.txt", encoding="utf-8"):
        for w in run.findall(ln):
            if 2 <= len(w) <= 3 and any(c in w for c in KANJI): cnt[w] += 1
    return {c: [w for w, n in cnt.most_common() if c in w and n >= 100 and not re.search(r"[条項号章節款欄県]|[又及若並等中後]$|^[〇一二三四五六七八九十百千]+$", w)][:60] for c in KANJI}


if __name__ == "__main__":
    wf = f"{out}/words.json"
    if not os.path.exists(wf): json.dump(word_table(), open(wf, "w", encoding="utf-8"), ensure_ascii=False)
    words = json.load(open(wf, encoding="utf-8")); print("語の数:", {c: len(v) for c, v in words.items()}, flush=True)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"; llm = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="cuda").eval()

    @torch.no_grad()
    def ask(ps, max_new):
        x = tok([tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in ps], return_tensors="pt", padding=True).to("cuda")
        y = llm.generate(**x, max_new_tokens=max_new, do_sample=True, temperature=0.9, top_p=0.92, repetition_penalty=1.05, pad_token_id=tok.pad_token_id)[:, x["input_ids"].shape[1]:]; return tok.batch_decode(y, skip_special_tokens=True), int((y != tok.pad_token_id).sum())

    gf = f"{out}/gen_{K}.jsonl"; mine = [b0 for b0 in range(0, N, BS) if b0 // BS % M == K]; done = sum(1 for _ in open(gf, encoding="utf-8")) // BS if os.path.exists(gf) else 0; nt = ns = 0; t0 = time.time()
    if done: lines = open(gf, encoding="utf-8").read().split("\n")[:done * BS]; open(gf, "w", encoding="utf-8").write("\n".join(lines) + "\n"); print("続きから: 束", done, flush=True)
    with open(gf, "a", encoding="utf-8") as f:
        for nb, b0 in enumerate(mine[done:]):
            P = [prompt(i, words) for i in range(b0, b0 + BS)]; res, n = ask([p[2] for p in P], 120 if P[0][0] == "mask" else 420); nt += n
            for i, (m, s, _), r in zip(range(b0, b0 + BS), P, res):
                o = [t for t in (norm(re.sub(r"^[\s\-・*●0-9.、)(「]+", "", t)) for t in r.split("\n")) if t][:1 if m == "mask" else 5]; ns += len(o); f.write(json.dumps({"i": i, "mode": m, "src": s, "out": o}, ensure_ascii=False) + "\n")
            f.flush(); el = time.time() - t0
            if nb % 4 == 0 or nb < 3: print(f"束 {done + nb + 1} / {len(mine)} | 文 {ns} | {nt / el:.0f} トークン/秒 {ns / el * 3600:.0f} 文/時 | {el / 60:.1f} 分", flush=True)
            if el / 60 > MAX_MIN: print("時間切れで止める", flush=True); break
    print("LAWGEN DONE", ns, "文", round(time.time() - t0), "秒", flush=True)
