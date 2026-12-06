"""選び方の物差しを比べる(検証データ C の全ページ。両方の設定で読んだ結果から、どちらを取るかを決める物差しごとの成績)。usage: python route_stats.py"""
import json, collections
import wordeval as W
A = json.load(open('results_w/norule_new.json', encoding='utf-8')); G = json.load(open('results_w/c_general.json', encoding='utf-8'))
L = lambda o: len(o['text']); v = lambda o, k, d=1.0: d if o.get(k) is None else o[k]
ST = {'自信 0.9 以上の行の字(c9)': lambda ls: sum(L(o) for o in ls if o['conf'] >= 0.9),
      '読めた確率の合計(p_ok)': lambda ls: sum(L(o) * v(o, 'p_ok') for o in ls),
      'p_ok 0.5 以上の行の字': lambda ls: sum(L(o) for o in ls if v(o, 'p_ok') >= 0.5),
      'p_ok 0.9 以上の行の字': lambda ls: sum(L(o) for o in ls if v(o, 'p_ok') >= 0.9),
      '2 人の読みが一致した行の字': lambda ls: sum(L(o) for o in ls if v(o, 'agree', True)),
      '2 人の読みが 95% 以上同じ行の字': lambda ls: sum(L(o) for o in ls if v(o, 'sim') >= 0.95),
      '95% 以上同じ かつ 自信 0.9 以上': lambda ls: sum(L(o) for o in ls if v(o, 'sim') >= 0.95 and o['conf'] >= 0.9),
      '同じ割合の合計(sim)': lambda ls: sum(L(o) * v(o, 'sim') for o in ls),
      '要確認の印が無い行の字': lambda ls: sum(L(o) for o in ls if not o['check'])}
ids = sorted(W.WORDS); by = collections.defaultdict(list)
for i in ids: by[W.FKEY(i)].append(i)
sc = {i: (W.score_page(W.WORDS[i]['words'], A[str(i)]), W.score_page(W.WORDS[i]['words'], G[str(i)])) for i in ids}; n = sum(len(s[0]) for s in sc.values())
ha = {i: sum(x[1] for x in s[0]) for i, s in sc.items()}; hg = {i: sum(x[1] for x in s[1]) for i, s in sc.items()}
print(f'audit {100 * sum(ha.values()) / n:.2f} general {100 * sum(hg.values()) / n:.2f} 良い方 {100 * sum(max(ha[i], hg[i]) for i in ids) / n:.2f}')
lst = by[max(by, key=lambda k: len(by[k]))]   # ページがいちばん多いファイル(115 ページの一覧表)
for nm, f in ST.items():
    pa = {i: f(A[str(i)]) for i in ids}; pg = {i: f(G[str(i)]) for i in ids}; page = sum(hg[i] if pg[i] > pa[i] else ha[i] for i in ids); kp = sum(pg[i] > pa[i] for i in ids); d = 0; kd = 0
    for fk, ix in by.items():
        g = sum(pg[i] for i in ix[:2]) > sum(pa[i] for i in ix[:2]); d += sum(hg[i] if g else ha[i] for i in ix); kd += g * len(ix)
    print(f'{nm:22s} ページごと {100 * page / n:6.2f}%(general {kp:3d}) 文書の先頭 2 ページ {100 * d / n:6.2f}%(general {kd:3d}) | 一覧表 115 ページで general {sum(pg[i] > pa[i] for i in lst):3d} | 合計 audit {sum(pa.values()):.0f} general {sum(pg.values()):.0f}')
