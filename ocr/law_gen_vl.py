"""law_gen.py と同じ文づくりを、速い実行エンジン(vLLM)で回す版。頼む内容(prompt)・語・出力の形・続きからの再開は law_gen.py と同じ(同じ OUT_DIR で入れ替えて続けられる)。
  vLLM は、ふだんの Python とは別の仮想環境(uv venv)に入れて使う。 usage: /content/vl/bin/python law_gen_vl.py LAW_DIR OUT_DIR [N=40000] [BATCH=96]   環境変数は law_gen.py と同じ"""
import json, os, re, time
import law_gen as G
from vllm import LLM, SamplingParams
if __name__ == "__main__":
    out, N, BS, K, M = G.out, G.N, G.BS, G.K, G.M; wf = f"{out}/words.json"
    if not os.path.exists(wf): json.dump(G.word_table(), open(wf, "w", encoding="utf-8"), ensure_ascii=False)
    words = json.load(open(wf, encoding="utf-8")); llm = LLM(model=G.MODEL, dtype="half", max_model_len=1536, gpu_memory_utilization=0.92, seed=K); sp = {"mask": SamplingParams(temperature=0.9, top_p=0.92, repetition_penalty=1.05, max_tokens=120), "gen": SamplingParams(temperature=0.9, top_p=0.92, repetition_penalty=1.05, max_tokens=420)}
    gf = f"{out}/gen_{K}.jsonl"; mine = [b0 for b0 in range(0, N, BS) if b0 // BS % M == K]; done = sum(1 for _ in open(gf, encoding="utf-8")) // BS if os.path.exists(gf) else 0; nt = ns = 0; t0 = time.time(); CH = 8
    if done: lines = open(gf, encoding="utf-8").read().split("\n")[:done * BS]; open(gf, "w", encoding="utf-8").write("\n".join(lines) + "\n"); print("続きから: 束", done, flush=True)
    with open(gf, "a", encoding="utf-8") as f:
        for c0 in range(done, len(mine), CH):
            ids = [i for b0 in mine[c0:c0 + CH] for i in range(b0, b0 + BS)]; P = [G.prompt(i, words) for i in ids]
            res = llm.chat([[{"role": "system", "content": G.SYS}, {"role": "user", "content": p[2]}] for p in P], sampling_params=[sp[p[0]] for p in P], use_tqdm=False)
            for i, (m, s, _), r in zip(ids, P, res):
                nt += len(r.outputs[0].token_ids); o = [t for t in (G.norm(re.sub(r"^[\s\-・*●0-9.、)(「]+", "", t)) for t in r.outputs[0].text.split("\n")) if t][:1 if m == "mask" else 5]; ns += len(o); f.write(json.dumps({"i": i, "mode": m, "src": s, "out": o}, ensure_ascii=False) + "\n")
            f.flush(); el = time.time() - t0; print(f"束 {min(c0 + CH, len(mine))} / {len(mine)} | 文 {ns} | {nt / el:.0f} トークン/秒 {ns / el * 3600:.0f} 文/時 | {el / 60:.1f} 分", flush=True)
            if el / 60 > G.MAX_MIN: print("時間切れで止める", flush=True); break
    print("LAWGEN DONE", ns, "文", round(time.time() - t0), "秒", flush=True)
