"""自作の行検出モデル(PP-OCRv5 の検出部品の置き換え)。小さな分離畳み込みだけで作る。
  入力 = 白黒のページ画像(長辺を 1280 程度に縮めたもの、縦横は 32 の倍数)。出力 = 2 画素ごとの地図 2 枚(行の「核」である確率、その行の高さ ÷32)。
  核 = 各行の中央の帯(高さの 50%)。核のかたまりを1つずつ取り出し、高さの予測を使って行の四角形に戻す(ocr_pipe.boxes_from_map)。"""
import torch, torch.nn as nn, torch.nn.functional as F
from ocr_pipe import order, boxes_from_map, LineDet   # 推論側(torch なしで動く)と同じものを使う


def ds(i, o, s=1): return nn.Sequential(nn.Conv2d(i, i, 3, s, 1, groups=i, bias=False), nn.BatchNorm2d(i), nn.ReLU(inplace=True), nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Res(nn.Module):
    def __init__(self, c): super().__init__(); self.f = ds(c, c)
    def forward(self, x): return x + self.f(x)


class DetNet(nn.Module):
    def __init__(self, w=1.0, fpn=48):
        super().__init__(); c = lambda n: int(round(n * w / 8) * 8)
        self.s2 = nn.Sequential(nn.Conv2d(1, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(inplace=True))
        self.s4 = nn.Sequential(ds(16, c(32), 2), Res(c(32))); self.s8 = nn.Sequential(ds(c(32), c(64), 2), Res(c(64)), Res(c(64))); self.s16 = nn.Sequential(ds(c(64), c(128), 2), Res(c(128)), Res(c(128)), Res(c(128))); self.s32 = nn.Sequential(ds(c(128), c(160), 2), Res(c(160)), Res(c(160)))
        self.l4 = nn.Conv2d(c(32), fpn, 1); self.l8 = nn.Conv2d(c(64), fpn, 1); self.l16 = nn.Conv2d(c(128), fpn, 1); self.l32 = nn.Conv2d(c(160), fpn, 1); self.m16 = ds(fpn, fpn); self.m8 = ds(fpn, fpn); self.m4 = ds(fpn, fpn)
        self.h4 = ds(fpn, 32); self.h2 = ds(32 + 16, 24); self.out = nn.Conv2d(24, 2, 1)

    def forward(self, x):   # x: [B, 1, H, W](0〜1)→ [B, 2, H/2, W/2](核のロジット、行の高さ ÷32)
        up = lambda t: F.interpolate(t, scale_factor=2.0, mode="nearest")
        f2 = self.s2(x); f4 = self.s4(f2); f8 = self.s8(f4); f16 = self.s16(f8); f32 = self.s32(f16)
        p16 = self.m16(self.l16(f16) + up(self.l32(f32))); p8 = self.m8(self.l8(f8) + up(p16)); p4 = self.m4(self.l4(f4) + up(p8))
        return self.out(self.h2(torch.cat([up(self.h4(p4)), f2], 1)))


class DetNetLite(nn.Module):
    """軽量な行検出モデル(~2.4倍省計算量)。x: [B, 1, H, W](0〜1)→ [B, 2, H/2, W/2]。"""
    def __init__(self, fpn=32):
        super().__init__()
        self.s2 = nn.Sequential(nn.Conv2d(1, 12, 3, 2, 1, bias=False), nn.BatchNorm2d(12), nn.ReLU(inplace=True))
        self.s4 = nn.Sequential(ds(12, 24, 2), Res(24))
        self.s8 = nn.Sequential(ds(24, 48, 2), Res(48))
        self.s16 = nn.Sequential(ds(48, 96, 2), Res(96), Res(96))
        self.s32 = nn.Sequential(ds(96, 128, 2), Res(128))
        self.l4 = nn.Conv2d(24, fpn, 1); self.l8 = nn.Conv2d(48, fpn, 1); self.l16 = nn.Conv2d(96, fpn, 1); self.l32 = nn.Conv2d(128, fpn, 1)
        self.m16 = ds(fpn, fpn); self.m8 = ds(fpn, fpn); self.m4 = ds(fpn, fpn)
        self.h4 = ds(fpn, 20); self.h2 = ds(20 + 12, 16); self.out = nn.Conv2d(16, 2, 1)

    def forward(self, x):
        up = lambda t: F.interpolate(t, scale_factor=2.0, mode="nearest")
        f2 = self.s2(x); f4 = self.s4(f2); f8 = self.s8(f4); f16 = self.s16(f8); f32 = self.s32(f16)
        p16 = self.m16(self.l16(f16) + up(self.l32(f32))); p8 = self.m8(self.l8(f8) + up(p16)); p4 = self.m4(self.l4(f4) + up(p8))
        return self.out(self.h2(torch.cat([up(self.h4(p4)), f2], 1)))


class Export(nn.Module):
    def __init__(self, net): super().__init__(); self.net = net
    def forward(self, x): o = self.net(x); return torch.cat([o[:, :1].sigmoid(), o[:, 1:]], 1)


def export(pt, onnx, width=1.0):
    """学習途中の重み(det.pt)を ONNX に書き出す。"""
    net = DetNet(width); net.load_state_dict(torch.load(pt, map_location="cpu")); net.eval()
    torch.onnx.export(Export(net), torch.ones(1, 1, 640, 640), onnx, input_names=["image"], output_names=["map"], dynamic_axes={"image": {0: "b", 2: "h", 3: "w"}, "map": {0: "b", 2: "h2", 3: "w2"}}, opset_version=17, dynamo=False)


if __name__ == "__main__":
    import sys
    export(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1.0); print("exported", sys.argv[2])
