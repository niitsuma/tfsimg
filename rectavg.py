
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, List
from collections import OrderedDict
import os
import sys

import numpy as np
import cv2
from numba import njit, prange

import pandas as pd


def box_iou(a: "Box", b: "Box") -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, (a.x2 - a.x1)) * max(0, (a.y2 - a.y1))
    area_b = max(0, (b.x2 - b.x1)) * max(0, (b.y2 - b.y1))
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return float(inter) / float(union)


@dataclass(frozen=True)
class Box:
    # internal: [x1,x2)×[y1,y2)
    x1: int
    y1: int
    x2: int
    y2: int

    def clipped(self, W: int, H: int) -> "Box":
        x1 = max(0, min(W, self.x1))
        x2 = max(0, min(W, self.x2))
        y1 = max(0, min(H, self.y1))
        y2 = max(0, min(H, self.y2))
        if x2 < x1: x1, x2 = x2, x1
        if y2 < y1: y1, y2 = y2, y1
        return Box(x1, y1, x2, y2)

def load_ann_csv(
    csv_path: str,
    *,
    person_label: str = "person",
    ann_inclusive: bool = True,  # ann の xmax/ymax が inclusive なら True
) -> Tuple[Dict[str, List[Box]], Dict[str, Tuple[int, int]]]:
    df = pd.read_csv(csv_path)
    required = ["filename", "width", "height", "class", "xmin", "ymin", "xmax", "ymax"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing columns: {missing}. columns={list(df.columns)}")

    ann: Dict[str, List[Box]] = {}
    img_wh: Dict[str, Tuple[int, int]] = {}

    for _, r in df.iterrows():
        key = os.path.basename(str(r["filename"]))
        W = int(r["width"]); H = int(r["height"])
        img_wh[key] = (W, H)

        if str(r["class"]) != person_label:
            continue

        x1 = int(r["xmin"]); y1 = int(r["ymin"])
        x2 = int(r["xmax"]); y2 = int(r["ymax"])
        if ann_inclusive:
            x2 += 1; y2 += 1

        ann.setdefault(key, []).append(Box(x1, y1, x2, y2).clipped(W, H))

    return ann, img_wh


@dataclass
class Integrals:
    W: int
    H: int
    ii_b: np.ndarray
    ii_g: np.ndarray
    ii_r: np.ndarray
    ii_person: np.ndarray  # person union mask integral

class IntegralCacheBGRPerson:
    def __init__(
        self,
        ann: Dict[str, List[Box]],
        img_wh: Dict[str, Tuple[int, int]],
        *,
        root_dir: Optional[str] = None,
        max_items: int = 32,
    ):
        self.ann = ann
        self.img_wh = img_wh
        self.root_dir = root_dir
        self.max_items = int(max_items)
        self._cache: "OrderedDict[str, Integrals]" = OrderedDict()

    def _resolve(self, image_name: str) -> str:
        path = os.path.join(self.root_dir, image_name) if self.root_dir else image_name
        return os.path.normpath(path)

    def get(self, image_name: str) -> Integrals:
        key = os.path.basename(image_name)
        path = self._resolve(image_name)

        hit = self._cache.get(path)
        if hit is not None:
            self._cache.move_to_end(path)
            return hit

        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {path}")
        H, W = img.shape[:2]

        # BGR integrals
        ii_b = np.asarray(cv2.integral(img[:, :, 0]), np.float64)
        ii_g = np.asarray(cv2.integral(img[:, :, 1]), np.float64)
        ii_r = np.asarray(cv2.integral(img[:, :, 2]), np.float64)

        # person union mask -> integral
        mask = np.zeros((H, W), dtype=np.uint8)
        for b in self.ann.get(key, []):
            bb = b.clipped(W, H)
            if bb.x2 > bb.x1 and bb.y2 > bb.y1:
                mask[bb.y1:bb.y2, bb.x1:bb.x2] = 1  # union
        ii_person = np.asarray(cv2.integral(mask), np.float64)

        item = Integrals(W=W, H=H, ii_b=ii_b, ii_g=ii_g, ii_r=ii_r, ii_person=ii_person)

        self._cache[path] = item
        self._cache.move_to_end(path)
        while len(self._cache) > self.max_items:
            self._cache.popitem(last=False)

        return item



@njit(inline="always")
def rect_sum(ii: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
    return ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1]


def make_rect_templates_xy(scales: np.ndarray, orientations=("LU","RD","RU","LD")) -> np.ndarray:
    scales = np.asarray(scales, dtype=np.int64)
    tpls = []
    for kx in range(len(scales)):
        sx = int(scales[kx])
        for ky in range(len(scales)):
            sy = int(scales[ky])
            for ori in orientations:
                o = ori.upper()
                if o == "LU":
                    dx1, dy1, dx2, dy2 = -sx, -sy, 0, 0
                elif o == "RD":
                    dx1, dy1, dx2, dy2 = 0, 0, +sx, +sy
                elif o == "RU":
                    dx1, dy1, dx2, dy2 = 0, -sy, +sx, 0
                elif o == "LD":
                    dx1, dy1, dx2, dy2 = -sx, 0, 0, +sy
                else:
                    raise ValueError(f"Unknown orientation: {ori}")

                # 念のため正規化（dx1<=dx2, dy1<=dy2）
                if dx2 < dx1: dx1, dx2 = dx2, dx1
                if dy2 < dy1: dy1, dy2 = dy2, dy1
                tpls.append((dx1, dy1, dx2, dy2))
    return np.asarray(tpls, dtype=np.int64)


def get_default_templates() -> Tuple[np.ndarray, np.ndarray]:
    """Single source of truth for the scales/templates used by this script."""
    scales = np.array([4, 8, 16, 32, 64, 128], dtype=np.int64)
    templates = make_rect_templates_xy(scales)
    return scales, templates

def template_global_margins(templates: np.ndarray) -> tuple[int,int,int,int]:
    """
    すべてのテンプレが画像内に収まるために必要な「余白」を返す:
      left = max(-dx1)
      right = max(dx2)
      top = max(-dy1)
      bottom = max(dy2)
    ※ 画像端は rect の座標が [0..W] / [0..H] に収まればOK（排他的）
    """
    dx1 = templates[:,0]
    dy1 = templates[:,1]
    dx2 = templates[:,2]
    dy2 = templates[:,3]
    left   = int(np.max(-dx1))  # dx1 が負 → 左側余白
    right  = int(np.max(dx2))   # dx2 が正 → 右側余白
    top    = int(np.max(-dy1))
    bottom = int(np.max(dy2))
    return left, right, top, bottom



@njit(parallel=True, fastmath=True)
def write_features_and_out2_valid_to_memmap(
    X: np.ndarray,           # memmap, shape (Ntotal, D)
    y: np.ndarray,           # memmap, shape (Ntotal,)
    row0: int,               # この画像の開始行
    ii_b: np.ndarray,        # (H+1,W+1)
    ii_g: np.ndarray,
    ii_r: np.ndarray,
    ii_person: np.ndarray,
    templates: np.ndarray,   # (T,4)
    x_lo: int, x_hi: int,    # 有効中心画素の範囲
    y_lo: int, y_hi: int,
) -> None:
    H1, W1 = ii_b.shape
    H = H1 - 1
    W = W1 - 1
    T = templates.shape[0]
    D = 3 * T

    valid_W = x_hi - x_lo + 1
    # valid_H = y_hi - y_lo + 1

    for yy in prange(y_lo, y_hi + 1):
        out_row_base = row0 + (yy - y_lo) * valid_W
        for xx in range(x_lo, x_hi + 1):
            row = out_row_base + (xx - x_lo)

            acc = 0.0
            # cnt は常に T（全部有効）だが、念のため float で割る
            for t in range(T):
                dx1 = int(templates[t,0]); dy1 = int(templates[t,1])
                dx2 = int(templates[t,2]); dy2 = int(templates[t,3])

                x1 = xx + dx1
                y1 = yy + dy1
                x2 = xx + dx2
                y2 = yy + dy2

                # このループ範囲なら必ず 0<=x1<x2<=W, 0<=y1<y2<=H のはず
                area = float((x2 - x1) * (y2 - y1))
                j = 3 * t

                X[row, j + 0] = rect_sum(ii_b, x1, y1, x2, y2) / area
                X[row, j + 1] = rect_sum(ii_g, x1, y1, x2, y2) / area
                X[row, j + 2] = rect_sum(ii_r, x1, y1, x2, y2) / area

                acc += rect_sum(ii_person, x1, y1, x2, y2) / area

            y[row] = acc / float(T)


@njit(parallel=True, fastmath=True)
def predict_lasso_yhat_valid(
    ii_b: np.ndarray,
    ii_g: np.ndarray,
    ii_r: np.ndarray,
    templates: np.ndarray,   # (T,4)
    coef: np.ndarray,        # (D,)
    intercept: float,
    x_lo: int,
    x_hi: int,
    y_lo: int,
    y_hi: int,
) -> np.ndarray:
    """Predict yhat (0..1) for valid center pixels.

    Training used:
      XZ = X*2/256 - 1
      yZ = y*2 - 1
    So here we compute yZ = intercept + dot(coef, XZ), then invert to yhat.
    """
    H1, W1 = ii_b.shape
    H = H1 - 1
    W = W1 - 1
    T = templates.shape[0]

    valid_W = x_hi - x_lo + 1
    valid_H = y_hi - y_lo + 1
    out = np.empty((valid_H, valid_W), dtype=np.float32)

    for yy in prange(y_lo, y_hi + 1):
        oy = yy - y_lo
        for xx in range(x_lo, x_hi + 1):
            ox = xx - x_lo
            s = intercept
            for t in range(T):
                dx1 = int(templates[t, 0]); dy1 = int(templates[t, 1])
                dx2 = int(templates[t, 2]); dy2 = int(templates[t, 3])
                x1 = xx + dx1
                y1 = yy + dy1
                x2 = xx + dx2
                y2 = yy + dy2

                area = float((x2 - x1) * (y2 - y1))
                j = 3 * t

                xb = rect_sum(ii_b, x1, y1, x2, y2) / area
                xg = rect_sum(ii_g, x1, y1, x2, y2) / area
                xr = rect_sum(ii_r, x1, y1, x2, y2) / area

                # XZ = X*2/256 - 1
                xb = xb * (2.0 / 256.0) - 1.0
                xg = xg * (2.0 / 256.0) - 1.0
                xr = xr * (2.0 / 256.0) - 1.0

                s += coef[j + 0] * xb
                s += coef[j + 1] * xg
                s += coef[j + 2] * xr

            # invert yZ -> y in [0,1]
            yhat = (s + 1.0) * 0.5
            if yhat < 0.0:
                yhat = 0.0
            elif yhat > 1.0:
                yhat = 1.0
            out[oy, ox] = np.float32(yhat)

    return out


def build_dataset_memmap_direct_valid(
    cache,                  # cache.get(name) -> integ(H,W,ii_b,ii_g,ii_r,ii_person)
    image_names,
    templates: np.ndarray,
    out_dir: str,
    *,
    dtype_X=np.float32,
    dtype_y=np.float32,
):
    os.makedirs(out_dir, exist_ok=True)
    templates = np.asarray(templates, dtype=np.int64)

    T = int(templates.shape[0])
    D = 3 * T

    # テンプレ由来の必要余白（全画像で共通）
    left, right, top, bottom = template_global_margins(templates)

    # まず全行数を数える（有効画素だけ）
    records = []
    nrows_total = 0
    for name in image_names:
        integ = cache.get(name)
        H, W = integ.H, integ.W

        # 中心画素の有効範囲（xx in [0..W-1], yy in [0..H-1]）
        x_lo = left
        x_hi = (W - 1) - right
        y_lo = top
        y_hi = (H - 1) - bottom

        if x_lo > x_hi or y_lo > y_hi:
            # 有効画素が無い画像はスキップ（必要なら例外でもOK）
            continue

        valid_W = x_hi - x_lo + 1
        valid_H = y_hi - y_lo + 1
        n = valid_W * valid_H

        records.append((name, H, W, x_lo, x_hi, y_lo, y_hi, nrows_total, n))
        nrows_total += n
    print('nrows_total',nrows_total)
    
    X_path = os.path.join(out_dir, "X_all.mmap")
    y_path = os.path.join(out_dir, "y_all.mmap")
    meta_path = os.path.join(out_dir, "meta.npz")

    X_mm = np.memmap(X_path, mode="w+", dtype=dtype_X, shape=(nrows_total, D))
    y_mm = np.memmap(y_path, mode="w+", dtype=dtype_y, shape=(nrows_total,))

    # 書き込み
    for (name, H, W, x_lo, x_hi, y_lo, y_hi, row0, n) in records:
        print(name, H, W, x_lo, x_hi, y_lo, y_hi, row0, n)
        integ = cache.get(name)
        ii_b = np.asarray(integ.ii_b, np.float64)
        ii_g = np.asarray(integ.ii_g, np.float64)
        ii_r = np.asarray(integ.ii_r, np.float64)
        ii_p = np.asarray(integ.ii_person, np.float64)

        write_features_and_out2_valid_to_memmap(
            X_mm, y_mm, int(row0),
            ii_b, ii_g, ii_r, ii_p,
            templates,
            int(x_lo), int(x_hi), int(y_lo), int(y_hi),
        )

        X_mm.flush()
        y_mm.flush()

    # メタ保存（あとで画像に戻せるように有効領域も保存）
    np.savez_compressed(
        meta_path,
        image_names=np.array([r[0] for r in records], dtype=object),
        H=np.array([r[1] for r in records], dtype=np.int32),
        W=np.array([r[2] for r in records], dtype=np.int32),
        x_lo=np.array([r[3] for r in records], dtype=np.int32),
        x_hi=np.array([r[4] for r in records], dtype=np.int32),
        y_lo=np.array([r[5] for r in records], dtype=np.int32),
        y_hi=np.array([r[6] for r in records], dtype=np.int32),
        start_row=np.array([r[7] for r in records], dtype=np.int64),
        nrows=np.array([r[8] for r in records], dtype=np.int64),
        D=np.int32(D),
        T=np.int32(T),
        margins=np.array([left, right, top, bottom], dtype=np.int32),
        X_mmap_filename=np.array("X_all.mmap", dtype=object),
        y_mmap_filename=np.array("y_all.mmap", dtype=object),
    )

    return X_path, y_path, meta_path



def exec_build_dataset_memmap():
    ann, img_wh = load_ann_csv("train/_annotations.csv", ann_inclusive=True)
    image_names=list(ann.keys())
    cache = IntegralCacheBGRPerson(ann, img_wh, root_dir="train", max_items=16)
    
    _, templates = get_default_templates()

    X_path, y_path, meta_path = build_dataset_memmap_direct_valid(
        cache,
        image_names,
        templates,
        out_dir="./dataset_out_valid",
    )
    print(X_path, y_path, meta_path)


    
def load_dataset():
    meta = np.load("./dataset_out_valid/meta.npz", allow_pickle=True)
    idx = 0
    H = int(meta["H"][idx]); W = int(meta["W"][idx])
    x_lo = int(meta["x_lo"][idx]); x_hi = int(meta["x_hi"][idx])
    y_lo = int(meta["y_lo"][idx]); y_hi = int(meta["y_hi"][idx])
    row0 = int(meta["start_row"][idx])
    n = int(meta["nrows"][idx])
    valid_W = x_hi - x_lo + 1
    valid_H = y_hi - y_lo + 1

    y_all = np.memmap("./dataset_out_valid/y_all.mmap", mode="r", dtype=np.float32, shape=(int(np.sum(meta["nrows"])),))
    y_patch = np.asarray(y_all[row0:row0+n]).reshape(valid_H, valid_W)

    out2_img = np.full((H, W), np.nan, dtype=np.float32)
    out2_img[y_lo:y_hi+1, x_lo:x_hi+1] = y_patch

#import os
#import numpy as np
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler
import joblib




def load_lasso_selected_feature_indices(
    lasso_dir: str,
    *,
    top_k: Optional[int] = None,
) -> np.ndarray:
    """Return feature indices selected by Lasso (nonzero). Optionally take top_k by |coef|."""
    path = os.path.join(lasso_dir, "lasso_coef.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path}. Run all_lasso() first.")
    z = np.load(path, allow_pickle=True)
    coef = np.asarray(z["coef"], dtype=np.float64)

    if "nonzero_idx" in z:
        idx = np.asarray(z["nonzero_idx"], dtype=np.int64)
    else:
        idx = np.flatnonzero(np.abs(coef) > 1e-12).astype(np.int64)

    if idx.size == 0:
        raise ValueError("Lasso selected no features (nonzero_idx is empty).")

    if top_k is not None:
        k = int(top_k)
        k = max(1, min(k, idx.size))
        scores = np.abs(coef[idx])
        order = np.argsort(-scores)
        idx = idx[order[:k]]

    idx = np.unique(idx)
    return idx


def build_dataset_memmap_for_split(
    *,
    split_dir: str,
    out_dir: str,
) -> Tuple[str, str, str]:
    """Build memmap dataset for a given split directory (train/valid/test).

    Expects:
      - {split_dir}/_annotations.csv
      - images under {split_dir}/
    """
    ann_csv = os.path.join(split_dir, "_annotations.csv")
    ann, img_wh = load_ann_csv(ann_csv, ann_inclusive=True)
    image_names = list(ann.keys())
    cache = IntegralCacheBGRPerson(ann, img_wh, root_dir=split_dir, max_items=16)
    _, templates = get_default_templates()
    return build_dataset_memmap_direct_valid(cache, image_names, templates, out_dir)


def _open_memmap_dataset(data_dir: str) -> Tuple[np.memmap, np.memmap, np.lib.npyio.NpzFile]:
    meta_path = os.path.join(data_dir, "meta.npz")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Missing meta.npz in {data_dir}. Build dataset first.")
    meta = np.load(meta_path, allow_pickle=True)
    D = int(meta["D"])
    N = int(np.sum(meta["nrows"]))
    X_mm = np.memmap(os.path.join(data_dir, "X_all.mmap"), mode="r", dtype=np.float32, shape=(N, D))
    y_mm = np.memmap(os.path.join(data_dir, "y_all.mmap"), mode="r", dtype=np.float32, shape=(N,))
    return X_mm, y_mm, meta


def _maybe_build_memmap_dataset(*, split_dir: str, out_dir: str) -> bool:
    """Build memmap dataset if missing.

    Expected artifacts in out_dir:
      - meta.npz
      - X_all.mmap
      - y_all.mmap
    """
    meta_path = os.path.join(out_dir, "meta.npz")
    if os.path.exists(meta_path):
        return False

    ann_csv = os.path.join(split_dir, "_annotations.csv")
    if not os.path.exists(ann_csv):
        raise FileNotFoundError(
            f"Missing {ann_csv}. Cannot build memmap dataset for split_dir={split_dir!r}."
        )

    os.makedirs(out_dir, exist_ok=True)
    print(f"[memmap] building split '{split_dir}' -> {out_dir}")
    build_dataset_memmap_for_split(split_dir=split_dir, out_dir=out_dir)

    if not os.path.exists(meta_path):
        raise RuntimeError(f"Memmap build finished but meta.npz still missing: {meta_path}")
    return True


def all_lasso():
    DATA_DIR = "dataset_out_valid"
    OUT_DIR  = "lasso_result"
    os.makedirs(OUT_DIR, exist_ok=True)
    meta = np.load(os.path.join(DATA_DIR, "meta.npz"), allow_pickle=True)

    D = int(meta["D"])
    N = int(np.sum(meta["nrows"]))

    X_mm = np.memmap(
        os.path.join(DATA_DIR, "X_all.mmap"),
        mode="r",
        dtype=np.float32,
        shape=(N, D),
    )

    y_mm = np.memmap(
        os.path.join(DATA_DIR, "y_all.mmap"),
        mode="r",
        dtype=np.float32,
        shape=(N,),
    )

    print("X_all:", X_mm.shape, "y_all:", y_mm.shape)
    #alphas = np.logspace(-4, -1, 20)  # 必要なら調整


    rng = np.random.default_rng(0)

    # 設定（必要に応じて調整）
    N_POS = int(1e+4)
    N_NEG = int(1e+4) ###OK
    #N_POS = 100_000
    #N_NEG = 100_000
    
    #N_POS = int(1e+5)
    #N_NEG = int(1e+5) ###OK
    #N_POS = int(1e+6)
    #N_NEG = int(1e+6)
    #N_POS = int(1e+7)
    #N_NEG = int(1e+7)
    
    TH    = 0.2   # person overlap の閾値

    pos_idx = np.where(y_mm > TH)[0]
    neg_idx = np.where(y_mm <= TH)[0]

    pos_sel = rng.choice(pos_idx, size=min(N_POS, len(pos_idx)), replace=False)
    neg_sel = rng.choice(neg_idx, size=min(N_NEG, len(neg_idx)), replace=False)

    idx = np.concatenate([pos_sel, neg_sel])
    rng.shuffle(idx)

    print("train samples:", len(idx))


    X_train = X_mm[idx]
    y_train = y_mm[idx]

    #X_train = np.asarray(X_mm[idx], dtype=np.float32)
    #y_train = np.asarray(y_mm[idx], dtype=np.float32)

    #scaler = StandardScaler(with_mean=True, with_std=True)
    #X_train_std = scaler.fit_transform(X_train)

    X_trainZ = X_train*2/256-1
    y_trainZ = y_train*2-1

    del X_mm
    del y_mm
    
    print("nan:", np.isnan(X_trainZ).any(), "inf:", np.isinf(X_trainZ).any())
    print(np.isnan(X_trainZ).any(), np.isinf(X_trainZ).any(), X_trainZ.dtype)
    print(X_trainZ.mean(axis=0)[:5], X_trainZ.std(axis=0)[:5])
    
    # os.environ["OMP_NUM_THREADS"]="1"
    # os.environ["MKL_NUM_THREADS"]="1"
    # os.environ["OPENBLAS_NUM_THREADS"]="1"
    # os.environ["NUMEXPR_NUM_THREADS"]="1"
    # os.environ["VECLIB_MAXIMUM_THREADS"]="1"
    
    lasso = LassoCV(
        #alphas=alphas,
        cv=5,
        #cv=3,
        #max_iter=5000,
        max_iter=500000000,
        #n_jobs=1,
        n_jobs=-1,
        #random_state=0,
    )

    lasso.fit(X_trainZ, y_trainZ)
    #lasso.fit(X_mm, y_mm)

    print("best alpha:", lasso.alpha_)
    print("non-zero coef:", np.sum(lasso.coef_ != 0), "/", D)


    coef = lasso.coef_
    nonzero = np.flatnonzero(np.abs(coef) > 1e-8)

    np.savez_compressed(
        os.path.join(OUT_DIR, "lasso_coef.npz"),
        coef=coef,
        nonzero_idx=nonzero,
        alpha=lasso.alpha_,
        intercept=float(lasso.intercept_),
        x_scale=np.array([2.0 / 256.0, -1.0], dtype=np.float64),
        y_scale=np.array([0.5, 0.5], dtype=np.float64),
        #alphas=alphas,
    )

    joblib.dump(lasso, os.path.join(OUT_DIR, "lasso_model.joblib"))
    



def load_lasso_params(lasso_dir: str) -> Tuple[np.ndarray, float]:
    """Load coef/intercept. Uses joblib model if available; falls back to npz."""
    lasso_npz = os.path.join(lasso_dir, "lasso_coef.npz")
    lasso_joblib = os.path.join(lasso_dir, "lasso_model.joblib")

    if os.path.exists(lasso_joblib):
        model = joblib.load(lasso_joblib)
        coef = np.asarray(model.coef_, dtype=np.float64)
        intercept = float(model.intercept_)
        return coef, intercept

    if os.path.exists(lasso_npz):
        z = np.load(lasso_npz, allow_pickle=True)
        coef = np.asarray(z["coef"], dtype=np.float64)
        if "intercept" not in z:
            intercept = 0.0
            print(
                f"warning: {lasso_npz} has no intercept; using intercept=0.0. "
                "(Re-run all_lasso() after this update to save intercept/model.)"
            )
        else:
            intercept = float(z["intercept"])
        return coef, intercept

    raise FileNotFoundError(
        f"No trained model found. Expected {lasso_joblib} or {lasso_npz}. Run all_lasso() first."
    )


def eval_image_iou_greedy(pred: List[Tuple[Box, float]], gt: List[Box], *, iou_thr: float) -> Tuple[int, int, int]:
    """Return (tp, fp, fn) at fixed IoU threshold."""
    if not gt:
        return 0, len(pred), 0
    matched = np.zeros(len(gt), dtype=np.uint8)
    tp = 0
    fp = 0
    for (pb, _) in pred:
        best_iou = 0.0
        best_j = -1
        for j, gb in enumerate(gt):
            if matched[j]:
                continue
            iou = box_iou(pb, gb)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_iou >= iou_thr and best_j >= 0:
            matched[best_j] = 1
            tp += 1
        else:
            fp += 1
    fn = int(len(gt) - int(matched.sum()))
    return tp, fp, fn


def eval_detection_grid(
    *,
    ann_csv: str,
    img_root: str,
    coef: np.ndarray,
    intercept: float,
    templates: np.ndarray,
    iou_thr: float,
    thr_list: np.ndarray,
    min_area_list: np.ndarray,
    max_images: Optional[int] = None,
) -> pd.DataFrame:
    if not os.path.exists(ann_csv):
        raise FileNotFoundError(f"Annotation CSV not found: {ann_csv}")

    ann, img_wh = load_ann_csv(ann_csv, ann_inclusive=True)
    image_names = list(ann.keys())
    if not image_names:
        raise ValueError(f"No images found in annotations: {ann_csv}")

    cache = IntegralCacheBGRPerson(ann, img_wh, root_dir=img_root, max_items=8)
    left, right, top, bottom = template_global_margins(templates)

    if max_images is not None:
        image_names = image_names[: min(int(max_images), len(image_names))]

    rows = []
    templates64 = np.asarray(templates, np.int64)

    for name in image_names:
        integ = cache.get(name)
        H, W = integ.H, integ.W
        x_lo = left
        x_hi = (W - 1) - right
        y_lo = top
        y_hi = (H - 1) - bottom
        if x_lo > x_hi or y_lo > y_hi:
            continue

        ii_b = np.asarray(integ.ii_b, np.float64)
        ii_g = np.asarray(integ.ii_g, np.float64)
        ii_r = np.asarray(integ.ii_r, np.float64)
        yhat_patch = predict_lasso_yhat_valid(
            ii_b, ii_g, ii_r,
            templates64,
            coef,
            float(intercept),
            int(x_lo), int(x_hi), int(y_lo), int(y_hi),
        )

        gt = ann.get(os.path.basename(name), [])

        for thr in thr_list:
            mask = (yhat_patch >= float(thr)).astype(np.uint8)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

            comps: List[Tuple[int, Box, float]] = []  # (area, box, score)
            for k in range(1, n):
                x, y, w, h, area = stats[k]
                x1 = int(x_lo + x)
                y1 = int(y_lo + y)
                x2 = int(x1 + w)
                y2 = int(y1 + h)
                comp = (labels == k)
                score = float(yhat_patch[comp].max()) if comp.any() else float(thr)
                comps.append((int(area), Box(x1, y1, x2, y2), score))
            comps.sort(key=lambda t: t[2], reverse=True)

            for min_area in min_area_list:
                ma = int(min_area)
                pred = [(b, s) for (a, b, s) in comps if a >= ma]
                tp, fp, fn = eval_image_iou_greedy(pred, gt, iou_thr=float(iou_thr))
                rows.append((name, float(thr), ma, tp, fp, fn, len(gt), len(pred)))

    if not rows:
        raise ValueError("No evaluation rows produced (check images / margins / model).")

    df = pd.DataFrame(rows, columns=["image", "thr", "min_area", "tp", "fp", "fn", "n_gt", "n_pred"])
    agg = df.groupby(["thr", "min_area"]).sum(numeric_only=True).reset_index()
    agg["precision"] = agg["tp"] / (agg["tp"] + agg["fp"] + 1e-12)
    agg["recall"] = agg["tp"] / (agg["tp"] + agg["fn"] + 1e-12)
    agg["f1"] = 2 * agg["precision"] * agg["recall"] / (agg["precision"] + agg["recall"] + 1e-12)
    return agg


def tune_on_valid_then_test():
    """Tune detection params on valid set, then evaluate on test with chosen params."""
    lasso_dir = "lasso_result"
    coef, intercept = load_lasso_params(lasso_dir)

    _, templates = get_default_templates()
    D_expected = 3 * int(templates.shape[0])
    if coef.shape[0] != D_expected:
        raise ValueError(
            f"coef dim mismatch: coef={coef.shape[0]} expected={D_expected} (templates={templates.shape[0]})"
        )

    # datasets
    valid_csv = "valid/_annotations.csv"
    valid_root = "valid"
    test_csv = "test/_annotations.csv"
    test_root = "test"

    # detection + evaluation params (tune thr/min_area on valid)
    iou_thr = 0.5
    thr_list = np.array([0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50], dtype=np.float32)
    min_area_list = np.array([10, 25, 50, 100], dtype=np.int32)
    max_images_valid = None
    max_images_test = None

    if not os.path.exists(valid_csv) or not os.path.exists(test_csv):
        raise FileNotFoundError(
            f"Need both valid/test annotations. Missing: "
            f"valid={valid_csv if os.path.exists(valid_csv) else 'NOT FOUND'}, "
            f"test={test_csv if os.path.exists(test_csv) else 'NOT FOUND'}"
        )

    print("=== Tuning on valid ===")
    valid_agg = eval_detection_grid(
        ann_csv=valid_csv,
        img_root=valid_root,
        coef=coef,
        intercept=float(intercept),
        templates=templates,
        iou_thr=float(iou_thr),
        thr_list=thr_list,
        min_area_list=min_area_list,
        max_images=max_images_valid,
    )
    best = valid_agg.sort_values(["f1", "precision", "recall"], ascending=[False, False, False]).iloc[0]
    best_thr = float(best["thr"])
    best_min_area = int(best["min_area"])
    print("best(valid):", {"thr": best_thr, "min_area": best_min_area, "f1": float(best["f1"])})

    out_valid = os.path.join(lasso_dir, "detect_tune_valid_grid.csv")
    valid_agg.to_csv(out_valid, index=False)
    print("saved:", out_valid)

    print("=== Evaluating on test with tuned params ===")
    test_agg = eval_detection_grid(
        ann_csv=test_csv,
        img_root=test_root,
        coef=coef,
        intercept=float(intercept),
        templates=templates,
        iou_thr=float(iou_thr),
        thr_list=np.array([best_thr], dtype=np.float32),
        min_area_list=np.array([best_min_area], dtype=np.int32),
        max_images=max_images_test,
    )
    print(test_agg[["thr", "min_area", "tp", "fp", "fn", "precision", "recall", "f1"]].to_string(index=False))

    out_test = os.path.join(lasso_dir, "detect_eval_test_tuned.csv")
    test_agg.to_csv(out_test, index=False)
    print("saved:", out_test)


def detect_eval():
    """Legacy quick eval (train only). For proper workflow use tune_on_valid_then_test()."""
    ann_csv = "train/_annotations.csv"
    img_root = "train"
    lasso_dir = "lasso_result"

    coef, intercept = load_lasso_params(lasso_dir)
    _, templates = get_default_templates()
    D_expected = 3 * int(templates.shape[0])
    if coef.shape[0] != D_expected:
        raise ValueError(
            f"coef dim mismatch: coef={coef.shape[0]} expected={D_expected} (templates={templates.shape[0]})"
        )

    iou_thr = 0.5
    thr_list = np.array([0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50], dtype=np.float32)
    min_area_list = np.array([25], dtype=np.int32)
    max_images = 20

    agg = eval_detection_grid(
        ann_csv=ann_csv,
        img_root=img_root,
        coef=coef,
        intercept=float(intercept),
        templates=templates,
        iou_thr=float(iou_thr),
        thr_list=thr_list,
        min_area_list=min_area_list,
        max_images=max_images,
    )

    print("=== Detection eval (train, threshold -> connected components -> boxes) ===")
    print(f"images<= {max_images} iou_thr={iou_thr} min_area={int(min_area_list[0])}")
    print(agg[["thr", "min_area", "tp", "fp", "fn", "precision", "recall", "f1"]].to_string(index=False))

    out_csv = os.path.join(lasso_dir, "detect_eval_train_grid.csv")
    agg.to_csv(out_csv, index=False)
    print("saved:", out_csv)

    
    
if __name__ == "__main__":
    print('main')
    exec_build_dataset_memmap()
    all_lasso()

    detect_eval()
    
    tune_on_valid_then_test()
    tune_lgbm_lasso_features_on_valid_then_test()    
