"""补查左右镜像、补充图库以及初查中相似度较高的跨组图对。"""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import ImageOps
from soil_model import rows as read


def extended_pairs(items, audit):
    cv2.setNumThreads(1)
    names = [r["id"] for r, _ in items]

    def desc(a, flip=False):
        im = ImageOps.contain(a, (430, 430)).convert("L")
        if flip:
            im = ImageOps.mirror(im)
        g = np.asarray(im)
        sift = cv2.SIFT_create(nfeatures=325, contrastThreshold=0.018)
        kp, d = sift.detectAndCompute(g, None)
        x = np.float32([p.pt for p in kp])
        d = d.astype(np.uint8) if d is not None else np.empty((0, 128), np.uint8)
        return x, d

    with ThreadPoolExecutor(4) as pool:
        ds = list(pool.map(lambda r: desc(r[1]), items))
    cand = read(audit / "visual_nearest.csv")
    pos = {k: i for i, k in enumerate(names)}
    pairs = [(pos[r["a"]], pos[r["b"]]) for r in cand] + [
        (pos[a], pos[b])
        for a, b in [
            ("B22", "EB013a"),
            ("L19", "EL111"),
            ("L15", "EL066"),
            ("Y09", "EY004"),
            ("EB100", "EB113"),
            ("EL134", "EL238"),
        ]
    ]
    pairs = set((max(i, j), min(i, j)) for i, j in pairs)

    def run(i):
        out = []
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        for flip in [True, False]:
            a, d = desc(items[i][1], True) if flip else ds[i]
            for j, (b, e) in enumerate(ds[:i]):
                if not flip and names[i][0] != "H" and (i, j) not in pairs:
                    continue
                if len(d) < 2 or len(e) < 2:
                    continue
                good = [m for m, r in matcher.knnMatch(d, e, k=2) if m.distance < 0.78 * r.distance]
                if len(good) < 6:
                    continue
                x = np.float32([a[m.queryIdx] for m in good])
                y = np.float32([b[m.trainIdx] for m in good])
                aff, mask = cv2.estimateAffinePartial2D(x, y, ransacReprojThreshold=3.2)
                if aff is None:
                    continue
                nin = int(mask.sum())
                scale = float(np.linalg.norm(aff[:, 0]))
                area = float(cv2.contourArea(cv2.convexHull(x[mask[:, 0] > 0])))
                if nin >= 6 and 0.18 <= scale <= 5.5 and area > 55:
                    out.append(
                        dict(
                            a=names[j],
                            b=names[i],
                            flip=int(flip),
                            matches=len(good),
                            num=nin,
                            spread=round(area, 2),
                            scale=round(scale, 5),
                        )
                    )
        return out

    with ThreadPoolExecutor(4) as pool:
        res = [r for rows in pool.map(run, range(len(items) - 1, 0, -1)) for r in rows]
    return res
