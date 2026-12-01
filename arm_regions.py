"""Left / right arm regions from the combined SAM wearer mask, no tracking.

Each arm comes into the picture through the image border (the shoulder is behind the camera): walking the border (left edge
top -> bottom, bottom edge left -> right, right edge bottom -> top), each arm is one run of mask pixels.  Two runs: the one
met first is the LEFT arm (it stays so when the forearms cross: only the entry decides).  One run: the side of the projected
Rokoko elbow nearest to it, else the image half.  Every mask pixel then goes to the entry it is nearest to ALONG the mask
(geodesic), so a hand belongs to the arm it hangs on and clasped hands are split where they meet.
Tip of an arm = its pixels farthest along the mask from its entry (where the hand is, also when the hand / glove itself is
not in the mask); direction = from the region TIP_BACK work px before the tip to the tip.
"""
import cv2
import numpy as np
from skimage.graph import MCP_Geometric

DS, MIN_RUN, GAP, TIP_BACK = 2, 4, 3, 15          # work at 1/(4*DS) of full res; runs / tip in work px


def border_path(h, w):
    left = [(y, 0) for y in range(h)]
    bottom = [(h - 1, x) for x in range(1, w)]
    right = [(y, w - 1) for y in range(h - 2, -1, -1)]
    return np.array(left + bottom + right)


def regions(wm, elbows=None):
    """wm (h, w) bool wearer mask at 1/4 res; elbows (2, 2) projected Rokoko left / right elbow, full-res px (nan ok).
    -> lab (h // DS, w // DS) int8: -1 no arm, 0 left, 1 right; tips (2, 2) and dirs (2, 2) full-res px / unit (nan = none)."""
    m = cv2.resize(wm.astype(np.uint8), (wm.shape[1] // DS, wm.shape[0] // DS), interpolation=cv2.INTER_NEAREST) > 0
    h, w = m.shape
    lab = np.full((h, w), -1, np.int8)
    tips, dirs = np.full((2, 2), np.nan), np.full((2, 2), np.nan)
    if not m.any():
        return lab, tips, dirs
    path = border_path(h, w)
    on = m[path[:, 0], path[:, 1]]
    idx = np.flatnonzero(on)
    if not len(idx):
        return lab, tips, dirs                                                # arm piece not touching the border: no side
    cuts = np.flatnonzero(np.diff(idx) > GAP)
    runs = [r for r in np.split(idx, cuts + 1) if len(r) >= MIN_RUN]
    if not runs:
        return lab, tips, dirs
    runs = sorted(sorted(runs, key=len)[-2:], key=lambda r: r[0])
    if len(runs) == 2:
        sides = [0, 1]
    else:
        c = path[runs[0]].mean(0)[::-1] * 4 * DS                                # (x, y) full res
        if elbows is not None and np.isfinite(elbows).all():
            sides = [int(np.argmin(np.linalg.norm(elbows - c, axis=1)))]
        else:
            sides = [int(c[0] > w * 2 * DS)]
    cost = np.where(m, 1.0, np.inf)
    D = []
    for r in runs:
        d, _ = MCP_Geometric(cost).find_costs([tuple(p) for p in path[r]])
        D.append(d)
    if len(D) == 1:
        lab[np.isfinite(D[0])] = sides[0]
    else:
        best = np.argmin(np.stack(D), 0)
        reach = np.isfinite(np.stack(D)).any(0)
        lab[reach] = np.array(sides, np.int8)[best[reach]]
    for d, sd in zip(D, sides):
        own = np.where((lab == sd) & np.isfinite(d), d, -1.0)
        if own.max() <= 0:
            continue
        far = own >= own.max() - 2
        tip = np.argwhere(far).mean(0)
        back = np.argwhere((own >= own.max() - TIP_BACK - 3) & (own <= own.max() - TIP_BACK + 3))
        tips[sd] = (tip[::-1] + 0.5) * 4 * DS
        if len(back):
            v = tip - back.mean(0)
            if np.linalg.norm(v) > 0:
                dirs[sd] = v[::-1] / np.linalg.norm(v)
    return lab, tips, dirs


def up(lab, shape):
    """Region labels back to the 1/4-res mask grid."""
    return cv2.resize(lab, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)


if __name__ == "__main__":                                                   # self-check
    wm = np.zeros((360, 480), bool)
    wm[200:360, 60:100] = True                                                # left arm from the bottom-left
    wm[200:360, 380:420] = True                                               # right arm from the bottom-right
    wm[200:220, 100:380] = True                                               # forearms meet (clasped hands)
    L, T, _ = regions(wm)
    L = up(L, wm.shape)
    assert L[300, 80] == 0 and L[300, 400] == 1 and L[210, 150] == 0 and L[210, 330] == 1
    X = np.zeros((360, 480), bool)                                            # crossed: left arm reaches to the right side
    for t in np.linspace(0, 1, 400):
        y, x1, x2 = int(359 - 250 * t), int(60 + 330 * t), int(420 - 330 * t)
        X[max(y - 8, 0):y + 8, max(x1 - 8, 0):x1 + 8] = True
        X[max(y - 8, 0):y + 8, max(x2 - 8, 0):x2 + 8] = True
    L = up(regions(X)[0], X.shape)
    assert L[355, 62] == 0 and L[355, 418] == 1
    one = np.zeros((360, 480), bool)
    one[150:360, 400:440] = True                                              # one arm, Rokoko elbow on the right
    L, T, Dr = regions(one, np.array([[300., 1200.], [1700., 1200.]]))
    assert up(L, one.shape)[300, 420] == 1
    assert abs(T[1, 1] - 600) < 40 and Dr[1, 1] < -0.9                       # tip at the top end, pointing up
    print("ok")
