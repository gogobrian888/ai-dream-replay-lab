# -*- coding: utf-8 -*-
"""
ai-dream 實驗：災難性遺忘 vs replay（「做夢」）劑量效應
重現 writing-factory/papers/ai-dream.md §4 的驗證記錄表。
需求：numpy（無其他依賴）。執行：python ai_dream_experiment.py
"""
import numpy as np, json, datetime

D = 20

def make_w(seed, lo, hi):
    rng = np.random.default_rng(seed)
    w = np.zeros(D)
    w[lo:hi] = rng.choice([-1.0, 1.0], size=hi - lo)
    return w

def make_data(w, n, seed):
    rng = np.random.default_rng(seed + 9999)
    X = rng.choice([-1.0, 1.0], size=(n, D))
    y = np.sign(X @ w)
    y[y == 0] = 1.0
    return X, y

def acc(W, b, X, y):
    pred = np.sign(X @ W + b)
    pred[pred == 0] = 1
    return (pred == y).mean()

def train(X, y, W, b, epochs, lr=0.1, wd=1e-4, replay=None):
    Xb, yb = X, y
    if replay is not None and len(replay[0]) > 0:
        Xb = np.vstack([X, replay[0]])
        yb = np.concatenate([y, replay[1]])
    n = len(Xb)
    for _ in range(epochs):
        p = 1.0 / (1.0 + np.exp(-np.clip(Xb @ W + b, -30, 30)))
        W -= lr * (Xb.T @ (p - yb) / n + wd * W)
        b -= lr * (p - yb).mean()
    return W, b

def run(wA_lo, wB_lo, wB_hi, buffer, seed, epochs=300):
    """序列訓練：先學任務A，不重置權重直接學任務B；buffer=學B時混入的舊任務樣本數（replay）。"""
    wA = make_w(seed, wA_lo, wA_lo + 10)
    wB = make_w(seed + 1000, wB_lo, wB_hi)
    XA, yA = make_data(wA, 2000, seed)
    XAt, yAt = make_data(wA, 1000, seed + 2)
    XB, yB = make_data(wB, 2000, seed + 1)
    XBt, yBt = make_data(wB, 1000, seed + 3)
    W = np.zeros(D); b = 0.0
    W, b = train(XA, yA, W, b, epochs)          # 學任务A
    a0 = acc(W, b, XAt, yAt)
    replay = (XA[:buffer], yA[:buffer]) if buffer > 0 else None
    W, b = train(XB, yB, W, b, epochs, replay=replay)  # 學任务B（含replay）
    return a0, acc(W, b, XAt, yAt), acc(W, b, XBt, yBt)

def joint(seed, epochs=600):
    """對照組：A+B 混合從頭聯合訓練。"""
    wA = make_w(seed, 0, 10); wB = make_w(seed + 1000, 5, 15)
    XA, yA = make_data(wA, 2000, seed); XB, yB = make_data(wB, 2000, seed + 1)
    XAt, yAt = make_data(wA, 1000, seed + 2); XBt, yBt = make_data(wB, 1000, seed + 3)
    X = np.vstack([XA, XB]); y = np.concatenate([yA, yB])
    W = np.zeros(D); b = 0.0
    W, b = train(X, y, W, b, epochs)
    return acc(W, b, XAt, yAt), acc(W, b, XBt, yBt)

if __name__ == "__main__":
    seeds = range(10)
    rows = []
    def show(name, f):
        rs = [f(s) for s in seeds]
        m = [np.mean([r[i] for r in rs]) for i in range(len(rs[0]))]
        sd = [np.std([r[i] for r in rs]) for i in range(len(rs[0]))]
        print(f"{name}: " + "  ".join(f"{v:.3f}±{s:.3f}" for v, s in zip(m, sd)))
        rows.append({"condition": name, "mean": [round(v, 3) for v in m], "std": [round(s, 3) for s in sd]})

    print("== 重疊任務 (A: dims 0-9, B: dims 5-14)：遺忘 vs replay 劑量 ==")
    for buf in [0, 500, 1000, 2000]:
        show(f"重疊 buffer={buf:4d}", lambda s, b=buf: run(0, 5, 15, b, s))
    print("== 不重疊任務 (A: dims 0-9, B: dims 10-19) ==")
    show("不重疊 buffer=   0", lambda s: run(0, 10, 20, 0, s))
    show("不重疊 buffer=1000", lambda s: run(0, 10, 20, 1000, s))
    print("== 聯合訓練上限 (A+B 混合從頭訓) ==")
    show("joint", joint)

    out = {"date": str(datetime.date.today()),
           "setup": "logistic regression d=20, 2000 train/1000 test per task, 300 epochs full-batch GD lr=0.1 wd=1e-4, 10 seeds",
           "rows": rows}
    with open("ai-dream-experiment-output.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("saved -> ai-dream-experiment-output.json")
