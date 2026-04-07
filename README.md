# physics-informed-ml


Physics-Informed Neural Networks (PINNs) をはじめとする、物理情報を組み込んだ機械学習手法の実装集です。PyTorch で実装しています。

物理モデルとデータ駆動モデルの融合に関する実験をまとめていきます。

---

## 実装一覧

| # | 問題 | 物理 | 手法 | 記事 |
|---|------|------|------|------|
| 01 | 1自由度 減衰振動 | バネマスダンパー系（ODE） | PINNs | [Qiita →](https://qiita.com/udi_/items/78582be0051d613b92e4) |

---

## モチベーション

データ駆動なモデルは、物理系をブラックボックスとして扱います。しかし実際の産業現場では、測定データが少ない・ノイズが多いというケースがほとんどです。データだけに頼ると過学習したり、物理的にありえない予測を返すことがあります。

Physics-Informed ML は、支配方程式（ODE・PDE・保存則など）を損失関数に直接組み込むことでこの問題に対処します。観測データへの適合と物理法則の遵守を同時に最適化することで、データが少ない領域でも物理的に整合した予測が得られます。

---

## リポジトリ構成

```
physics-informed-ml/
│
├── pinns/                            # コアパッケージ
│   ├── models/
│   │   └── pinn_base.py              # PhysicsInformedNNs クラス
│   ├── physics/
│   │   └── mass_spring_damper.py     # 有限差分法ソルバー・理論解
│   └── utils/
│       └── early_stopping.py
│
├── experiments/
│    └── training.py                  # 学習スクリプト
```

---

## 実験 01 — 1自由度 減衰振動

**問題設定**　バネマスダンパー系の運動方程式:

$$m\ddot{x} + c\dot{x} + kx = 0$$

**課題**　観測点がわずか5点しか得られない状況を想定します。通常のニューラルネットワークでは、5点のスパースなデータから正しい軌道を復元できません。PINNs は ODE の残差を損失に加えることで解を正則化し、10,000 個のコロケーション点を通じて方程式を満たすよう学習します。

**結果**　PINNs は全時間領域にわたって正しい減衰正弦波を復元できます。純粋なデータ駆動モデルでは不可能な結果です。

実装の詳細・コード・図については [Qiita記事](https://qiita.com/udi_/items/78582be0051d613b92e4) を参照してください。

---

## 手法の概要

**損失関数**

$$\mathcal{L} = \mathcal{L}_\text{data} + \lambda \, \mathcal{L}_\text{physics}$$

| 項 | 意味 |
|----|------|
| $\mathcal{L}_\text{data}$ | 観測データとの MSE |
| $\mathcal{L}_\text{physics}$ | コロケーション点での ODE 残差の MSE |
| $\lambda$ | 重み係数（問題ごとに調整） |

微分（$\dot{x}$, $\ddot{x}$）は `torch.autograd.grad` で自動微分により計算するため、損失関数内で有限差分近似は不要です。

---
---

## 動作環境

| パッケージ | バージョン |
|-----------|-----------|
| Python | ≥ 3.10 |
| PyTorch | ≥ 2.0 |
| NumPy | ≥ 1.24 |
| Matplotlib | ≥ 3.7 |
| PyYAML | ≥ 6.0 |

---

## 参考文献

- Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. *Journal of Computational Physics*, 378, 686–707.
- [insightedge テックブログ — PINNs: バネマスダンパー系（TensorFlow実装）](https://techblog.insightedge.jp/entry/pinns-mass-spring-damper)（実験01の参考元）

---
