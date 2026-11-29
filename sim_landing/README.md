# sim_landing — 段からの飛び降り（記録の再生で踏み切り＋着地だけ強化学習）

Isaac Lab のシミュレーションで、Go2 が段（0〜0.5 m）の上から前へ飛び降り、着地して止まるまでを行います。

- **しゃがみ → 溜め → 踏み切り**: 実機で記録した FrontJump（`../data/jump01_replay.npz`）を再生します。しゃがみは記録の1〜5倍の時間に引き伸ばせます（既定は3倍）。最下点での約0.8秒の静止（溜め）は、記録にもともと含まれています。
- **着地**: 4本の足が離れた瞬間に、強化学習の方策へ切り替えます。方策は、着地して立ち止まるまでだけを学習します。
- 方策の入力は、実機で得られるもの（IMU の角速度と重力方向、関節の角度と角速度、直前の行動、切り替えからの経過時間、段の高さ）の44次元です。

> シミュレーションのみの結果です。実機ではまだ試していません。また、踏み切りの記録は、現在の機体とは別の機体で取ったものです。

## 結果（`checkpoint/model_2749.pt`）

各高さ64回、行動のノイズなし、しゃがみ3倍（`checkpoint/eval_64envs.txt`）。

| 段の高さ | 成功（着地して1秒以上止まる） | 着地点（縁から） | 足にかかる最大の力 | 最大傾き |
|---|---|---|---|---|
| 0 m | 96.9% | 0.35 m | 487 N | 17° |
| 0.1 m | 98.4% | 0.42 m | 541 N | 22° |
| 0.2 m | 100% | 0.50 m | 675 N | 24° |
| 0.3 m | 100% | 0.56 m | 718 N | 26° |
| 0.4 m | 100% | 0.62 m | 793 N | 28° |
| 0.5 m | 100% | 0.67 m | 820 N | 30° |

着地の瞬間は、どの高さでも膝を含む全関節のトルクが上限（股・太もも 23.7 Nm、膝 45.43 Nm）に達しています。実機の膝のモーターとギアには負担が大きい点に注意してください。

1台だけで撮った動画は `videos/height_0p000.mp4` 〜 `height_0p500.mp4` にあります。

## 必要なもの

- Isaac Lab 2.x（Isaac Sim 5.x）の Docker イメージ（rsl-rl-lib 5.0.1）。以下では `isaac-lab-base:latest` として書きます。
- GPU（学習は RTX 4090 で約3時間、4096環境）

## 実行

リポジトリのルートを `/repo` としてマウントします。

```bash
lab() {
  docker run --rm --gpus all --network host \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e OMNI_KIT_ALLOW_ROOT=1 \
    -v "$PWD:/repo" \
    --entrypoint /workspace/isaaclab/isaaclab.sh isaac-lab-base:latest "$@"
}
```

```bash
# 1. 方策なしで記録の再生だけを確認（縁を越えて下に跳べるか）
lab -p /repo/sim_landing/check_land_replay.py --headless --out /repo/sim_landing/results/replay.json

# 2. 学習済みモデルを評価（高さごとに別プロセス。--num_envs 1 にすると1台だけの動画になる）
lab -p /repo/sim_landing/eval_land.py --checkpoint /repo/sim_landing/checkpoint/model_2749.pt \
  --heights 0,0.1,0.2,0.3,0.4,0.5 --num_envs 64 --headless --out /repo/sim_landing/results/eval.json

# 3. 学習（--task land のみ対応）
lab -p /repo/sim_landing/train_go2.py --task land --headless --num_envs 4096 \
  --max_iterations 3000 --run_name landing --log_root /repo/sim_landing/logs
```

学習は時間がかかるので、`docker run -d` で切り離して起動すると、端末を閉じても止まりません。

## 主な設定と、ハマった点

- **関節のアーマチュア 0.01**: Isaac Lab の Go2 モデルは関節のアーマチュアが 0 です。そのままゲイン60で明示的にトルクを計算すると、立っているだけで発振し、トルクが96%の時間で上限に張り付きます（Menagerie の Go2 と同じ 0.01 にすると直る）。
- **モーター上限**: 公式 URDF の値（股・太もも 23.7 Nm、膝 45.43 Nm）を使います。ただし膝の速度上限は、URDF の 15.70 rad/s ではなく 25 rad/s にしています（実機の記録で 20.6 rad/s 出ていたため）。
- **再生と着地の制御**: どちらも kp=60、kd=3 です。切り替えのとき、目標の姿勢は0.1秒かけて移します。
- **成功の条件**: 段の下の床で、傾き20°未満・高さ 0.32±0.06 m・速度 0.15 m/s 未満・角速度 0.5 rad/s 未満を1秒以上続けること。角速度の基準を0.3にすると、学習中の行動ノイズの揺れで満たせず、段の高さが上がらなかったため緩めました。
- `train_go2.py` は元の作業用リポジトリから持ってきたもので、`--task land` 以外の課題のファイルは含んでいません。
- 評価や再生確認のプロセスは、終了処理で止まることがあります。結果は終了前にファイルへ書き出してから `os._exit` で抜けるようにしてあります。
