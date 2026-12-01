"""可学习 ρ 的初值扫描：ρ 初值 0.3 / 0.5 / 0.7 / 0.9 各训一个模型，依次跑完，每个模型一个文件夹（论文 Table IX）。

    python run_rho_sweep.py --dataset /path/to/data --output /path/to/experiments
    python run_rho_sweep.py --dataset ... --output ... --inits 0.3 0.9      # 只跑其中几个
    其余参数原样传给 train.py，例如 --epochs 200 --batch_size 4

输出：
    <output>/rho_init_0.3/   checkpoints/、samples/、rho_log.jsonl（每个 epoch 每个 block 的 ρ）、train.log
    <output>/rho_init_0.5/、rho_init_0.7/、rho_init_0.9/   同上
中断后重新运行同一条命令：已有 epoch_<epochs>.pth 的跳过，只有 latest.pth 的从断点续训，其余从头开始。
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    ap.add_argument('--inits', type=float, nargs='+', default=[0.3, 0.5, 0.7, 0.9])
    ap.add_argument('--epochs', type=int, default=200)
    args, rest = ap.parse_known_args()   # 其余参数（--dataset 等）原样传下去

    for rho in args.inits:
        out = os.path.join(args.output, f'rho_init_{rho}')
        ckpt = os.path.join(out, 'checkpoints')
        if os.path.exists(os.path.join(ckpt, f'epoch_{args.epochs}.pth')):
            print(f'[跳过] ρ 初值 {rho}：已训练完成（{out}）')
            continue
        os.makedirs(out, exist_ok=True)
        cmd = [sys.executable, '-u', os.path.join(HERE, 'train.py'),
               '--learn_rho', '--rho', str(rho),
               '--epochs', str(args.epochs), '--output', out] + rest
        if os.path.exists(os.path.join(ckpt, 'latest.pth')):
            cmd.append('--resume')
        print(f'\n[{time.strftime("%H:%M:%S")}] 开始 ρ 初值 {rho}\n  ' + ' '.join(cmd), flush=True)
        t0 = time.time()
        with open(os.path.join(out, 'train.log'), 'a', encoding='utf-8') as log:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding='utf-8', errors='replace', cwd=HERE)
            for line in p.stdout:          # 同时打印到屏幕和 train.log
                sys.stdout.write(line)
                log.write(line)
            p.wait()
        h = (time.time() - t0) / 3600
        if p.returncode != 0:
            sys.exit(f'[失败] ρ 初值 {rho} 退出码 {p.returncode}，见 {out}/train.log；修好后重跑本命令会从断点续上')
        print(f'[完成] ρ 初值 {rho}，用时 {h:.1f} h')

    print('\n全部完成。各 block 学到的 ρ 在 rho_init_*/rho_log.jsonl 的最后一行。')


if __name__ == '__main__':
    main()
