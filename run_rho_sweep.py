"""Initial-rho sweep for the learnable retention ratio (Table IX in the paper).

One model is trained for each initial rho (0.3 / 0.5 / 0.7 / 0.9), one after another,
each in its own directory.

    python run_rho_sweep.py --dataset /path/to/data --output /path/to/experiments
    python run_rho_sweep.py --dataset ... --output ... --inits 0.3 0.9      # only some values
    All other arguments are passed to train.py unchanged, e.g. --epochs 200 --batch_size 4

Output:
    <output>/rho_init_0.3/   checkpoints/, samples/, rho_log.jsonl (rho of every block per epoch), train.log
    <output>/rho_init_0.5/, rho_init_0.7/, rho_init_0.9/   same
Re-running the same command after an interruption skips finished runs (epoch_<epochs>.pth exists),
resumes runs that have latest.pth, and starts the others from scratch.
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
    args, rest = ap.parse_known_args()   # other arguments (--dataset etc.) go to train.py

    for rho in args.inits:
        out = os.path.join(args.output, f'rho_init_{rho}')
        ckpt = os.path.join(out, 'checkpoints')
        if os.path.exists(os.path.join(ckpt, f'epoch_{args.epochs}.pth')):
            print(f'[skip] initial rho {rho}: already trained ({out})')
            continue
        os.makedirs(out, exist_ok=True)
        cmd = [sys.executable, '-u', os.path.join(HERE, 'train.py'),
               '--learn_rho', '--rho', str(rho),
               '--epochs', str(args.epochs), '--output', out] + rest
        if os.path.exists(os.path.join(ckpt, 'latest.pth')):
            cmd.append('--resume')
        print(f'\n[{time.strftime("%H:%M:%S")}] start initial rho {rho}\n  ' + ' '.join(cmd), flush=True)
        t0 = time.time()
        with open(os.path.join(out, 'train.log'), 'a', encoding='utf-8') as log:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding='utf-8', errors='replace', cwd=HERE)
            for line in p.stdout:          # print to the screen and to train.log
                sys.stdout.write(line)
                log.write(line)
            p.wait()
        h = (time.time() - t0) / 3600
        if p.returncode != 0:
            sys.exit(f'[failed] initial rho {rho}, exit code {p.returncode}, see {out}/train.log; '
                     f're-running this command resumes from the last checkpoint')
        print(f'[done] initial rho {rho}, {h:.1f} h')

    print('\nAll done. The learned rho of every block is in the last line of rho_init_*/rho_log.jsonl.')


if __name__ == '__main__':
    main()
