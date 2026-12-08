# Effect of the fine-tuning set size: evaluates the models trained on nested subsets of n images
# (same hyperparameters and ~25 000 iterations each) and plots AbsRel, RMSE and delta1 against n
import matplotlib.pyplot as plt

# eval_metric first: it imports train_kitti, which sets up sys.path for metric_depth
from eval_metric import RESULTS_DIR, ROOT, evaluate

CHECKPOINTS = {
    1000: ROOT / 'agustin_depth_anything_v2' / 'checkpoints_n1000' / 'latest.pth',
    2500: ROOT / 'agustin_depth_anything_v2' / 'checkpoints_n2500' / 'latest.pth',
    4988: ROOT / 'agustin_depth_anything_v2' / 'checkpoints' / 'latest.pth',  # Part 2 model (all 4988 images)
}
OFFICIAL = ROOT / 'Depth-Anything-V2' / 'metric_depth' / 'checkpoints' / 'depth_anything_v2_metric_vkitti_vits.pth'


def main():
    # evaluate() returns (per-image means, per-range metrics); only the means are used here
    means = {n: evaluate(path)[0] for n, path in CHECKPOINTS.items()}
    official = evaluate(OFFICIAL)[0]

    table = [r'\begin{tabular}{rccc}', r'\hline',
             r'$n$ imágenes & AbsRel $\downarrow$ & RMSE (m) $\downarrow$ & $\delta_1$ $\uparrow$ \\', r'\hline']
    for n, m in means.items():
        table.append(f'{n} & {m["abs_rel"]:.3f} & {m["rmse"]:.3f} & {m["d1"]:.3f}' + r' \\')
    table += [r'\hline', f'Oficial (Virtual KITTI 2) & {official["abs_rel"]:.3f} & {official["rmse"]:.3f} & '
              f'{official["d1"]:.3f}' + r' \\', r'\hline', r'\end{tabular}']
    (RESULTS_DIR / 'size_effect.tex').write_text('\n'.join(table) + '\n', encoding='utf-8')

    # One panel per metric: my models vs n, the official model as a dashed reference line
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    sizes = list(means)
    for ax, (key, label) in zip(axes, [('abs_rel', 'AbsRel ↓'), ('rmse', 'RMSE (m) ↓'), ('d1', 'δ1 ↑')]):
        ax.plot(sizes, [means[n][key] for n in sizes], 'o-', color='#257de0', linewidth=2, markersize=8,
                label='Propio (KITTI real)')
        ax.axhline(official[key], color='#f47230', linestyle='--', linewidth=2, label='Oficial (Virtual KITTI 2)')
        ax.set_xticks(sizes)
        ax.set_xlabel('Imágenes de fine-tuning (n)')
        ax.set_title(label)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / 'size_effect.png', dpi=200)


if __name__ == '__main__':
    main()
