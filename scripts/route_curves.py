# Distance curves for the stitch route (Arm B policies) from route_surrol_combined_episodes.csv
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
CSV = sys.argv[1]; OUT = sys.argv[2]
d = pd.read_csv(CSV); d['pt'] = d.ep % 4 + 1                    # ep = route*4 + point; final = distance to the stitch point after its 10 steps
M = [('In-house only', 'In-house only', '#2a78d6', '-'), ('SurgVIL fixed lambda=0.5', 'SurgVIL fixed weight', '#eb6834', '-'),
     ('Confidence-weighted (ours)', 'Confidence weighted (ours)', '#1baf7a', '-'), ('Hard filter top 70%', 'Hard filter top 70%', '#eda100', '-'),
     ('Oracle weights (upper bound)', 'Oracle weights (upper bound)', '#e87ba4', '--'), ('Clean video labels (upper bound)', 'Clean video labels (upper bound)', '#008300', '--')]
X = np.linspace(0, 6, 61)
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8))
for key, lab, col, ls in M:
    f = d[d.method == key].final.values
    ax[0].plot(X, [(f <= x).mean() * 100 for x in X], color=col, ls=ls, lw=2, label=lab)
    g = d[d.method == key].groupby('pt').final.mean(); ax[1].plot(g.index, g.values, color=col, ls=ls, lw=2, marker='o', ms=5, label=lab)
ax[0].axvline(5, color='#52514e', lw=1, ls=':'); ax[0].text(5.05, 4, 'success = within 5 mm', fontsize=9, color='#52514e')
ax[0].set_xlabel('distance to the stitch point after its 10 steps (mm)'); ax[0].set_ylabel('% of stitch points that are this close or closer'); ax[0].set_ylim(0, 102); ax[0].set_xlim(0, 6)
ax[0].set_title('How close the tool gets (higher and further left is better)', fontsize=11)
ax[1].set_xlabel('stitch point (1 to 4)'); ax[1].set_ylabel('mean distance to the point after its 10 steps (mm)'); ax[1].set_xticks([1, 2, 3, 4]); ax[1].set_yscale('log')
ax[1].set_yticks([1, 2, 5, 10, 20]); ax[1].set_yticklabels(['1', '2', '5', '10', '20']); ax[1].set_title('Does the error build up along the route? (lower is better, log scale)', fontsize=11)
for a in ax: a.spines[['top', 'right']].set_visible(False); a.grid(alpha=0.25, lw=0.6)
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=9.5); fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(OUT + '/stitch_route_distance_curves.png', dpi=200); print('saved figure')
# table: share within 1..5 mm, mean distance, and the 8 rounds (mean and range) -- the rounds reuse the same routes, so they are not independent
rows = []
for key, lab, col, ls in M:
    s = d[d.method == key]; r = {'method': lab}
    for x in (1, 2, 3, 4, 5): r['within %d mm (%%)' % x] = round((s.final <= x).mean() * 100, 1)
    r['mean distance (mm)'] = round(s.final.mean(), 2)
    pr = s.groupby('rnd').final.agg(w5=lambda v: (v <= 5).mean() * 100, w2=lambda v: (v <= 2).mean() * 100, mean='mean')
    r['within 2 mm, 8 rounds min to max (%)'] = '%.0f to %.0f' % (pr.w2.min(), pr.w2.max()); r['mean distance, 8 rounds min to max (mm)'] = '%.2f to %.2f' % (pr['mean'].min(), pr['mean'].max())
    rows.append(r)
T = pd.DataFrame(rows); T.to_csv(OUT + '/stitch_route_distance_table.csv', index=False); print(T.to_string(index=False))
# rounds where confidence weighted beat the fixed weight (same 8 rounds, same routes)
C = d[d.method == 'Confidence-weighted (ours)'].groupby('rnd').final; F = d[d.method == 'SurgVIL fixed lambda=0.5'].groupby('rnd').final
mc, mf = C.mean(), F.mean(); w2c, w2f = C.apply(lambda v: (v <= 2).mean()), F.apply(lambda v: (v <= 2).mean())
print('\nconfidence weighted vs fixed weight, per round (8 rounds):')
print('  lower mean distance in %d of 8 rounds (tie %d); more points within 2 mm in %d of 8 (tie %d)' % ((mc < mf).sum(), (mc == mf).sum(), (w2c > w2f).sum(), (w2c == w2f).sum()))
print('  average difference in mean distance: %.2f mm (confidence minus fixed, negative = confidence better)' % (mc - mf).mean())
