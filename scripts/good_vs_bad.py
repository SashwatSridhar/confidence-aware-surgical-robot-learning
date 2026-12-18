# Good vs bad actions, using per_action_table.csv (one row per video action; robot truth only used AFTER the prediction)
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
CSV, OUT = sys.argv[1], sys.argv[2]
d = pd.read_csv(CSV); SIG = ['flow_disagree_med', 'flow_disagree_tip', 'jerk', 'rigidity', 'scale_jump', 'depth_change', 'log_size', 'track_motion_px', 'flow_motion_px', 'sharpness', 'border_dist', 'tool_proximity']
seen = d[(d.version == 'A') & (d.group == 'seen_scene')]; new = d[(d.version == 'A') & (d.group == 'new_scene')]; newB = d[(d.version == 'B') & (d.group == 'new_scene')]
P = lambda x: '%.1f' % x

print('=== 1. HOW MANY ACTIONS WERE GOOD (within 1 mm of the robot) ===')
for name, g in [('seen scenes', seen), ('new scene, version A', new), ('new scene A, PSM1', new[new.tool == 'PSM1']), ('new scene A, PSM3', new[new.tool == 'PSM3']), ('new scene, version B', newB)]:
    print('%-24s actions %6d | correct %s%% | typical error of the wrong ones %.2f mm' % (name, len(g), P(g.correct.mean() * 100), g[g.correct == 0].error_mm.median()))

print('\n=== 2. WHICH SIGNALS SEPARATE GOOD FROM BAD (round 0, every action counted once) ===')
print('For each signal: sort the actions by that signal, take the lowest 20% and the highest 20%, and look at how often each group was correct.')
print('PSM1 and PSM3 are sorted separately, because the two tools have very different accuracy and some signals (like distance to the image border) mostly tell the tools apart.')
def quint(g, s):
    q = pd.qcut(g[s].rank(method='first'), 5, labels=False); return g.correct[q == 0].mean() * 100, g.correct[q == 4].mean() * 100
def quint_tools(g, s):
    r = [quint(g[g.tool == t], s) for t in ('PSM1', 'PSM3')]; return np.mean([x[0] for x in r]), np.mean([x[1] for x in r])
groups = [('seen', seen, None), ('newP1', new, 'PSM1'), ('newP3', new, 'PSM3')]
rows = []
for s in SIG:
    r = {'signal': s}
    for name, g, tool in groups:
        f = (lambda x: quint_tools(x, s)) if tool is None else (lambda x: quint(x[x.tool == tool], s))
        lo, hi = f(g[g['round'] == 0]); r[name + '_low20_correct'] = lo; r[name + '_high20_correct'] = hi; r[name + '_spread'] = hi - lo
        sp = np.array([(lambda a: a[1] - a[0])(f(g[g['round'] == k])) for k in range(8)]); r[name + '_same_direction_rounds'] = int(max((sp > 0).sum(), (sp < 0).sum()))
    r['median_if_correct(seen)'] = seen[seen.correct == 1][s].median(); r['median_if_wrong(seen)'] = seen[seen.correct == 0][s].median()
    rows.append(r)
T = pd.DataFrame(rows).sort_values('seen_spread', key=abs, ascending=False); T.round(2).to_csv(OUT + '/signal_good_vs_bad.csv', index=False)
print('%-20s | seen scenes (both tools): lowest 20%% -> highest 20%% correct | new scene PSM1 | new scene PSM3' % '')
for _, r in T.iterrows():
    print('%-20s | %5.1f%% -> %5.1f%% (%+5.1f, %d/8 rounds same sign) | %5.1f%% -> %5.1f%% (%+5.1f, %d/8) | %5.1f%% -> %5.1f%% (%+5.1f, %d/8)' % (r.signal, r.seen_low20_correct, r.seen_high20_correct, r.seen_spread, r.seen_same_direction_rounds, r.newP1_low20_correct, r.newP1_high20_correct, r.newP1_spread, r.newP1_same_direction_rounds, r.newP3_low20_correct, r.newP3_high20_correct, r.newP3_spread, r.newP3_same_direction_rounds))

print('\n=== 3. WHEN THE SYSTEM SAID HIGH CONFIDENCE BUT WAS WRONG ===')
for name, g in [('seen scenes', seen), ('new scene A, PSM1', new[new.tool == 'PSM1']), ('new scene A, PSM3', new[new.tool == 'PSM3'])]:
    h = g[g.level == 'High']; w = h[h.correct == 0]
    rel = (w.error_mm / w.true_motion_mm.clip(lower=0.05)).median() * 100
    print('%-20s High %5d | wrong %5d (%s%%) | wrong ones: median error %.2f mm (limit 1.0), %s%% are under 2 mm, error is about %.0f%% of the real move' % (name, len(h), len(w), P(len(w) / max(len(h), 1) * 100), w.error_mm.median(), P((w.error_mm < 2).mean() * 100), rel))
h = new[new.level == 'High']; print('High confidence, new scene A: the signals look the same for right and wrong actions? (median right vs wrong)')
for s in SIG:
    a, b = h[h.correct == 1][s].median(), h[h.correct == 0][s].median(); print('   %-20s right %8.3f | wrong %8.3f' % (s, a, b))

print('\n=== 4. THE ONE EXTRA METRIC: AVERAGE CONFIDENCE GAP ===')
print('Defined before running: for High, Medium and Low separately take |average predicted confidence - share actually correct|, then average the three weighted by how many actions each has. In percentage points. Lower is better. 0 = the stated confidence is exactly right.')
def gap(g):
    t = g.groupby('level').agg(n=('correct', 'size'), p=('confidence', 'mean'), a=('correct', 'mean')); return float(((t.p - t.a).abs() * t.n).sum() / t.n.sum() * 100), float((g.confidence.mean() - g.correct.mean()) * 100)
rows = []
for name, g in [('seen scenes', seen), ('new scene A', new), ('new scene A, PSM1', new[new.tool == 'PSM1']), ('new scene A, PSM3', new[new.tool == 'PSM3']), ('new scene B (no robot data)', newB)]:
    per = [gap(g[g['round'] == k]) for k in range(8)]; a = np.array(per); allg = gap(g)
    hi = [(x[x.level == 'High'].correct.mean() * 100) if (x.level == 'High').sum() else np.nan for x in [g[g['round'] == k] for k in range(8)]]
    rows.append({'condition': name, 'gap_pooled': allg[0], 'gap_8_rounds_mean': a[:, 0].mean(), 'gap_min': a[:, 0].min(), 'gap_max': a[:, 0].max(), 'overconfidence_pooled(pred-actual)': allg[1], 'high_correct_mean': np.nanmean(hi), 'high_correct_min': np.nanmin(hi), 'high_correct_max': np.nanmax(hi)})
G = pd.DataFrame(rows); G.round(1).to_csv(OUT + '/confidence_gap.csv', index=False)
for _, r in G.iterrows(): print('%-28s gap %4.1f pts (8 rounds: mean %4.1f, range %4.1f to %4.1f) | overall predicted minus correct %+5.1f | High group correct: mean %4.1f%%, range %3.0f%% to %3.0f%%' % (r.condition, r.gap_pooled, r.gap_8_rounds_mean, r.gap_min, r.gap_max, r['overconfidence_pooled(pred-actual)'], r.high_correct_mean, r.high_correct_min, r.high_correct_max))

# figure: lowest 20% vs highest 20% of each signal
fig, ax = plt.subplots(1, 3, figsize=(15, 5), sharey=True); order = list(T.signal)[::-1]
for a, (name, key) in zip(ax, [('Scenes the model was trained on (both tools)', 'seen'), ('New scene, PSM1', 'newP1'), ('New scene, PSM3', 'newP3')]):
    for i, s in enumerate(order):
        r = T[T.signal == s].iloc[0]; lo, hi = r[key + '_low20_correct'], r[key + '_high20_correct']
        a.plot([lo, hi], [i, i], color='#8a8984', lw=2, zorder=1); a.scatter([lo], [i], color='#2a78d6', s=55, zorder=2, label='lowest 20% of the signal' if i == 0 else None); a.scatter([hi], [i], color='#eb6834', s=55, zorder=2, marker='s', label='highest 20% of the signal' if i == 0 else None)
    a.set_yticks(range(len(order))); a.set_yticklabels(order); a.set_xlabel('% of actions that were correct'); a.set_title(name, fontsize=11); a.grid(axis='x', alpha=0.25); a.spines[['top', 'right']].set_visible(False); a.set_xlim(0, 100)
ax[0].legend(loc='lower left', frameon=False, fontsize=9); fig.tight_layout(); fig.savefig(OUT + '/signal_good_vs_bad.png', dpi=200); print('\nsaved figure')
