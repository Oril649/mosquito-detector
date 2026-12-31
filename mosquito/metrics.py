"""How good is a detector? Small helper functions without any machine-learning library."""
import numpy as np

NEEDED_IN_A_ROW = 3          # an alarm needs three positive decisions in a row (about 1.5 s)


def auc(scores, labels):
    """Chance that a random mosquito window scores higher than a random background window."""
    scores, labels = np.asarray(scores), np.asarray(labels).astype(bool)
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]            # equal scores share a rank
    n = labels.sum()
    return (ranks[labels].sum() - n * (n + 1) / 2) / (n * (len(labels) - n))


def threshold_for(scores_by_source, false_positive_rate):
    """Lowest threshold whose false-positive rate, averaged over the sources, is small enough."""
    candidates = np.unique(np.concatenate(list(scores_by_source.values())))
    sources = [np.sort(s) for s in scores_by_source.values()]
    rate = np.mean([1 - np.searchsorted(s, candidates, side="right") / len(s) for s in sources], axis=0)
    return float(candidates[np.argmax(rate <= false_positive_rate + 1e-9)])


def count_alarms(positive):
    """Alarms in one recording. One long alarm counts once."""
    alarms = run = 0
    for p in positive:
        run = run + 1 if p else 0
        alarms += run == NEEDED_IN_A_ROW
    return alarms


def session_interval(values_by_session, rounds=1000, seed=0):
    """95% range of the average when whole sessions are drawn again at random."""
    rng = np.random.default_rng(seed)
    sums = np.array([(np.sum(v), len(v)) for v in values_by_session.values()], float)
    picks = rng.integers(0, len(sums), (rounds, len(sums)))
    totals = sums[picks].sum(axis=1)
    return [float(v) for v in np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5])]
