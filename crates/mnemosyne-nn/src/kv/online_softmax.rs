//! Running softmax for causal attention over a stream of score tiles.

/// Softmax state of one query row (Milakov-Gimelshein online softmax).
///
/// The output row holds the unnormalized weighted sum until [`Self::finish`] divides it by the
/// accumulated weight. Every KV cache uses the same sequence of floating-point operations, so
/// the tile size is the only numerical difference between them.
#[derive(Debug, Clone, Copy)]
pub(super) struct OnlineSoftmax {
    max: f32,
    sum: f32,
    invalid: bool,
}

impl OnlineSoftmax {
    /// State before the first tile. The output row must be zero.
    pub(super) const fn new() -> Self {
        Self {
            max: f32::NEG_INFINITY,
            sum: 0.0,
            invalid: false,
        }
    }

    /// `true` once a score was NaN or `+inf`. Further tiles can be skipped.
    pub(super) const fn is_invalid(self) -> bool {
        self.invalid
    }

    /// Adds one tile of `scores`.
    ///
    /// `accumulate(i, weight, out_row)` is called in order for every nonzero weight and must add
    /// `weight * value[i]` to the row, now or before the next call to [`Self::absorb`].
    pub(super) fn absorb(
        &mut self,
        scores: &[f32],
        out_row: &mut [f32],
        mut accumulate: impl FnMut(usize, f32, &mut [f32]),
    ) {
        let mut tile_max = f32::NEG_INFINITY;
        for &s in scores {
            if s.is_nan() || s == f32::INFINITY {
                self.invalid = true;
            } else if s > tile_max {
                tile_max = s;
            }
        }
        if self.invalid || tile_max == f32::NEG_INFINITY {
            return;
        }
        let max = self.max.max(tile_max);
        if self.max != f32::NEG_INFINITY && tile_max > self.max {
            let alpha = (self.max - max).exp();
            self.sum *= alpha;
            for v in out_row.iter_mut() {
                *v *= alpha;
            }
        }
        let mut tile_sum = 0.0_f32;
        for (i, &s) in scores.iter().enumerate() {
            let w = (s - max).exp();
            if w == 0.0 {
                continue;
            }
            tile_sum += w;
            accumulate(i, w, out_row);
        }
        self.max = max;
        self.sum += tile_sum;
    }

    /// Normalizes the row: NaN after an invalid score, zero when no key had weight.
    pub(super) fn finish(self, out_row: &mut [f32]) {
        if self.invalid {
            out_row.fill(f32::NAN);
        } else if self.max == f32::NEG_INFINITY || self.sum == 0.0 {
            out_row.fill(0.0);
        } else {
            let inv = 1.0_f32 / self.sum;
            for v in out_row.iter_mut() {
                *v *= inv;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::OnlineSoftmax;

    fn attend(tiles: &[&[f32]], values: &[f32]) -> f32 {
        let mut out = [0.0_f32];
        let mut state = OnlineSoftmax::new();
        let mut start = 0;
        for scores in tiles {
            state.absorb(scores, &mut out, |i, w, row| {
                row[0] += w * values[start + i];
            });
            start += scores.len();
        }
        state.finish(&mut out);
        out[0]
    }

    #[test]
    fn tiles_match_a_direct_softmax() {
        let scores = [0.3_f32, -1.2, 2.5, 0.0, 3.1];
        let values = [1.0_f32, -2.0, 0.5, 4.0, -1.0];
        let total: f32 = scores.iter().map(|s| s.exp()).sum();
        let expected: f32 = scores
            .iter()
            .zip(&values)
            .map(|(s, v)| s.exp() / total * v)
            .sum();
        for split in 0..=scores.len() {
            let (a, b) = scores.split_at(split);
            assert!(
                (attend(&[a, b], &values) - expected).abs() < 1e-6,
                "split {split}"
            );
        }
    }

    #[test]
    fn masked_and_invalid_scores() {
        let inf = f32::INFINITY;
        assert_eq!(
            attend(&[&[-inf, -inf]], &[1.0, 2.0]).to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(
            attend(&[&[-inf], &[0.0]], &[1.0, 2.0]).to_bits(),
            2.0_f32.to_bits()
        );
        assert!(attend(&[&[0.0], &[inf]], &[1.0, 2.0]).is_nan());
        assert!(attend(&[&[f32::NAN], &[0.0]], &[1.0, 2.0]).is_nan());
    }
}
