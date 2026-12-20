use crate::philox::philox_uniform_one;

/// Mask logits in [lo, hi) to -inf, leaving `keep` untouched.
pub fn apply_suppress(logits: &mut [f32], lo: usize, hi: usize, keep: i32) {
    let v = logits.len();
    let hi = hi.min(v);
    for (i, val) in logits.iter_mut().enumerate().take(hi).skip(lo) {
        if i as i32 != keep {
            *val = f32::NEG_INFINITY;
        }
    }
}

/// HF repetition penalty over unique tokens in history.
fn apply_repetition_penalty(logits: &mut [f32], history: &[i32], penalty: f32) {
    if penalty == 1.0 || history.is_empty() {
        return;
    }
    let v = logits.len();
    let mut seen = vec![false; v];
    for &tok in history {
        if tok < 0 || (tok as usize) >= v {
            continue;
        }
        let idx = tok as usize;
        if seen[idx] {
            continue;
        }
        seen[idx] = true;
        let s = logits[idx];
        logits[idx] = if s < 0.0 { s * penalty } else { s / penalty };
    }
}

/// Exact port of qwentts.cpp/src/sampling.h sample_top_k_p.
pub fn sample_top_k_p(
    logits: &mut [f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rep_pen: f32,
    history: &[i32],
    seed: u64,
    philox_subseq: u64,
) -> (i32, f32) {
    let v = logits.len();
    if temperature <= 0.0 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &x) in logits.iter().enumerate() {
            if x > best_v {
                best_v = x;
                best_i = i;
            }
        }
        return (best_i as i32, -1.0);
    }

    apply_repetition_penalty(logits, history, rep_pen);

    let inv_temp = 1.0 / temperature;
    for x in logits.iter_mut() {
        *x *= inv_temp;
    }

    if top_k > 0 && top_k < v {
        let mut tmp = logits.to_vec();
        tmp.select_nth_unstable_by(top_k - 1, |a, b| b.total_cmp(a));
        let threshold = tmp[top_k - 1];
        for x in logits.iter_mut() {
            if *x < threshold {
                *x = f32::NEG_INFINITY;
            }
        }
    }

    if top_p > 0.0 && top_p < 1.0 {
        let mut max_logit = f32::NEG_INFINITY;
        for &x in logits.iter() {
            if x > max_logit {
                max_logit = x;
            }
        }
        let mut sum_exp = 0.0f32;
        for &x in logits.iter() {
            sum_exp += (x - max_logit).exp();
        }
        let inv_sum = 1.0 / sum_exp;
        let cutoff = max_logit - 16.0;
        let mut sorted: Vec<(usize, f32)> = Vec::new();
        for (i, x) in logits.iter_mut().enumerate() {
            if *x >= cutoff {
                sorted.push((i, (*x - max_logit).exp() * inv_sum));
            } else {
                *x = f32::NEG_INFINITY;
            }
        }
        if !sorted.is_empty() {
            sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut cum = 0.0f32;
            for (i, &(idx, prob)) in sorted.iter().enumerate() {
                if i > 0 && cum >= top_p {
                    logits[idx] = f32::NEG_INFINITY;
                }
                cum += prob;
            }
        }
    }

    let mut max_val = f32::NEG_INFINITY;
    for &x in logits.iter() {
        if x > max_val {
            max_val = x;
        }
    }
    let mut sum = 0.0f32;
    for x in logits.iter_mut() {
        let e = (*x - max_val).exp();
        *x = e;
        sum += e;
    }

    let u = philox_uniform_one(seed, philox_subseq, 0);
    let r = u * sum;
    let mut acc = 0.0f32;
    for (i, &p) in logits.iter().enumerate() {
        acc += p;
        if acc >= r {
            return (i as i32, u);
        }
    }
    ((v - 1) as i32, u)
}
