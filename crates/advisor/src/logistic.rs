//! Logistic regression (spec F18): standardised inputs, L2 penalty, trained
//! by full-batch gradient descent with Adam; Platt calibration.

/// Mean / standard deviation of each input (fitted on the training rows).
#[derive(Debug, Clone, PartialEq)]
pub struct Standardizer {
    mean: Vec<f64>,
    std: Vec<f64>,
}

impl Standardizer {
    /// Fit on `rows` (each of the same length).
    pub fn fit(rows: &[Vec<f64>]) -> Self {
        let d = rows.first().map_or(0, Vec::len);
        let n = rows.len().max(1) as f64;
        let mut mean = vec![0.0; d];
        for r in rows {
            for (m, x) in mean.iter_mut().zip(r) {
                *m += x / n;
            }
        }
        let mut var = vec![0.0; d];
        for r in rows {
            for ((v, x), m) in var.iter_mut().zip(r).zip(&mean) {
                *v += (x - m) * (x - m) / n;
            }
        }
        let std = var
            .iter()
            .map(|v| if v.sqrt() > 1e-12 { v.sqrt() } else { 1.0 })
            .collect();
        Self { mean, std }
    }

    /// Standardised `x`, clipped to ±5.
    pub fn apply(&self, x: &[f64]) -> Vec<f64> {
        x.iter()
            .zip(&self.mean)
            .zip(&self.std)
            .map(|((v, m), s)| ((v - m) / s).clamp(-5.0, 5.0))
            .collect()
    }
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// A logistic model: `P(y = 1) = sigmoid(w · x + b)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Logistic {
    w: Vec<f64>,
    b: f64,
}

impl Logistic {
    /// Fit on standardised `x` and labels `y` (0 / 1): mean log loss + `l2`
    /// × |w|², `epochs` Adam steps of rate `lr`.
    pub fn fit(x: &[Vec<f64>], y: &[f64], l2: f64, epochs: usize, lr: f64) -> Self {
        let d = x.first().map_or(0, Vec::len);
        let n = x.len().max(1) as f64;
        let (mut w, mut b) = (vec![0.0; d], 0.0);
        let (mut mw, mut vw, mut mb, mut vb) = (vec![0.0; d], vec![0.0; d], 0.0, 0.0);
        let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8);
        for t in 1..=epochs {
            let mut gw = vec![0.0; d];
            let mut gb = 0.0;
            for (xi, yi) in x.iter().zip(y) {
                let e = sigmoid(xi.iter().zip(&w).map(|(a, c)| a * c).sum::<f64>() + b) - yi;
                for (g, v) in gw.iter_mut().zip(xi) {
                    *g += e * v / n;
                }
                gb += e / n;
            }
            for (g, wi) in gw.iter_mut().zip(&w) {
                *g += 2.0 * l2 * wi;
            }
            let (c1, c2) = (1.0 - b1.powi(t as i32), 1.0 - b2.powi(t as i32));
            for k in 0..d {
                mw[k] = b1 * mw[k] + (1.0 - b1) * gw[k];
                vw[k] = b2 * vw[k] + (1.0 - b2) * gw[k] * gw[k];
                w[k] -= lr * (mw[k] / c1) / ((vw[k] / c2).sqrt() + eps);
            }
            mb = b1 * mb + (1.0 - b1) * gb;
            vb = b2 * vb + (1.0 - b2) * gb * gb;
            b -= lr * (mb / c1) / ((vb / c2).sqrt() + eps);
        }
        Self { w, b }
    }

    /// The linear score `w · x + b`.
    pub fn score(&self, x: &[f64]) -> f64 {
        x.iter().zip(&self.w).map(|(a, c)| a * c).sum::<f64>() + self.b
    }

    /// `P(y = 1)`.
    pub fn prob(&self, x: &[f64]) -> f64 {
        sigmoid(self.score(x))
    }

    /// Weights (for inspection).
    pub fn weights(&self) -> &[f64] {
        &self.w
    }
}

/// Platt calibration: `P = sigmoid(a × score + c)`, fitted on held-out rows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Platt {
    a: f64,
    c: f64,
}

impl Platt {
    /// Fit on the model scores and labels of held-out rows.
    pub fn fit(scores: &[f64], y: &[f64]) -> Self {
        if scores.is_empty() {
            return Self { a: 0.0, c: 0.0 }; // nothing to fit: always 0.5
        }
        let x: Vec<Vec<f64>> = scores.iter().map(|s| vec![*s]).collect();
        let m = Logistic::fit(&x, y, 0.0, 500, 0.05);
        Self {
            a: m.w.first().copied().unwrap_or(0.0),
            c: m.b,
        }
    }

    /// Calibrated probability of a model score.
    pub fn prob(&self, score: f64) -> f64 {
        sigmoid(self.a * score + self.c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_a_linear_rule_and_calibrates() {
        // y = 1 when x0 + noise > 0.5 x1 (deterministic pseudo noise).
        let mut x = Vec::new();
        let mut y = Vec::new();
        for i in 0..2000 {
            let a = ((i * 37) % 101) as f64 / 50.0 - 1.0;
            let b = ((i * 53) % 97) as f64 / 48.0 - 1.0;
            let noise = ((i * 71) % 13) as f64 / 13.0 - 0.5;
            x.push(vec![a, b, 0.3]);
            y.push(f64::from(u8::from(a + 0.4 * noise > 0.5 * b)));
        }
        let st = Standardizer::fit(&x);
        let xs: Vec<Vec<f64>> = x.iter().map(|r| st.apply(r)).collect();
        let m = Logistic::fit(&xs, &y, 1e-4, 400, 0.05);
        assert!(
            m.weights()[0] > 0.0 && m.weights()[1] < 0.0,
            "{:?}",
            m.weights()
        );
        let acc = xs
            .iter()
            .zip(&y)
            .filter(|(r, t)| (m.prob(r) > 0.5) == (**t > 0.5))
            .count();
        assert!(acc > 1800, "accuracy {acc} / 2000");
        // Calibration keeps the ranking and maps to probabilities.
        let scores: Vec<f64> = xs.iter().map(|r| m.score(r)).collect();
        let p = Platt::fit(&scores, &y);
        assert!(p.prob(3.0) > p.prob(0.0) && p.prob(0.0) > p.prob(-3.0));
        assert!(p.prob(-10.0) < 0.05 && p.prob(10.0) > 0.95);
        // A constant input standardises to 0.
        assert!(xs[0][2].abs() < 1e-9);
    }
}
