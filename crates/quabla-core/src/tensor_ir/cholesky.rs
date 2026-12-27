use super::{
    sqrt_derivative_value, DynamicTensor, TensorComparison, TensorDType, TensorIr, TensorNodeId,
};

/// The failure rule of LAPACK `potrf` as JAX lowers it: a pivot that is not
/// positive (or is NaN) fails the whole factorization, and the lower triangle
/// of the factor becomes NaN rather than a partly finite factor. JAX's
/// derivatives of a failed factor are NaN there too, so every Cholesky output
/// (`values`, `n x n` row-major: the factor or one of its derivatives) gets
/// the same lower-triangle NaN; the strict upper triangle keeps its value.
/// `diagonal(i)` is the `i`-th diagonal entry of the factor.
pub(super) fn fail_to_nan(values: &mut [f64], n: usize, diagonal: impl Fn(usize) -> f64) {
    if !(0..n).all(|index| diagonal(index) > 0.0) {
        for row in 0..n {
            values[row * n..=row * n + row].fill(f64::NAN);
        }
    }
}

/// A computed factor under [`fail_to_nan`].
pub(super) fn factor_or_nan(mut values: Vec<f64>, n: usize) -> Vec<f64> {
    let diagonal = (0..n)
        .map(|index| values[index * n + index])
        .collect::<Vec<_>>();
    fail_to_nan(&mut values, n, |index| diagonal[index]);
    values
}

impl TensorIr {
    /// [`fail_to_nan`] on the scalar entries of an expanded factorization:
    /// each lower entry `l` becomes `where(ok, l, l + l * c)` with the
    /// constant `c = where(ok, 0, NaN)`. The value, tangent and cotangent of
    /// a matrix that factors stay those of `l` (its untaken branch receives a
    /// zero cotangent times `c = 0`), while a failed matrix gets NaN for all
    /// three, as JAX.
    pub(super) fn fail_expanded_cholesky_to_nan(
        &mut self,
        mut rows: Vec<Vec<TensorNodeId>>,
    ) -> Result<Vec<Vec<TensorNodeId>>, String> {
        let zero = self.scalar_constant(0.0);
        let mut positive = None;
        for (index, row) in rows.iter().enumerate() {
            let pivot = self.compare(row[index], zero, TensorComparison::Greater)?;
            positive = Some(match positive {
                Some(previous) => self.logical_and(previous, pivot)?,
                None => pivot,
            });
        }
        let Some(positive) = positive else {
            return Ok(rows);
        };
        // NaN as `0 / 0`: the MLX backend rejects non-finite constants.
        let nan = self.div(zero, zero)?;
        let coefficient = self.where_select(positive, zero, nan)?;
        let coefficient = self.stop_gradient(coefficient)?;
        for (row, entries) in rows.iter_mut().enumerate() {
            for entry in &mut entries[..=row] {
                let scaled = self.mul(*entry, coefficient)?;
                let failed = self.add(*entry, scaled)?;
                *entry = self.where_select(positive, *entry, failed)?;
            }
        }
        Ok(rows)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CholeskyAdKind {
    Jvp,
    Vjp,
    Mixed,
    VjpJvp,
}

// Two independent directions suffice for a Hessian entry. Keeping one jet per
// matrix element avoids a scalar IR tape proportional to cubic arithmetic.
#[derive(Clone, Copy, Default)]
struct Jet {
    value: f64,
    first: f64,
    second: f64,
    mixed: f64,
}

// Every scalar operation rounds to the jet's dtype, so a `float32` jet follows
// the CPU `f32` reference (each operation is the `f64` result rounded to
// `f32`) in the same operation order as the scalar Cholesky expansion. For
// `float64` the rounding is the identity.
impl Jet {
    fn add(self, rhs: Self, t: TensorDType) -> Self {
        Self {
            value: t.round(self.value + rhs.value),
            first: t.round(self.first + rhs.first),
            second: t.round(self.second + rhs.second),
            mixed: t.round(self.mixed + rhs.mixed),
        }
    }
    fn neg(self) -> Self {
        Self {
            value: -self.value,
            first: -self.first,
            second: -self.second,
            mixed: -self.mixed,
        }
    }
    fn sub(self, rhs: Self, t: TensorDType) -> Self {
        self.add(rhs.neg(), t)
    }
    fn mul(self, rhs: Self, t: TensorDType) -> Self {
        let r = |value: f64| t.round(value);
        Self {
            value: r(self.value * rhs.value),
            first: r(r(self.first * rhs.value) + r(self.value * rhs.first)),
            second: r(r(self.second * rhs.value) + r(self.value * rhs.second)),
            mixed: r(r(r(r(self.mixed * rhs.value) + r(self.first * rhs.second))
                + r(self.second * rhs.first))
                + r(self.value * rhs.mixed)),
        }
    }
    // The IR's division rules: differentiating q r = l gives each tangent as a
    // residual over r, so no power of the pivot can overflow or underflow.
    fn div(self, rhs: Self, t: TensorDType) -> Self {
        let r = |value: f64| t.round(value);
        let value = r(self.value / rhs.value);
        let first = r(r(self.first - r(value * rhs.first)) / rhs.value);
        let second = r(r(self.second - r(value * rhs.second)) / rhs.value);
        Self {
            value,
            first,
            second,
            mixed: r(r(
                r(r(self.mixed - r(first * rhs.second)) - r(second * rhs.first))
                    - r(value * rhs.mixed),
            ) / rhs.value),
        }
    }
    fn sqrt_derivative(self, order: u32, t: TensorDType) -> Self {
        let r = |value: f64| t.round(value);
        let derivative = r(sqrt_derivative_value(self.value, order + 1));
        Self {
            value: r(sqrt_derivative_value(self.value, order)),
            first: r(self.first * derivative),
            second: r(self.second * derivative),
            mixed: r(r(self.mixed * derivative)
                + r(r(self.first * self.second) * r(sqrt_derivative_value(self.value, order + 2)))),
        }
    }
}

fn factor(input: &[Jet], n: usize, t: TensorDType) -> (Vec<Jet>, Vec<Jet>) {
    let mut values = vec![Jet::default(); n * n];
    let mut residuals = vec![Jet::default(); n * n];
    for row in 0..n {
        for column in 0..=row {
            let offset = row * n + column;
            let mut reduced = input[offset];
            for inner in 0..column {
                reduced = reduced.sub(
                    values[row * n + inner].mul(values[column * n + inner], t),
                    t,
                );
            }
            residuals[offset] = reduced;
            values[offset] = if row == column {
                reduced.sqrt_derivative(0, t)
            } else {
                reduced.div(values[column * n + column], t)
            };
        }
    }
    (values, residuals)
}

fn reverse(
    values: &[Jet],
    residuals: &[Jet],
    mut cotangents: Vec<Jet>,
    n: usize,
    t: TensorDType,
) -> Vec<Jet> {
    let mut gradient = vec![Jet::default(); n * n];
    for row in (0..n).rev() {
        for column in (0..=row).rev() {
            let offset = row * n + column;
            let upstream = cotangents[offset];
            let reduced = if row == column {
                upstream.mul(residuals[offset].sqrt_derivative(1, t), t)
            } else {
                let diagonal = column * n + column;
                // The IR's VJP of l/r: g/r for l and -(g/r)(l/r) for r.
                let left = upstream.div(values[diagonal], t);
                let right = left
                    .mul(residuals[offset].div(values[diagonal], t), t)
                    .neg();
                cotangents[diagonal] = cotangents[diagonal].add(right, t);
                left
            };
            gradient[offset] = reduced;
            for inner in (0..column).rev() {
                let product_cotangent = reduced.neg();
                let left = row * n + inner;
                let right = column * n + inner;
                cotangents[left] = cotangents[left].add(product_cotangent.mul(values[right], t), t);
                cotangents[right] =
                    cotangents[right].add(product_cotangent.mul(values[left], t), t);
            }
        }
    }
    gradient
}

pub(super) fn evaluate_symbolic(
    kind: CholeskyAdKind,
    inputs: &[&DynamicTensor],
) -> Result<DynamicTensor, String> {
    evaluate_with_rules(kind, inputs, true)
}

fn reference(kind: CholeskyAdKind, inputs: &[&DynamicTensor]) -> Result<DynamicTensor, String> {
    let mut graph = super::TensorIr::new();
    let mut arguments = Vec::with_capacity(inputs.len());
    let mut bindings = std::collections::BTreeMap::new();
    for (index, value) in inputs.iter().enumerate() {
        let name = format!("cholesky_argument_{index}");
        arguments.push(graph.input_typed(name.clone(), value.shape().to_vec(), value.dtype())?);
        bindings.insert(name, (*value).clone());
    }
    let output = graph.expanded_cholesky_ad(&arguments, kind)?;
    graph.evaluate(output, &bindings)
}

fn evaluate_with_rules(
    kind: CholeskyAdKind,
    inputs: &[&DynamicTensor],
    symbolic: bool,
) -> Result<DynamicTensor, String> {
    let input = inputs[0];
    let t = input.dtype();
    if symbolic
        && inputs
            .iter()
            .any(|input| input.data().iter().any(|value| !value.is_finite()))
    {
        return reference(kind, inputs);
    }
    let n = input.shape()[input.shape().len() - 1];
    if input.shape().len() > 2 {
        let count = input.data().len() / (n * n);
        let mut result = Vec::with_capacity(input.data().len());
        for batch in 0..count {
            let operands = inputs
                .iter()
                .map(|tensor| {
                    DynamicTensor::with_dtype(
                        vec![n, n],
                        tensor.data()[batch * n * n..(batch + 1) * n * n].to_vec(),
                        tensor.dtype(),
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            let references = operands.iter().collect::<Vec<_>>();
            result.extend(
                evaluate_with_rules(kind, &references, symbolic)?
                    .data()
                    .iter()
                    .copied(),
            );
        }
        return DynamicTensor::with_dtype(input.shape().to_vec(), result, t);
    }
    // Operands enter the jets at the result dtype, as graph inputs of a
    // `float32` node are rounded before its first operation.
    let data = inputs
        .iter()
        .map(|tensor| tensor.data().iter().map(|value| t.round(*value)).collect())
        .collect::<Vec<Vec<f64>>>();
    let jets = (0..n * n)
        .map(|i| Jet {
            value: data[0][i],
            first: if matches!(
                kind,
                CholeskyAdKind::Jvp | CholeskyAdKind::Mixed | CholeskyAdKind::VjpJvp
            ) {
                data[1][i]
            } else {
                0.0
            },
            second: if kind == CholeskyAdKind::Mixed {
                data[2][i]
            } else {
                0.0
            },
            mixed: if kind == CholeskyAdKind::Mixed {
                data[3][i]
            } else {
                0.0
            },
        })
        .collect::<Vec<_>>();
    let (values, residuals) = factor(&jets, n, t);
    // A non-finite factor keeps the scalar reference's exceptional values.
    if symbolic && values.iter().any(|jet| !jet.value.is_finite()) {
        return reference(kind, inputs);
    }
    let mut result: Vec<f64> = match kind {
        CholeskyAdKind::Jvp => values.iter().map(|jet| jet.first).collect(),
        CholeskyAdKind::Mixed => values.iter().map(|jet| jet.mixed).collect(),
        CholeskyAdKind::Vjp | CholeskyAdKind::VjpJvp => {
            let offset = if kind == CholeskyAdKind::Vjp { 1 } else { 2 };
            let cotangents = (0..n * n)
                .map(|i| Jet {
                    value: data[offset][i],
                    first: if kind == CholeskyAdKind::VjpJvp {
                        data[3][i]
                    } else {
                        0.0
                    },
                    ..Jet::default()
                })
                .collect();
            reverse(&values, &residuals, cotangents, n, t)
                .iter()
                .map(|jet| {
                    if kind == CholeskyAdKind::Vjp {
                        jet.value
                    } else {
                        jet.first
                    }
                })
                .collect()
        }
    };
    fail_to_nan(&mut result, n, |index| values[index * n + index].value);
    DynamicTensor::with_dtype(input.shape().to_vec(), result, t)
}
