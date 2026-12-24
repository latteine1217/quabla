//! The operands of tensor methods, classified once for the eager `Tensor`
//! and the tracer `TraceTensor`.
//!
//! Both classes take the same operands (a tracer, an eager `Tensor` or
//! `TensorView`, or a Python number) and report an unsupported one with the
//! same `TypeError` text, so that eager code and the `jit` of the same code
//! accept and reject alike. Each class still decides what an operand
//! becomes: eager code computes on a `Tensor` and traces against a tracer,
//! traced code captures an eager array as a constant.

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PySequence;

use crate::safe_extract;
use crate::tensor::{extract_scalar, PyTensor, PyTensorView};
use crate::tensor_trace::TraceTensor;

/// The `TypeError` text of an operand that is neither an array nor a
/// Python number.
const OPERAND_ERROR: &str = "expected a Tensor, TraceTensor, or numeric scalar operand";

/// One operand of a tensor method.
pub(crate) enum Operand<'py> {
    Tracer(PyRef<'py, TraceTensor>),
    Tensor(PyRef<'py, PyTensor>),
    View(PyRef<'py, PyTensorView>),
    Scalar(f64),
}

impl<'py> Operand<'py> {
    /// An array or a Python number; `None` for anything else.
    pub(crate) fn parse(value: &Bound<'py, PyAny>) -> Option<Self> {
        Self::parse_array(value).or_else(|| extract_scalar(value).map(Self::Scalar))
    }

    /// An array (a tracer, `Tensor`, or `TensorView`); `None` for anything
    /// else, Python numbers included.
    pub(crate) fn parse_array(value: &Bound<'py, PyAny>) -> Option<Self> {
        if let Ok(tracer) = value.extract::<PyRef<'py, TraceTensor>>() {
            return Some(Self::Tracer(tracer));
        }
        if let Ok(tensor) = value.extract::<PyRef<'py, PyTensor>>() {
            return Some(Self::Tensor(tensor));
        }
        value
            .extract::<PyRef<'py, PyTensorView>>()
            .ok()
            .map(Self::View)
    }
}

/// Whether a binary operator handles `value` itself rather than returning
/// `NotImplemented`: an array, never a Python number.
pub(crate) fn is_array(value: &Bound<'_, PyAny>) -> bool {
    value.is_instance_of::<TraceTensor>()
        || value.is_instance_of::<PyTensor>()
        || value.is_instance_of::<PyTensorView>()
}

/// The `TypeError` of an operand that [`Operand::parse`] rejects.
pub(crate) fn operand_error() -> PyErr {
    PyTypeError::new_err(OPERAND_ERROR)
}

/// The `TypeError` of an operand of `op` that must be an array.
pub(crate) fn array_operand_error(op: &str, value: &Bound<'_, PyAny>) -> PyErr {
    let type_name = value
        .get_type()
        .name()
        .map_or_else(|_| "an unknown type".to_string(), |name| name.to_string());
    PyTypeError::new_err(format!(
        "{op} expects a Tensor or TraceTensor operand, got {type_name}"
    ))
}

/// The `TypeError` of the three-argument form `pow(x, y, modulo)`.
pub(crate) fn modulo_error() -> PyErr {
    PyTypeError::new_err("modulo argument is not supported for tensor power")
}

/// The array items of a sequence operation (`concat`, `stack`): all eager,
/// or traced when any item is a tracer, with eager items captured as
/// constants of its graph. Eager views are accepted only in the traced form.
pub(crate) enum ArrayOperands {
    Eager(Vec<PyTensor>),
    Traced(Vec<TraceTensor>),
}

impl ArrayOperands {
    /// Reuses the caller's length read so axis validation and sequence access
    /// keep their order. `None` leaves the caller responsible for its type error.
    pub(crate) fn extract(items: &Bound<'_, PySequence>, len: usize) -> PyResult<Option<Self>> {
        let mut eager = safe_extract::buffer(len)?;
        for index in 0..len {
            let item = items.get_item(index)?;
            match item.extract::<PyRef<'_, PyTensor>>() {
                Ok(tensor) => eager.push(tensor.clone()),
                Err(_) => return traced_sequence(items).map(|items| items.map(Self::Traced)),
            }
        }
        Ok(Some(Self::Eager(eager)))
    }
}

/// The items of a sequence holding at least one tracer as values of that
/// tracer's graph. `None` when there is no tracer or another kind of item.
fn traced_sequence(items: &Bound<'_, PySequence>) -> PyResult<Option<Vec<TraceTensor>>> {
    let items = safe_extract::vec::<Bound<'_, PyAny>>(items.as_any())?;
    let Some(tracer) = trace_anchor(items.iter()) else {
        return Ok(None);
    };
    items
        .iter()
        .map(|item| tracer.traced_operand(item))
        .collect::<Option<PyResult<Vec<_>>>>()
        .transpose()
}

/// The first tracer among `operands`. It anchors extraction, not ownership:
/// the traced operation still lifts active enclosing tracers into the
/// innermost trace.
pub(crate) fn trace_anchor<'a, 'py: 'a>(
    operands: impl IntoIterator<Item = &'a Bound<'py, PyAny>>,
) -> Option<TraceTensor> {
    operands
        .into_iter()
        .find_map(|operand| operand.extract::<TraceTensor>().ok())
}
