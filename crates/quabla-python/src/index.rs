//! Parsing of index keys and shape arguments with NumPy's rules, shared by
//! `Tensor` and `TraceTensor`: `__getitem__` keys, `reshape` extents, and
//! the index lists of `gather` and `scatter_add`.

use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyEllipsis, PySlice, PySliceMethods, PyTuple};

#[derive(Clone, Copy, Debug)]
pub enum TensorIndex {
    Integer(usize),
    Slice { start: usize, stop: usize },
}

/// A parsed `__getitem__` key, applied in three steps: the integer and
/// contiguous-slice `indices`, then one gather per strided slice (`(axis,
/// positions)` on the result of the first step, positions relative to the
/// slice start), then a reshape to `shape` when the key inserts new axes.
/// Strided slices and `None` reuse the differentiable slice, gather, and
/// reshape nodes, so every key form works eagerly and under every transform.
pub struct IndexPlan {
    pub indices: Vec<TensorIndex>,
    pub gathers: Vec<(usize, Vec<usize>)>,
    pub shape: Option<Vec<usize>>,
}

/// Parses an index key with NumPy basic-indexing rules: integers (negative
/// ones count from the end) drop their axis, non-empty slices of any step
/// keep it, `None` inserts a unit axis, one `...` stands for as many full
/// slices as needed, and axes left unindexed at the end are kept whole.
pub fn parse_index_plan(index: &Bound<'_, PyAny>, shape: &[usize]) -> PyResult<IndexPlan> {
    let rank = shape.len();
    let items = if let Ok(tuple) = index.cast::<PyTuple>() {
        tuple.iter().collect::<Vec<_>>()
    } else {
        vec![index.clone()]
    };
    let ellipsis = PyEllipsis::get(index.py());
    let is_ellipsis = |item: &Bound<'_, PyAny>| item.is(ellipsis);
    if items.iter().filter(|item| is_ellipsis(item)).count() > 1 {
        return Err(PyIndexError::new_err(
            "an index can only have a single ellipsis ('...')",
        ));
    }
    let consumed = items
        .iter()
        .filter(|item| !item.is_none() && !is_ellipsis(item))
        .count();
    if consumed > rank {
        return Err(PyIndexError::new_err(format!(
            "too many indices for tensor of rank {rank}: got {consumed}"
        )));
    }
    let mut indices = Vec::with_capacity(consumed);
    let mut gathers = Vec::new();
    // Extents of the final result, with the unit axes of `None` included.
    let mut output_shape = Vec::with_capacity(rank + items.len());
    let mut new_axes = false;
    // The next input axis, and the axis count of the first step's result.
    let mut axis = 0;
    let mut kept = 0;
    // Empty slices are rejected only after the whole key is parsed: NumPy
    // checks every integer first, so `z[0:0, 10]` raises its `IndexError`.
    let mut empty_slice = false;
    for item in items {
        if item.is_none() {
            output_shape.push(1);
            new_axes = true;
            continue;
        }
        if is_ellipsis(&item) {
            for _ in 0..rank - consumed {
                indices.push(TensorIndex::Slice {
                    start: 0,
                    stop: shape[axis],
                });
                output_shape.push(shape[axis]);
                axis += 1;
                kept += 1;
            }
            continue;
        }
        let extent = shape[axis];
        // `bool` is an `int` to Python, but NumPy reads it as a mask axis; with
        // no boolean indexing here, position 0 or 1 would select the wrong data.
        if item.is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err(
                "Tensor indexing supports integers, slices, None, and ... only",
            ));
        }
        if let Ok(value) = item.extract::<isize>() {
            let normalized = if value < 0 {
                extent as isize + value
            } else {
                value
            };
            let value = usize::try_from(normalized)
                .ok()
                .filter(|value| *value < extent)
                .ok_or_else(|| {
                    PyIndexError::new_err(format!(
                        "index {value} is out of bounds for axis {axis} with extent {extent}"
                    ))
                })?;
            indices.push(TensorIndex::Integer(value));
            axis += 1;
            continue;
        }
        if let Ok(slice) = item.cast::<PySlice>() {
            let range = slice.indices(extent as isize)?;
            if range.slicelength == 0 {
                empty_slice = true;
                axis += 1;
                continue;
            }
            let length = range.slicelength;
            let first = range.start;
            let last = first + (length as isize - 1) * range.step;
            let (low, high) = (first.min(last), first.max(last) + 1);
            indices.push(TensorIndex::Slice {
                start: low as usize,
                stop: high as usize,
            });
            if range.step != 1 {
                // The contiguous slice spans every selected element; the
                // gather then picks them in order, reversed for a negative step.
                gathers.push((
                    kept,
                    (0..length as isize)
                        .map(|k| (first + k * range.step - low) as usize)
                        .collect(),
                ));
            }
            output_shape.push(length);
            axis += 1;
            kept += 1;
            continue;
        }
        return Err(PyTypeError::new_err(
            "Tensor indexing supports integers, slices, None, and ... only",
        ));
    }
    if empty_slice {
        return Err(PyValueError::new_err(
            "Tensor indexing currently rejects empty slices",
        ));
    }
    output_shape.extend_from_slice(&shape[axis..]);
    Ok(IndexPlan {
        indices,
        gathers,
        shape: new_axes.then_some(output_shape),
    })
}

/// Parses the arguments of `reshape`: the extents as separate ints, one int,
/// or one sequence of ints, as in NumPy. One extent may be `-1`; it is
/// inferred from `size`, the element count of the reshaped array.
pub fn parse_reshape_args(args: &Bound<'_, PyTuple>, size: usize) -> PyResult<Vec<usize>> {
    let invalid = || PyTypeError::new_err("reshape expects ints or a single sequence of ints");
    let extents = match args.len() {
        0 => return Err(invalid()),
        1 => {
            let arg = args.get_item(0)?;
            match arg.extract::<isize>() {
                Ok(extent) => vec![extent],
                Err(_) => crate::safe_extract::vec(&arg).map_err(|_| invalid())?,
            }
        }
        _ => crate::safe_extract::vec(args.as_any()).map_err(|_| invalid())?,
    };
    let mut inferred = None;
    let mut known = 1usize;
    for (axis, &extent) in extents.iter().enumerate() {
        if extent == -1 {
            if inferred.replace(axis).is_some() {
                return Err(PyValueError::new_err(
                    "reshape can only infer one dimension (-1)",
                ));
            }
        } else {
            let extent = usize::try_from(extent)
                .map_err(|_| PyValueError::new_err(format!("negative reshape extent {extent}")))?;
            known = known.saturating_mul(extent);
        }
    }
    let mut shape = extents
        .iter()
        .map(|&extent| extent.max(0) as usize)
        .collect::<Vec<_>>();
    if let Some(axis) = inferred {
        if known == 0 || !size.is_multiple_of(known) {
            return Err(PyValueError::new_err(format!(
                "cannot reshape an array of size {size} into shape {extents:?}"
            )));
        }
        shape[axis] = size / known;
    }
    Ok(shape)
}

pub fn parse_axis_indices(indices: &Bound<'_, PyAny>, axis_extent: usize) -> PyResult<Vec<usize>> {
    let indices = crate::safe_extract::vec::<isize>(indices)
        .map_err(|_| PyTypeError::new_err("indices must be a sequence of integers"))?;
    if indices.is_empty() {
        return Err(PyValueError::new_err(
            "gather/scatter indices must not be empty",
        ));
    }
    indices
        .into_iter()
        .map(|index| {
            let normalized = if index < 0 {
                axis_extent as isize + index
            } else {
                index
            };
            usize::try_from(normalized)
                .ok()
                .filter(|index| *index < axis_extent)
                .ok_or_else(|| {
                    PyIndexError::new_err(format!(
                        "index {index} is out of bounds for axis extent {axis_extent}"
                    ))
                })
        })
        .collect()
}
