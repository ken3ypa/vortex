// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use arrow_array::RecordBatchReader;
use arrow_array::ffi_stream::RecordBatchStreamReader;
use arrow_array::make_array;
use arrow_schema::Field;
use itertools::Itertools;
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use vortex::array::IntoArray;
use vortex::array::arrays::ChunkedArray;
use vortex::error::VortexError;
use vortex_arrow::ArrowSessionExt;

use crate::arrays::PyArrayRef;
use crate::arrow::FromPyArrow;
use crate::arrow::array_data_with_field_from_pyarrow;
use crate::classes::array_class;
use crate::classes::chunked_array_class;
use crate::classes::table_class;
use crate::error::PyVortexResult;
use crate::session::session;

/// Convert an Arrow object to a Vortex array.
pub(super) fn from_arrow(obj: &Borrowed<'_, '_, PyAny>) -> PyVortexResult<PyArrayRef> {
    let py = obj.py();

    if obj.is_instance(array_class(py)?)? {
        return from_arrow_array(obj);
    }

    if obj.is_instance(chunked_array_class(py)?)? {
        return from_arrow_chunked_array(obj);
    }

    if obj.is_instance(table_class(py)?)? {
        return from_arrow_table(obj);
    }

    Err(PyValueError::new_err("Cannot convert object to Vortex array").into())
}

fn from_arrow_array(obj: &Borrowed<'_, '_, PyAny>) -> PyVortexResult<PyArrayRef> {
    let (data, field) = array_data_with_field_from_pyarrow(obj)?;
    let array = make_array(data);
    let field = field.with_nullable(array.is_nullable());
    let arrow = session().arrow();
    arrow
        .from_arrow_field(&field)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;

    let array = arrow.from_arrow_array(array, &field)?;

    Ok(PyArrayRef::from(array))
}

fn from_arrow_chunked_array(obj: &Borrowed<'_, '_, PyAny>) -> PyVortexResult<PyArrayRef> {
    let py = obj.py();
    let chunks: Vec<Bound<PyAny>> = obj.getattr(intern!(py, "chunks"))?.extract()?;
    let arrow_chunks = chunks
        .iter()
        .map(|chunk| array_data_with_field_from_pyarrow(&chunk.as_borrowed()))
        .map_ok(|(data, _)| make_array(data))
        .collect::<PyResult<Vec<_>>>()?;

    // Infer nullability across all chunks so they share a dtype.
    let is_nullable = arrow_chunks.iter().any(|chunk| chunk.is_nullable());
    let arrow_type = obj.getattr(intern!(py, "type"))?;
    let field = Field::from_pyarrow(&arrow_type.as_borrowed())?.with_nullable(is_nullable);
    let arrow = session().arrow();
    let dtype = arrow
        .from_arrow_field(&field)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;

    let array = arrow_chunks
        .into_iter()
        .map(|chunk| arrow.from_arrow_array(chunk, &field))
        .process_results(|chunks| ChunkedArray::try_new(chunks, dtype))??;

    Ok(PyArrayRef::from(array.into_array()))
}

fn from_arrow_table(obj: &Borrowed<'_, '_, PyAny>) -> PyVortexResult<PyArrayRef> {
    let stream = RecordBatchStreamReader::from_pyarrow(obj)?;
    let arrow = session().arrow();
    let dtype = arrow
        .from_arrow_schema(stream.schema().as_ref())
        .map_err(|error| PyValueError::new_err(error.to_string()))?;

    let array = stream
        .into_iter()
        .map(|batch| {
            let batch = batch.map_err(VortexError::from)?;
            let schema = batch.schema();
            arrow.from_arrow_record_batch(batch, &schema)
        })
        .process_results(|chunks| ChunkedArray::try_new(chunks, dtype))??;

    Ok(PyArrayRef::from(array.into_array()))
}
