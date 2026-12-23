mod board;
mod search;
mod search_python;

use pyo3::prelude::*;

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<board::Board>()?;
    module.add_class::<board::Move>()?;
    module.add_class::<board::Piece>()?;
    module.add_class::<board::Outcome>()?;
    module.add_function(wrap_pyfunction!(board::encode_fen, module)?)?;
    module.add_function(wrap_pyfunction!(search_python::search, module)?)?;
    return Ok(());
}
