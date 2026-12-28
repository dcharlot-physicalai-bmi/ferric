//! **Finding out what a loader will hold, by running it.**
//!
//! Whether a model fits has to be known before it is loaded, and what a family keeps in memory is
//! decided line by line in its loader: which tensors stay in the file, which are packed, which are widened
//! to f32. A list of that kept beside the loaders would be right on the day it was written. So the loader
//! itself is run, with two things changed underneath it: the source hands it zeros instead of the file's
//! bytes (`ferric_llama::fit`), and this module has every constructor of a device weight note its size and
//! keep one row. The model that comes back has the shapes of the real one and holds next to nothing; a
//! new family is surveyed the day it can be loaded.
//!
//! On this thread, for the length of [`survey`].
use std::cell::RefCell;

/// What a loader would have made on the device.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Made {
    /// Bytes of weights copied into device buffers, and of working buffers the model keeps.
    pub copied: u64,
    /// Bytes of device buffers for weights read from the file straight into them, past the source the loader was given.
    pub straight: u64,
    /// Bytes of weights left in the model file ([`crate::filew::QFile`]), and how many of them are a
    /// mixture's experts, adopted when a router picks them.
    pub filed: u64,
    pub filed_chosen: u64,
    /// The most of it that has to be held at once: the largest single weight, since a multiply needs all of it, or
    /// what a runtime with places for experts says is the fewest it can do with (`dtype::q4x::slots`).
    pub largest: u64,
    /// What this way of running takes on this machine past what every runtime does, as its author measured it: neither
    /// weights nor buffers of its own ([`driver_takes`]).
    pub driver: u64,
}

thread_local! { static MADE: RefCell<Vec<Made>> = const { RefCell::new(Vec::new()) }; }

/// Run `f` (a loader) as a survey: device weights are measured and not made. A loader that runs a survey of its own
/// to decide how to load adds nothing to this one by it.
pub fn survey<R>(f: impl FnOnce() -> R) -> (R, Made) {
    struct Off(usize);
    impl Drop for Off { fn drop(&mut self) { MADE.with(|m| m.borrow_mut().truncate(self.0)); } }
    let _off = Off(depth()); // also when the loader panics
    MADE.with(|m| m.borrow_mut().push(Made::default()));
    let r = f();
    (r, MADE.with(|m| m.borrow().last().copied().unwrap_or_default()))
}

/// Whether this thread is running a survey, and how many inside each other.
pub fn on() -> bool { depth() > 0 }
pub fn depth() -> usize { MADE.with(|m| m.borrow().len()) }

fn with(f: impl FnOnce(&mut Made)) { MADE.with(|m| if let Some(m) = m.borrow_mut().last_mut() { f(m) }); }

/// A weight's bytes as its constructor should take them: all of them, or during a survey its first row.
pub(crate) fn first_row<T>(data: &[T], rows: usize) -> (&[T], usize) {
    if !on() || rows == 0 { return (data, rows); }
    with(|m| m.copied += std::mem::size_of_val(data) as u64);
    (&data[..data.len() / rows], 1)
}

/// [`crate::Tensor::from_vec`]'s data: all of it, or during a survey no more than a page.
pub(crate) fn first_page(data: &[f32]) -> &[f32] {
    if !on() { return data; }
    with(|m| m.copied += std::mem::size_of_val(data) as u64);
    &data[..data.len().min(4096)]
}

/// The length in f32s of a working buffer: as asked, or during a survey no more than a page. A loader that
/// makes one (Inkling 2's keeps the buffers its passes work in) keeps it.
pub(crate) fn working(n: usize) -> usize {
    if !on() { return n; }
    with(|m| m.copied += 4 * n as u64);
    n.min(4096)
}

/// A buffer of `bytes` for weights that a loader reads from the file straight into device memory (`dtype::q4x::Loader`).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn read_straight(bytes: u64) { with(|m| m.straight += bytes); }
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn left_in_file(bytes: u64, at_once: u64) { with(|m| { m.filed += bytes; m.largest = m.largest.max(at_once); }); }
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn is_an_expert(bytes: u64) { with(|m| m.filed_chosen += bytes); }

/// A path whose kernels cost the driver more than others' says so while it is surveyed.
#[cfg(not(target_arch = "wasm32"))]
pub fn driver_takes(bytes: u64) { with(|m| m.driver += bytes); }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_weight_is_measured_whole_and_kept_by_the_row_only_during_a_survey() {
        let w = [7u8; 40];
        assert_eq!(first_row(&w, 4), (&w[..], 4));
        let (_, made) = survey(|| {
            assert_eq!(first_row(&w, 4), (&w[..10], 1));
            assert_eq!(first_page(&[0f32; 5000]).len(), 4096);
            assert_eq!((working(10), working(10_000)), (10, 4096));
            left_in_file(30, 30); left_in_file(20, 20); is_an_expert(20);
            read_straight(7);
            driver_takes(5);
            let (deep, made) = survey(|| { first_row(&w, 4); depth() });
            assert_eq!((deep, made.copied, depth()), (2, 40, 1));
        });
        assert_eq!(made, Made { copied: 40 + 20_000 + 40_040, straight: 7, filed: 50, filed_chosen: 20, largest: 30, driver: 5 });
        assert!(!on());
        assert!(std::panic::catch_unwind(|| survey(|| panic!("a loader that refuses its file"))).is_err());
        assert!(!on(), "a loader's panic ends the survey too");
    }
}
