//! Device layout of weight matrices.
//!
//! Q6_K (210-byte), Q8_0 (34-byte), IQ4_NL (18-byte), NVFP4 (36-byte), Q3_K
//! (110-byte) and the codebook formats' blocks are not 16-byte aligned, so kernels could not
//! read them as 16-byte words. On the device their fields are stored planar
//! instead: each field of every block in turn, so every plane starts
//! aligned. Types that decode through a codebook have it after the planes,
//! from the next 16-byte word.
//! Vulkan interleaves groups of four dense Q8 rows within each plane.

use std::borrow::Cow;

use kinetic_quant::{Matrix, TensorType};

#[cfg(not(metal_driver))]
use crate::matrix_tile::Q8_WEIGHT_ROWS;

/// (offset, length) of each field in a block, in plane order.
const Q6_K_FIELDS: &[(usize, usize)] = &[(0, 128), (128, 64), (192, 16), (208, 2)];
const Q8_0_FIELDS: &[(usize, usize)] = &[(2, 32), (0, 2)];
const IQ4_NL_FIELDS: &[(usize, usize)] = &[(2, 16), (0, 2)];
const NVFP4_FIELDS: &[(usize, usize)] = &[(4, 32), (0, 4)];
const IQ3_XXS_FIELDS: &[(usize, usize)] = &[(2, 64), (66, 32), (0, 2)];
const IQ2_XS_FIELDS: &[(usize, usize)] = &[(2, 64), (66, 8), (0, 2)];
const Q3_K_FIELDS: &[(usize, usize)] = &[(0, 32), (32, 64), (96, 12), (108, 2)];
const IQ3_S_FIELDS: &[(usize, usize)] = &[(2, 64), (66, 8), (74, 32), (106, 4), (0, 2)];
const IQ2_S_FIELDS: &[(usize, usize)] = &[(2, 32), (34, 32), (66, 8), (74, 8), (0, 2)];

/// (offset, length) of each field of a block of `ty` in plane order, for
/// the types stored planar.
pub(crate) fn planes(ty: TensorType) -> Option<&'static [(usize, usize)]> {
    match ty {
        TensorType::Q6K => Some(Q6_K_FIELDS),
        TensorType::Q8_0 => Some(Q8_0_FIELDS),
        TensorType::IQ4NL => Some(IQ4_NL_FIELDS),
        TensorType::NVFP4 => Some(NVFP4_FIELDS),
        TensorType::IQ3XXS => Some(IQ3_XXS_FIELDS),
        TensorType::IQ2XS => Some(IQ2_XS_FIELDS),
        TensorType::Q3K => Some(Q3_K_FIELDS),
        TensorType::IQ3S => Some(IQ3_S_FIELDS),
        TensorType::IQ2S => Some(IQ2_S_FIELDS),
        _ => None,
    }
}

/// The codebook the kernels of `ty` read, as little-endian words.
pub(crate) fn codebook(ty: TensorType) -> Option<Vec<u8>> {
    match ty {
        TensorType::IQ3XXS => Some(kinetic_quant::iq::IQ3XXS_GRID.concat()),
        TensorType::IQ2XS => Some(kinetic_quant::iq::IQ2XS_GRID.concat()),
        TensorType::IQ3S => Some(kinetic_quant::grids::IQ3S_GRID.concat()),
        TensorType::IQ2S => Some(kinetic_quant::grids::IQ2S_GRID.concat()),
        _ => None,
    }
}

/// The bytes of `m` as the GEMV kernels expect them.
pub(crate) fn device_layout<'a>(m: &Matrix<'a>) -> Cow<'a, [u8]> {
    #[cfg(not(metal_driver))]
    if m.ty == TensorType::Q8_0 {
        return Cow::Owned(grouped_q8(m));
    }
    let Some(book) = codebook(m.ty) else {
        return blocks(m);
    };
    let mut out = blocks(m).into_owned();
    out.resize(out.len().next_multiple_of(16), 0);
    out.extend(book);
    Cow::Owned(out)
}

/// Weight blocks in plain planar order, without a codebook.
pub(crate) fn blocks<'a>(m: &Matrix<'a>) -> Cow<'a, [u8]> {
    let Some(fields) = planes(m.ty) else {
        return Cow::Borrowed(m.data);
    };
    Cow::Owned(planar(m.data, m.ty.block_bytes(), fields))
}

#[cfg(not(metal_driver))]
fn grouped_q8(m: &Matrix<'_>) -> Vec<u8> {
    let block = m.ty.block_bytes();
    let row = m.row_bytes();
    if row == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(m.data.len());
    for &(start, len) in Q8_0_FIELDS {
        for group in m.data.chunks(row.saturating_mul(Q8_WEIGHT_ROWS)) {
            for col in (0..row).step_by(block) {
                for r in group.chunks_exact(row) {
                    let at = col + start;
                    out.extend_from_slice(&r[at..at + len]);
                }
            }
        }
    }
    out
}

fn planar(data: &[u8], block_bytes: usize, fields: &[(usize, usize)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    for &(start, len) in fields {
        for block in data.chunks_exact(block_bytes) {
            out.extend_from_slice(&block[start..start + len]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_planes_hold_quants_then_scales() {
        let blocks: Vec<u8> = (0..68).collect();
        let m = Matrix::new(TensorType::Q8_0, &blocks, 1, 64);
        let out = device_layout(&m);
        let expected: Vec<u8> = (2..34).chain(36..68).chain([0, 1, 34, 35]).collect();
        assert_eq!(*out, expected[..]);
    }

    #[cfg(not(metal_driver))]
    #[test]
    fn q8_0_groups_blocks_across_rows_and_keeps_the_short_tail() {
        let blocks: Vec<u8> = (0..10).flat_map(|i| [i; 34]).collect();
        let m = Matrix::new(TensorType::Q8_0, &blocks, 5, 64);
        let order = [0, 2, 4, 6, 1, 3, 5, 7, 8, 9];
        let expected: Vec<u8> = order
            .into_iter()
            .flat_map(|i| [i; 32])
            .chain(order.into_iter().flat_map(|i| [i; 2]))
            .collect();
        assert_eq!(*device_layout(&m), expected[..]);
    }

    #[test]
    fn aligned_formats_are_borrowed() {
        let blocks = [0u8; 144];
        let m = Matrix::new(TensorType::Q4K, &blocks, 1, 256);
        assert!(matches!(device_layout(&m), Cow::Borrowed(_)));
    }
}
