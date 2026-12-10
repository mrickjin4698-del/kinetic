use half::f16;
use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};

const CONVERSION_VALUES: usize = 4096;

pub(super) fn expand_plane(words: &[u32], output: &mut [f32]) {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: each word contains two adjacent u16s in low-to-high order.
        // The borrow of the slice keeps the words alive for the conversion.
        let bits =
            unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u16>(), words.len() * 2) };
        bits.reinterpret_cast::<f16>().convert_to_f32_slice(output);
    }
    #[cfg(target_endian = "big")]
    expand(words.iter().copied(), output);
}

pub(super) fn narrow_plane(words: &mut [u32], input: &[f32]) {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: the aligned words hold exactly two u16s each, low half
        // first, and remain exclusively borrowed for the conversion.
        let bits = unsafe {
            std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u16>(), words.len() * 2)
        };
        bits.reinterpret_cast_mut::<f16>()
            .convert_from_f32_slice(input);
    }
    #[cfg(target_endian = "big")]
    narrow(words.iter_mut(), input);
}

pub(super) fn expand_packed(words: &[u32], k: &mut [f32], v: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c") {
        // SAFETY: the instruction sets used by the kernel were checked.
        unsafe { x86::expand_packed(words, k, v) };
        return;
    }
    expand_packed_fallback(words, k, v);
}

pub(super) fn narrow_packed(words: &mut [u32], k: &[f32], v: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c") {
        // SAFETY: the instruction sets used by the kernel were checked.
        unsafe { x86::narrow_packed(words, k, v) };
        return;
    }
    narrow_packed_fallback(words, k, v);
}

fn expand_packed_fallback(words: &[u32], k: &mut [f32], v: &mut [f32]) {
    expand(words.iter().step_by(2).copied(), k);
    expand(words.iter().skip(1).step_by(2).copied(), v);
}

fn narrow_packed_fallback(words: &mut [u32], k: &[f32], v: &[f32]) {
    narrow(words.iter_mut().step_by(2), k);
    narrow(words.iter_mut().skip(1).step_by(2), v);
}

fn expand(mut words: impl Iterator<Item = u32>, output: &mut [f32]) {
    let mut bits = [0; CONVERSION_VALUES];
    for chunk in output.chunks_mut(CONVERSION_VALUES) {
        let bits = &mut bits[..chunk.len()];
        for (pair, word) in bits.chunks_exact_mut(2).zip(words.by_ref()) {
            pair[0] = word as u16;
            pair[1] = (word >> 16) as u16;
        }
        bits.reinterpret_cast::<f16>().convert_to_f32_slice(chunk);
    }
}

fn narrow<'a>(mut words: impl Iterator<Item = &'a mut u32>, input: &[f32]) {
    let mut bits = [0u16; CONVERSION_VALUES];
    for chunk in input.chunks(CONVERSION_VALUES) {
        let bits = &mut bits[..chunk.len()];
        bits.reinterpret_cast_mut::<f16>()
            .convert_from_f32_slice(chunk);
        for (pair, word) in bits.chunks_exact(2).zip(words.by_ref()) {
            *word = u32::from(pair[0]) | (u32::from(pair[1]) << 16);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::{expand_packed_fallback, narrow_packed_fallback};

    #[target_feature(enable = "avx2,f16c")]
    pub(super) fn expand_packed(words: &[u32], k: &mut [f32], v: &mut [f32]) {
        let (words, tail) = words.as_chunks::<8>();
        let (k, k_tail) = k.as_chunks_mut::<8>();
        let (v, v_tail) = v.as_chunks_mut::<8>();
        let planes = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
        for ((src, keys), values) in words.iter().zip(k).zip(v) {
            // SAFETY: each input and output has eight elements and the
            // unaligned loads and stores consume exactly those elements.
            unsafe {
                let raw = _mm256_loadu_si256(src.as_ptr().cast());
                // Each word contains two values for the same plane.
                let raw = _mm256_permutevar8x32_epi32(raw, planes);
                let k = _mm256_cvtph_ps(_mm256_castsi256_si128(raw));
                let v = _mm256_cvtph_ps(_mm256_extracti128_si256::<1>(raw));
                _mm256_storeu_ps(keys.as_mut_ptr(), k);
                _mm256_storeu_ps(values.as_mut_ptr(), v);
            }
        }
        expand_packed_fallback(tail, k_tail, v_tail);
    }

    #[target_feature(enable = "avx2,f16c")]
    pub(super) fn narrow_packed(words: &mut [u32], k: &[f32], v: &[f32]) {
        let (words, tail) = words.as_chunks_mut::<8>();
        let (k, k_tail) = k.as_chunks::<8>();
        let (v, v_tail) = v.as_chunks::<8>();
        for ((dst, keys), values) in words.iter_mut().zip(k).zip(v) {
            // SAFETY: each input and output has eight elements and the
            // unaligned loads and stores consume exactly those elements.
            unsafe {
                let k =
                    _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(keys.as_ptr()));
                let v =
                    _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(values.as_ptr()));
                let low = _mm_unpacklo_epi32(k, v);
                let high = _mm_unpackhi_epi32(k, v);
                _mm256_storeu_si256(dst.as_mut_ptr().cast(), _mm256_set_m128i(high, low));
            }
        }
        narrow_packed_fallback(tail, k_tail, v_tail);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_conversion_preserves_half_bits_and_rounding() {
        let mut planar: Vec<u32> = (0..=u32::from(u16::MAX))
            .step_by(2)
            .map(|low| low | ((low + 1) << 16))
            .collect();
        // Include NaNs, signed zeros and subnormals in the widening check,
        // and use a non-multiple of eight to exercise the packed tail.
        planar.extend([0x7e01_8000, 0x0001_7c00, 0xfc00_ffff]);
        let len = planar.len() * 2;
        let packed: Vec<_> = planar
            .iter()
            .zip(planar.iter().rev())
            .flat_map(|(&k, &v)| [k, v])
            .collect();
        let (mut k, mut v) = (vec![0.0; len], vec![0.0; len]);
        let (mut expected_k, mut expected_v) = (vec![0.0; len], vec![0.0; len]);
        let same_bits = |a: &[f32], b: &[f32]| {
            a.iter()
                .map(|x| x.to_bits())
                .eq(b.iter().map(|x| x.to_bits()))
        };
        expand_packed_fallback(&packed, &mut expected_k, &mut expected_v);
        expand_packed(&packed, &mut k, &mut v);
        assert!(same_bits(&k, &expected_k));
        assert!(same_bits(&v, &expected_v));
        expand_plane(&planar, &mut k);
        assert!(same_bits(&k, &expected_k));

        // Float values include arbitrary mantissas and exponents so the
        // upload check covers rounding as well as GPU round trips.
        for (i, (k, v)) in k.iter_mut().zip(&mut v).enumerate() {
            let bits = (i as u32).wrapping_mul(2_654_435_761);
            *k = f32::from_bits(bits);
            *v = f32::from_bits(!bits);
        }
        let (mut expected, mut actual) = (vec![0; len], vec![0; len]);
        narrow_packed_fallback(&mut expected, &k, &v);
        narrow_packed(&mut actual, &k, &v);
        assert_eq!(actual, expected);
        narrow_plane(&mut planar, &k);
        assert!(planar.into_iter().eq(expected.into_iter().step_by(2)));
    }
}
