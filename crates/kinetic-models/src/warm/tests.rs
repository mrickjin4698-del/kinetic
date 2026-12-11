//! The cache logic on its own, and exactness and speed on a real model:
//!
//! KINETIC_TEST_GGUF=model.gguf cargo test --release -p kinetic-models warm -- --ignored --nocapture

use std::io::{self, Cursor, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::time::Instant;

use kinetic_gguf::GgufFile;

use super::codec::{self, Reader, Writer};
use super::*;

fn meta(len: usize, marks: &[usize], in_place: bool) -> Meta {
    Meta {
        tokens: (0..len as u32).collect(),
        marks: marks.to_vec(),
        in_place,
        rate: 0.0,
    }
}

fn cache_layer(floats: usize) -> MixerState {
    let mut layer = MixerState::Attention(crate::blocks::KvCache::default());
    *layer.buffers_mut()[0] = vec![1.0; floats];
    layer
}

#[test]
fn resident_size_counts_a_shared_mark_once() {
    let mark = crate::model::Mark {
        pos: 1,
        layers: [Some(cache_layer(5))].into(),
    };
    let distinct = crate::model::Mark {
        pos: 1,
        layers: mark.layers.iter().cloned().collect(),
    };
    let entry = |mark| {
        Entry::new(
            meta(2, &[1], true),
            State::from_layers(2, vec![cache_layer(4)], vec![mark]),
            vec![0.0],
        )
    };
    assert_eq!(
        resident_bytes(&[entry(mark.clone()), entry(mark.clone())]),
        76
    );
    assert_eq!(resident_bytes(&[entry(mark), entry(distinct)]), 96);
}

#[test]
#[ignore = "needs KINETIC_TEST_GGUF"]
fn an_entry_too_large_to_keep_preserves_a_covered_prefix() {
    let (_, file) = test_model();
    let model = crate::load(&file).unwrap();
    let entry = |len, floats| {
        Entry::new(
            meta(len, &[], true),
            State::from_layers(len, vec![cache_layer(floats)], Vec::new()),
            vec![0.0],
        )
    };
    let prefix = entry(1, 8);
    let long = entry(2, 32);
    assert!(long.meta.covers(&prefix.meta, None));
    let warm = Warm::new(&model, 0, prefix.expanded_bytes);
    warm.keep(prefix, true);
    warm.keep(long, true);
    assert_eq!(warm.memory().entries.len(), 1);
    assert_eq!(warm.memory().entries[0].meta.tokens, [0]);
    assert_eq!(warm.memory_bytes(), 40);
}

#[test]
#[ignore = "needs KINETIC_TEST_GGUF"]
fn cloned_handles_reuse_and_evict_under_one_budget() {
    let (_, file) = test_model();
    let model = crate::load(&file).unwrap();
    let entry = |token| {
        let mut meta = meta(1, &[], true);
        meta.tokens[0] = token;
        Entry::new(
            meta,
            State::from_layers(1, vec![cache_layer(8)], Vec::new()),
            vec![token as f32],
        )
    };
    let first = entry(1);
    let budget = first.expanded_bytes;
    let mut owner = Warm::new(&model, 0, budget);
    let mut peer = owner.clone();

    owner.keep(first, true);
    let (held, hit, _) = peer.find(&[1], 0.0, 0, None, true).0.unwrap();
    assert_eq!(hit, 1);
    peer.keep(entry(2), true);

    assert_eq!(owner.memory_bytes(), budget);
    assert_eq!(peer.memory_bytes(), budget);
    assert!(owner.find(&[1], 0.0, 0, None, true).0.is_none());
    assert_eq!(owner.find(&[2], 0.0, 0, None, true).0.unwrap().1, 1);
    assert_eq!(held.logits, [1.0]);
}

#[test]
#[ignore = "needs KINETIC_TEST_GGUF"]
fn exact_memory_hit_is_ranked_with_the_same_rate_as_a_sibling() {
    let (_, file) = test_model();
    let model = crate::load(&file).unwrap();
    let mut exact = meta(4, &[], true);
    exact.rate = 0.001;
    let prompt = exact.tokens.clone();
    let mut sibling = exact.clone();
    sibling.tokens[3] = 9;
    sibling.rate = 0.008;
    let entry = |meta| {
        Entry::new(
            meta,
            State::from_layers(4, vec![cache_layer(4)], Vec::new()),
            vec![0.0],
        )
    };
    let mut warm = Warm::new(&model, 0, 512);
    warm.keep(entry(exact), true);
    warm.keep(entry(sibling), true);
    assert_eq!(warm.memory().entries.len(), 2);
    assert_eq!(warm.find(&prompt, 0.0, 0, None, true).0.unwrap().1, 4);
    warm.prefix_restore_rate = Some(1.0e-12);
    assert_eq!(warm.find(&prompt, 1.0, 0, None, true).0.unwrap().1, 4);
    for entry in &mut warm.memory().entries {
        entry.meta.rate = 0.0;
    }
    assert_eq!(warm.find(&prompt, 0.0, 0, None, true).0.unwrap().1, 4);
}

#[test]
#[ignore = "needs KINETIC_TEST_GGUF"]
fn only_the_tokens_beyond_the_resident_prefix_pay_for_the_restore() {
    let (_, file) = test_model();
    let model = crate::load(&file).unwrap();
    let mut exact = meta(4, &[], true);
    exact.rate = 0.001;
    let prompt = exact.tokens.clone();
    let mut warm = Warm::new(&model, 0, 512);
    warm.keep(
        Entry::new(
            exact,
            State::from_layers(4, vec![cache_layer(4)], Vec::new()),
            vec![0.0],
        ),
        true,
    );
    warm.restore_rate = Some(0.0025 / model.state_bytes(4) as f64);

    assert_eq!(warm.find(&prompt, 0.0, 1, None, true).0.unwrap().1, 4);
    assert!(warm.find(&prompt, 0.0, 3, None, true).0.is_none());
    assert!(warm.find(&prompt, 0.0, 4, None, true).0.is_none());

    warm.memory().entries[0].meta.rate = 0.0;
    assert!(warm.find(&prompt, 0.0, 1, None, true).0.is_none());
    assert_eq!(warm.find(&prompt, 0.0, 0, None, true).0.unwrap().1, 4);
}

#[test]
fn reach_stops_at_marks_unless_caches_cut_anywhere() {
    let recurrent = meta(100, &[32, 64], false);
    assert_eq!(recurrent.reach(80), 64);
    assert_eq!(recurrent.reach(63), 32);
    assert_eq!(recurrent.reach(10), 0);
    assert_eq!(recurrent.reach(500), 100);
    assert_eq!(meta(100, &[], true).reach(80), 80);
}

#[test]
fn a_whole_prompt_hit_needs_the_same_length_and_logits() {
    let m = meta(10, &[], true);
    let prompt: Vec<u32> = (0..10).collect();
    assert_eq!(m.hit(&prompt, 1, true, true), (10, 10));
    assert_eq!(m.hit(&prompt, 1, false, true), (9, 10));
    assert_eq!(m.hit(&prompt, 1, false, false), (10, 10));
    assert_eq!(m.hit(&prompt[..6], 1, true, true), (5, 6));
    assert_eq!(m.hit(&prompt[..6], 1, false, false), (6, 6));
    let mut other = prompt.clone();
    other[7] = 99;
    assert_eq!(m.hit(&other, 1, true, true), (7, 7));
}

#[test]
fn aligned_hits_fall_on_multiples() {
    let prompt: Vec<u32> = (0..100).collect();
    assert_eq!(
        meta(100, &[], true).hit(&prompt[..90], 32, true, true),
        (64, 90)
    );
    assert_eq!(
        meta(100, &[48, 64], false).hit(&prompt[..90], 32, true, true),
        (64, 90)
    );
    assert_eq!(
        meta(100, &[48], false).hit(&prompt[..90], 32, true, true),
        (0, 90)
    );
    assert_eq!(
        meta(90, &[48], false).hit(&prompt[..90], 32, true, true),
        (90, 90)
    );
}

#[test]
fn an_entry_covers_the_prefixes_it_can_return_to() {
    let long = meta(100, &[32, 64], false);
    assert!(long.covers(&meta(64, &[32], false), None));
    assert!(!long.covers(&meta(50, &[32], false), None));
    assert!(!long.covers(&meta(64, &[16], false), None));
    assert!(!long.covers(&meta(64, &[], true), None));
    assert!(meta(100, &[], true).covers(&meta(50, &[], true), None));
}

#[test]
fn the_first_and_last_off_grid_marks_between_grid_points_stay() {
    let marks = [32, 64, 96, 256, 288, 320, 384, 512];
    let kept: Vec<usize> = marks
        .iter()
        .copied()
        .filter(|&m| !replaced(&marks, m, Some(256)))
        .collect();
    assert_eq!(kept, [32, 96, 256, 288, 384, 512]);
    assert!(!replaced(&marks, 64, None));
}

#[test]
fn each_request_of_an_agent_loop_covers_the_one_before() {
    // a shared system prompt parts at 128, then each request resumes where
    // the one before ended and marks that point
    let grid = Some(256);
    let (first, second) = (meta(224, &[128, 192], false), meta(250, &[128, 224], false));
    assert!(second.covers(&first, grid));
    assert!(!second.covers(&first, None));
    // grid marks are never given up
    assert!(!meta(320, &[288], false).covers(&meta(288, &[256], false), grid));
}

/// Pseudo-random token ids, the same for every run.
fn tokens(n: usize, seed: u64, vocab: usize) -> Vec<u32> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (100 + x % (vocab.min(30_000) as u64 - 100)) as u32
        })
        .collect()
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn compact_buffers_preserve_exact_float_bits_and_checksum() {
    let mut packed: Vec<f32> = (0..=u16::MAX)
        .map(half::f16::from_bits)
        .filter(|x| x.is_finite())
        .map(half::f16::to_f32)
        .collect();
    packed.push(1.0); // A packed buffer can end partway through a checksum word.
    let raw = [1.0 / 3.0, -0.0, f32::INFINITY, f32::from_bits(0x7fc0_0123)];
    let mut w = Writer::new(Vec::new()).compact();
    w.f32s(&packed).unwrap();
    w.f32s(&raw).unwrap();
    let mut encoded = w.finish().unwrap();
    assert_eq!(encoded.len(), packed.len() * 2 + raw.len() * 4 + 24);

    let mut r = Reader::new(Cursor::new(&encoded[..]), encoded.len() as u64);
    r.enable_compact();
    assert_eq!(bits(&r.f32s(packed.len()).unwrap()), bits(&packed));
    assert_eq!(bits(&r.f32s(raw.len()).unwrap()), bits(&raw));
    r.finish().unwrap();

    let keep = (1 << 15) + 1;
    let mut r = Reader::new(Cursor::new(&encoded[..]), encoded.len() as u64);
    r.enable_compact();
    assert_eq!(
        bits(&r.f32_prefix(packed.len(), keep).unwrap()),
        bits(&packed[..keep])
    );
    assert_eq!(bits(&r.f32_prefix(raw.len(), 2).unwrap()), bits(&raw[..2]));
    r.finish().unwrap();

    let mut truncated = Reader::new(Cursor::new(&encoded[..8]), 8);
    truncated.enable_compact();
    assert_eq!(
        truncated.f32s(packed.len()).unwrap_err().kind(),
        io::ErrorKind::UnexpectedEof
    );

    encoded[8 + packed.len() * 2 - 1] ^= 1;
    let mut r = Reader::new(Cursor::new(&encoded[..]), encoded.len() as u64);
    r.enable_compact();
    r.f32_prefix(packed.len(), keep).unwrap();
    r.f32_prefix(raw.len(), 0).unwrap();
    assert_eq!(r.finish().unwrap_err().kind(), io::ErrorKind::InvalidData);
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

fn argmax(x: &[f32]) -> usize {
    (0..x.len()).max_by(|&i, &j| x[i].total_cmp(&x[j])).unwrap()
}

fn test_model() -> (String, GgufFile) {
    let path = std::env::var("KINETIC_TEST_GGUF").expect("set KINETIC_TEST_GGUF");
    let file = GgufFile::open(&path).unwrap();
    (path, file)
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("kinetic-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
#[ignore = "needs KINETIC_TEST_GGUF"]
fn owned_snapshot_keeps_the_original_buffers() {
    let (_, file) = test_model();
    let model = crate::load(&file).unwrap();
    let prompt = tokens(32, 17, model.n_vocab());
    let mut state = model.new_state();
    let logits = model.forward_batch(&mut state, &prompt);
    let expected = bits(&logits);
    let largest_buffer = |state: &State| {
        state
            .layers
            .iter()
            .flat_map(|layer| layer.buffers())
            .max_by_key(|buffer| buffer.len())
            .unwrap()
            .as_ptr()
    };
    let (token_ptr, state_ptr, logits_ptr) =
        (prompt.as_ptr(), largest_buffer(&state), logits.as_ptr());

    let mut warm = Warm::new(&model, 0, 1 << 30);
    warm.insert_owned(prompt, state, logits).unwrap();
    {
        let memory = warm.memory();
        let entry = &memory.entries[0];
        assert_eq!(entry.meta.tokens.as_ptr(), token_ptr);
        assert_eq!(largest_buffer(&entry.saved.state), state_ptr);
        assert_eq!(entry.saved.logits.as_ptr(), logits_ptr);
    }

    let resumed = warm.prefill(&tokens(32, 17, model.n_vocab()));
    assert_eq!(resumed.hit, 32);
    assert_eq!(bits(&resumed.logits), expected);
}

#[test]
#[ignore = "needs KINETIC_TEST_GGUF"]
fn disk_restore_works_without_a_memory_cache() {
    let (_, file) = test_model();
    let model = crate::load(&file).unwrap();
    let prompt = tokens(64, 17, model.n_vocab());
    let mut state = model.new_state();
    model.forward_batch(&mut state, &prompt[..32]);
    model.mark(&mut state);
    let expected_short = model.forward_batch(&mut state.clone(), &prompt[32..33]);
    let expected_full = model.forward_batch(&mut state, &prompt[32..]);

    let dir = temp_dir("warm-disk-only");
    Warm::new(&model, 0, 0)
        .with_disk(&dir, 1 << 30)
        .unwrap()
        .insert(&prompt, &state, &expected_full)
        .unwrap();
    let mut reopened = Warm::new(&model, 0, 0).with_disk(&dir, 1 << 30).unwrap();
    let full = reopened.prefill(&prompt);
    assert_eq!(full.hit, prompt.len());
    assert_eq!(bits(&full.logits), bits(&expected_full));
    let short = reopened.prefill(&prompt[..33]);
    assert_eq!(short.hit, 32);
    assert_eq!(bits(&short.logits), bits(&expected_short));
    assert_eq!(reopened.memory_bytes(), 0);
    drop(reopened);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
#[ignore = "needs KINETIC_TEST_GGUF"]
fn an_oversized_file_leaves_a_reusable_prefix_in_memory() {
    let (_, file) = test_model();
    let model = crate::load(&file).unwrap();
    let prompt = tokens(64, 17, model.n_vocab());
    let mut state = model.new_state();
    model.forward_batch(&mut state, &prompt[..16]);
    model.mark(&mut state);
    let exact = model.forward_batch(&mut state, &prompt[16..32]);
    model.mark(&mut state);
    let budget = codec::state_bytes(&state) + 4 * 32;
    let extended = model.forward_batch(&mut state.clone(), &prompt[32..33]);
    let full = model.forward_batch(&mut state, &prompt[32..]);

    let dir = temp_dir("warm-retained-prefix");
    let open = || {
        Warm::new(&model, 0, budget)
            .aligned(16)
            .with_disk(&dir, 1 << 30)
            .unwrap()
    };
    let mut writer = open();
    writer.rate = 1.0;
    writer.insert(&prompt, &state, &full).unwrap();
    assert_eq!(writer.memory_bytes(), 0);
    drop(writer);

    let mut warm = open();
    let first = warm.prefill(&prompt[..33]);
    assert_eq!(first.hit, 32);
    assert_eq!(bits(&first.logits), bits(&extended));
    {
        let memory = warm.memory();
        assert_eq!(memory.entries.len(), 1);
        assert_eq!(memory.entries[0].meta.tokens, prompt[..32]);
        assert!(memory.entries[0].saved.logits.is_empty());
    }
    assert!(warm.memory_bytes() <= budget);

    let snapshot = std::fs::read_dir(&dir)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    std::fs::remove_file(snapshot).unwrap();
    let repeat = warm.prefill(&prompt[..33]);
    assert_eq!(repeat.hit, 32);
    assert_eq!(bits(&repeat.logits), bits(&extended));

    let exact_prompt = warm.prefill(&prompt[..32]);
    assert_eq!(exact_prompt.hit, 16);
    assert_eq!(bits(&exact_prompt.logits), bits(&exact));

    let (mut resumed, hit) = warm
        .resume_on_if_faster(&model, &prompt[..32], 16, None)
        .unwrap();
    assert_eq!(hit, 32);
    assert_eq!(
        bits(&model.forward_batch(&mut resumed, &prompt[32..33])),
        bits(&extended)
    );
    assert!(warm
        .resume_on_if_faster(&model, &prompt[..32], 32, None)
        .is_none());
    drop(warm);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
#[ignore = "needs KINETIC_TEST_GGUF"]
fn disk_restore_must_pay_for_the_extra_tokens_over_resident() {
    let (_, file) = test_model();
    let model = crate::load(&file).unwrap();
    let prompt = tokens(32, 17, model.n_vocab());
    let mut state = model.new_state();
    let expected = model.forward_batch(&mut state, &prompt);
    let dir = temp_dir("warm-disk-resident");
    let open = || Warm::new(&model, 0, 0).with_disk(&dir, 1 << 30).unwrap();
    let mut writer = open();
    writer.rate = 0.001;
    writer.insert(&prompt, &state, &expected).unwrap();
    drop(writer);

    let mut warm = open();
    let bytes = warm.disk.as_ref().unwrap().files()[0].file_bytes;
    let load_rate = 0.010 / bytes as f64;
    warm.load_rate = load_rate;
    warm.restore_rate = Some(0.006 / model.state_bytes(prompt.len()) as f64);
    assert!(warm
        .prefill_on_if_faster(&model, &prompt, 27, None)
        .is_none());
    assert_eq!(warm.load_rate, load_rate);

    let mut profile = PrefillProfile::default();
    let restored = warm
        .prefill_on_if_faster(&model, &prompt, 8, Some(&mut profile))
        .unwrap();
    assert_eq!(restored.hit, prompt.len());
    assert_eq!(profile.common_prefix_tokens, prompt.len());
    assert_eq!(bits(&restored.logits), bits(&expected));

    let read_draft = |warm: &mut Warm<'_>| {
        warm.load_rate = load_rate;
        let Err(read) = warm.resume_draft(&model, &prompt, 8, None, DraftCache::Deferred) else {
            panic!("expected a deferred read");
        };
        read.load(&model).expect("valid snapshot")
    };
    let ready = read_draft(&mut warm);
    let result = warm.resume_draft(&model, &prompt, 27, None, DraftCache::Memory(Some(ready)));
    assert!(
        matches!(result, Ok(None)),
        "keep the current resident prefix"
    );

    let ready = read_draft(&mut warm);
    let Ok(Some((mut resumed, hit))) =
        warm.resume_draft(&model, &prompt, 8, None, DraftCache::Memory(Some(ready)))
    else {
        panic!("expected to restore the deferred hit");
    };
    assert_eq!(hit, prompt.len());
    let next = 17;
    assert_eq!(
        bits(&model.forward(&mut resumed, next)),
        bits(&model.forward(&mut state, next))
    );

    let path = std::fs::read_dir(&dir)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let mut damaged = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    damaged.seek(SeekFrom::End(-1)).unwrap();
    let mut byte = [0];
    damaged.read_exact(&mut byte).unwrap();
    damaged.seek(SeekFrom::End(-1)).unwrap();
    damaged.write_all(&[byte[0] ^ 1]).unwrap();
    drop(damaged);

    warm.load_rate = load_rate;
    assert!(warm
        .prefill_on_if_faster(&model, &prompt, 8, None)
        .is_none());
    assert!(warm.disk.as_ref().unwrap().files().is_empty());
    drop(warm);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Runs the rest of `prompt` in batches that end at `cuts`, returning the
/// logits after the last token.
fn run_split(model: &Model, state: &mut State, prompt: &[u32], cuts: &[usize]) -> Vec<f32> {
    let mut logits = Vec::new();
    let mut at = state.len();
    for &cut in cuts.iter().chain([&prompt.len()]) {
        let cut = cut.min(prompt.len());
        if cut > at {
            logits = model.forward_batch(state, &prompt[at..cut]);
            at = cut;
        }
    }
    logits
}

/// The logits of `n` greedy steps after `logits`, as bits.
fn continue_greedy(model: &Model, state: &mut State, logits: &[f32], n: usize) -> Vec<Vec<u32>> {
    let mut out = vec![bits(logits)];
    let mut token = argmax(logits) as u32;
    for _ in 0..n {
        let logits = model.forward(state, token);
        token = argmax(&logits) as u32;
        out.push(bits(&logits));
    }
    out
}

#[test]
#[ignore = "needs KINETIC_TEST_GGUF"]
fn truncated_and_reloaded_states_continue_bit_for_bit() {
    let (_, file) = test_model();
    let model = crate::load(&file).unwrap();
    let prompt = tokens(700, 1, model.n_vocab());
    let (a, b) = (256, 512);

    let mut full = model.new_state();
    for cut in [a, b, prompt.len()] {
        run_split(&model, &mut full, &prompt[..cut], &[]);
        model.mark(&mut full);
    }
    for keep in [a, b, 300] {
        let mut state = full.clone();
        let reached = model.truncate(&mut state, keep);
        assert_eq!(reached, model.reach(&full, keep));
        let mut fresh = model.new_state();
        run_split(&model, &mut fresh, &prompt[..reached], &[a, b]);
        let rest = &prompt[reached..];
        let got = model.forward_batch(&mut state, rest);
        let want = model.forward_batch(&mut fresh, rest);
        assert_eq!(bits(&got), bits(&want), "truncated to {reached} of {keep}");
        let mut copied = model.copy_prefix(&full, keep);
        assert_eq!(copied.len(), reached);
        assert_eq!(bits(&model.forward_batch(&mut copied, rest)), bits(&want));
        assert_eq!(
            continue_greedy(&model, &mut state, &got, 4),
            continue_greedy(&model, &mut fresh, &want, 4)
        );
        println!("truncate to {keep}: reached {reached}, exact");
    }

    let next = tokens(8, 2, model.n_vocab());
    let expected = bits(&model.forward_batch(&mut full.clone(), &next));
    let snapshot = meta(full.len(), &full.marks().collect::<Vec<_>>(), false);
    let keep = a;
    let mut reference = model.copy_prefix(&full, keep);
    let expected_prefix = bits(&model.forward_batch(&mut reference, &next));
    for compact in [false, true] {
        let mut w = Writer::new(Vec::new());
        if compact {
            w = w.compact();
        }
        codec::write_state(&mut w, &full).unwrap();
        let mut encoded = w.finish().unwrap();
        let mut r = Reader::new(Cursor::new(&encoded[..]), encoded.len() as u64);
        if compact {
            r.enable_compact();
        }
        let (mut loaded, bytes) = codec::read_state(&mut r, &model, &snapshot, full.len()).unwrap();
        r.finish().unwrap();
        assert!(loaded.marks().eq(full.marks()));
        assert_eq!(bytes, codec::state_bytes(&full));
        assert_eq!(bits(&model.forward_batch(&mut loaded, &next)), expected);

        let mut r = Reader::new(Cursor::new(&encoded[..]), encoded.len() as u64);
        if compact {
            r.enable_compact();
        }
        let (mut prefix, bytes) = codec::read_state(&mut r, &model, &snapshot, keep).unwrap();
        r.finish().unwrap();
        assert_eq!(prefix.len(), keep);
        assert!(prefix.marks().eq(full.marks().filter(|&pos| pos <= keep)));
        assert_eq!(bytes, codec::state_bytes(&full));
        assert_eq!(
            bits(&model.forward_batch(&mut prefix, &next)),
            expected_prefix
        );

        let len = encoded.len();
        encoded[len / 2] ^= 1;
        let mut r = Reader::new(Cursor::new(&encoded[..]), encoded.len() as u64);
        if compact {
            r.enable_compact();
        }
        let read = codec::read_state(&mut r, &model, &snapshot, keep).and_then(|_| r.finish());
        assert_eq!(read.unwrap_err().kind(), io::ErrorKind::InvalidData);
    }
}

#[test]
#[ignore = "needs KINETIC_TEST_GGUF"]
fn warm_prefills_match_cold_ones() {
    let (path, file) = test_model();
    let model = crate::load(&file).unwrap();
    let vocab = model.n_vocab();
    let id = model_id(&path).unwrap();
    let dir = temp_dir("warm-exact");
    let system = tokens(1200, 3, vocab);
    let ask = |seed, n| [system.clone(), tokens(n, seed, vocab)].concat();
    let (first, second) = (ask(4, 50), ask(5, 40));

    let mut warm = Warm::new(&model, id, 1 << 30);
    let a = warm.prefill(&first);
    assert_eq!(a.hit, 0);
    warm.insert(&first, &a.state, &a.logits).unwrap();

    let b = warm.prefill(&second);
    let want_hit = Meta {
        tokens: first.clone(),
        marks: a.state.marks().chain([first.len()]).collect(),
        in_place: warm.grid.is_none(),
        rate: 0.0,
    }
    .hit(&second, 1, true, true)
    .0;
    assert_eq!(b.hit, want_hit);

    // The batches the warm run used: the grid, then where the prompts part.
    let mut cuts: Vec<usize> = a.state.marks().filter(|&m| m <= b.hit).collect();
    cuts.push(system.len());
    let mut cold = model.new_state();
    let want = run_split(&model, &mut cold, &second, &cuts);
    assert_eq!(bits(&b.logits), bits(&want), "warm and cold differ");
    assert_eq!(
        continue_greedy(&model, &mut b.state.clone(), &b.logits, 4),
        continue_greedy(&model, &mut cold, &want, 4)
    );
    let plain = model.forward_batch(&mut model.new_state(), &second);
    println!(
        "hit {} of {}, grid {:?}; against one batch: max diff {:e}, same argmax {}",
        b.hit,
        second.len(),
        warm.grid,
        max_diff(&plain, &b.logits),
        argmax(&plain) == argmax(&b.logits)
    );

    let again = warm.prefill(&first);
    assert_eq!(again.hit, first.len());
    assert_eq!(bits(&again.logits), bits(&a.logits));

    // Where the second prompt left the first is marked, so a third one
    // resumes right after the shared system prompt.
    warm.insert(&second, &b.state, &b.logits).unwrap();
    assert_eq!(warm.prefill(&ask(6, 30)).hit, system.len());

    // The next request of an agent loop resumes where this one ended, off
    // the grid, and keeps where the system prompt parts.
    let longer = [second.clone(), tokens(25, 7, vocab)].concat();
    let c = warm.prefill(&longer);
    assert_eq!(c.hit, second.len());
    let mut cuts: Vec<usize> = b.state.marks().collect();
    cuts.push(second.len());
    let mut cold = model.new_state();
    let want = run_split(&model, &mut cold, &longer, &cuts);
    assert_eq!(
        bits(&c.logits),
        bits(&want),
        "off-grid warm and cold differ"
    );
    warm.insert(&longer, &c.state, &c.logits).unwrap();
    assert_eq!(
        warm.memory().entries.len(),
        2,
        "the agent's entries cover each other"
    );
    assert_eq!(warm.prefill(&ask(8, 30)).hit, system.len());

    Warm::new(&model, id, 0)
        .with_disk(&dir, 1 << 30)
        .unwrap()
        .insert(&first, &a.state, &a.logits)
        .unwrap();
    let mut reopened = Warm::new(&model, id, 1 << 30)
        .with_disk(&dir, 1 << 30)
        .unwrap();
    let from_disk = reopened.prefill(&second);
    assert_eq!(from_disk.hit, b.hit);
    assert_eq!(bits(&from_disk.logits), bits(&b.logits));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Cutting a prompt into batches on the CPU changes no bit as long as the
/// cuts fall on the 32-token grid warm starts on the CPU resume from, and
/// the last batch starts on the grid's last point before the end, as the
/// server cuts it.
#[test]
#[ignore = "needs KINETIC_TEST_GGUF"]
fn cpu_prompt_cuts_on_the_grid_change_no_bit() {
    let (_, file) = test_model();
    let model = crate::load(&file).unwrap();
    let prompt = tokens(600, 10, model.n_vocab());
    let cold = run_split(&model, &mut model.new_state(), &prompt, &[256, 512, 576]);
    for cuts in [
        &[96, 576][..],
        &[32, 288, 576],
        &[160, 416, 576],
        &[192, 224, 576],
    ] {
        let got = run_split(&model, &mut model.new_state(), &prompt, cuts);
        assert_eq!(bits(&got), bits(&cold), "{cuts:?}");
    }
}

/// Time to first token for a long system prompt and a short question, cold
/// and warm, and what the cache holds per token.
#[test]
#[ignore = "needs KINETIC_TEST_GGUF"]
fn time_to_first_token() {
    let (path, file) = test_model();
    let model = crate::load(&file).unwrap();
    let vocab = model.n_vocab();
    let system = tokens(2000, 6, vocab);
    let first = [system.clone(), tokens(24, 7, vocab)].concat();
    let second = [system.clone(), tokens(20, 8, vocab)].concat();
    let third = [system.clone(), tokens(22, 9, vocab)].concat();

    let start = Instant::now();
    model.forward_batch(&mut model.new_state(), &first);
    let plain = start.elapsed();

    let mut warm = Warm::new(&model, model_id(&path).unwrap(), 2 << 30);
    let cold = warm.prefill(&first);
    let start = Instant::now();
    warm.insert(&first, &cold.state, &cold.logits).unwrap();
    let insert = start.elapsed();
    let hit = warm.prefill(&second);
    warm.insert(&second, &hit.state, &hit.logits).unwrap();
    let branched = warm.prefill(&third);
    let repeat = warm.prefill(&first);

    let (saved, expanded_bytes) = {
        let memory = warm.memory();
        let entry = memory
            .entries
            .iter()
            .find(|e| e.meta.tokens == first)
            .unwrap();
        (Arc::clone(&entry.saved), entry.expanded_bytes)
    };
    let mut disk_bytes = 0;
    let mut sized = Writer::new(Counter(&mut disk_bytes));
    codec::write_state(&mut sized, &saved.state).unwrap();
    sized.f32s(&cold.logits).unwrap();
    sized.finish().unwrap();

    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    println!("prompt {} tokens, grid {:?}", first.len(), warm.grid);
    println!("plain forward_batch: {:.0} ms", ms(plain));
    println!(
        "cold prefill: {:.0} ms, insert {:.0} ms",
        ms(cold.elapsed),
        ms(insert)
    );
    println!(
        "warm, new question: {:.0} ms, hit {} tokens, saved about {:.0} ms",
        ms(hit.elapsed),
        hit.hit,
        ms(hit.saved)
    );
    println!(
        "warm, third question: {:.0} ms, hit {} tokens",
        ms(branched.elapsed),
        branched.hit
    );
    println!(
        "warm, same prompt: {:.1} ms, hit {}",
        ms(repeat.elapsed),
        repeat.hit
    );
    let n = first.len() as f64;
    let floats = |marked: bool, pos: usize| -> usize {
        let layers = model
            .layers
            .iter()
            .filter(|l| l.mixer.needs_mark() == marked);
        layers.flat_map(|l| l.mixer.buffer_lens(pos)).sum()
    };
    println!(
        "attention cache {:.1} KB/token, one mark {:.2} MB",
        4.0 * floats(false, 1) as f64 / 1024.0,
        4.0 * floats(true, usize::MAX) as f64 / (1 << 20) as f64
    );
    println!(
        "memory {:.1} KB/token ({:.1} MB), disk {:.1} KB/token ({:.1} MB)",
        expanded_bytes as f64 / n / 1024.0,
        expanded_bytes as f64 / (1 << 20) as f64,
        disk_bytes as f64 / n / 1024.0,
        disk_bytes as f64 / (1 << 20) as f64
    );

    // Files over 200 MB are not written on this machine's small disk.
    if disk_bytes < 200 << 20 {
        let dir = temp_dir("warm-ttft");
        let id = model_id(&path).unwrap();
        let mut saving = Warm::new(&model, id, 0).with_disk(&dir, 1 << 30).unwrap();
        let start = Instant::now();
        saving.insert(&first, &cold.state, &cold.logits).unwrap();
        // Dropping the cache waits for its background write.
        drop(saving);
        let write = start.elapsed();
        let mut reopened = Warm::new(&model, id, 1 << 30)
            .with_disk(&dir, 1 << 30)
            .unwrap();
        let loaded = reopened.prefill(&second);
        println!(
            "disk: write {:.0} ms; warm from disk, new question: {:.0} ms, hit {}",
            ms(write),
            ms(loaded.elapsed),
            loaded.hit
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

struct Counter<'a>(&'a mut usize);

impl io::Write for Counter<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        *self.0 += buf.len();
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
