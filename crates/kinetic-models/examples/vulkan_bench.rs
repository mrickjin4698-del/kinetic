//! Measures prompt throughput and single-token decode on one Vulkan device.
//!
//! cargo run --release -p kinetic-models --features vulkan --example vulkan_bench -- model.gguf [device] [prompt tokens] [repetitions]

use std::time::Instant;

use kinetic_gguf::GgufFile;
use kinetic_models::vulkan::{devices, VulkanModel};

const DECODE: usize = 128;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or("usage: vulkan_bench <model.gguf> [device] [prompt tokens] [repetitions]")?;
    let index: usize = args.next().map_or(Ok(0), |s| s.parse())?;
    let prompt: usize = args.next().map_or(Ok(512), |s| s.parse())?;
    let trials: usize = args.next().map_or(Ok(3), |s| s.parse())?;
    if prompt == 0 || trials == 0 || args.next().is_some() {
        return Err("expected positive prompt length and repetitions".into());
    }
    let context = prompt
        .checked_add(DECODE + 1)
        .ok_or("context length overflow")?;
    let file = GgufFile::open(&path)?;
    let model = kinetic_models::load(&file)?;
    let physical = devices()?.into_iter().nth(index).ok_or("no such device")?;
    let gpu = VulkanModel::load_on(&model, context, &physical, true)?;
    let vocab = gpu.n_vocab() as u64;
    let tokens: Vec<u32> = (0..prompt as u64)
        .map(|i| (i.wrapping_mul(2_654_435_761) % vocab) as u32)
        .collect();

    let mut state = gpu.new_state()?;
    let (mut pp, mut tg) = (Vec::with_capacity(trials), Vec::with_capacity(trials));
    // Run both tests once at full size before measuring them.
    for run in 0..=trials {
        gpu.reset(&mut state)?;
        gpu.set_prompt(&mut state, true);
        let start = Instant::now();
        let (next, _) = gpu.run_greedy(&mut state, &tokens, false)?;
        let prefill = prompt as f64 / start.elapsed().as_secs_f64();

        gpu.reset(&mut state)?;
        let mut token = next[0];
        let start = Instant::now();
        for _ in 0..DECODE {
            token = gpu.run_greedy(&mut state, &[token], false)?.0[0];
        }
        let decode = DECODE as f64 / start.elapsed().as_secs_f64();
        if run != 0 {
            pp.push(prefill);
            tg.push(decode);
        }
    }
    let best = |samples: &[f64]| samples.iter().copied().fold(0.0, f64::max);
    println!(
        "{}: pp{prompt} {:.1} t/s, tg{DECODE} {:.1} t/s (best of {trials})",
        gpu.device_name(),
        best(&pp),
        best(&tg),
    );
    println!("pp{prompt} samples: {pp:.2?}\ntg{DECODE} samples: {tg:.2?}");
    Ok(())
}
