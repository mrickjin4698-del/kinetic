//! Measures prompt throughput and single-token decode on one Vulkan device.
//!
//! cargo run --release -p kinetic-models --features vulkan --example vulkan_bench -- model.gguf [device] [prompt tokens] [repetitions] [--prefill-only]

use std::time::Instant;

use kinetic_gguf::GgufFile;
use kinetic_models::speculative::Target;
use kinetic_models::vulkan::{devices, VulkanModel, VulkanState};

const DECODE: usize = 128;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut prefill_only = false;
    let mut args = std::env::args().skip(1).filter(|arg| {
        if arg == "--prefill-only" {
            prefill_only = true;
            false
        } else {
            true
        }
    });
    let path = args.next().ok_or(
        "usage: vulkan_bench <model.gguf> [device] [prompt tokens] [repetitions] [--prefill-only]",
    )?;
    let index: usize = args.next().map_or(Ok(0), |s| s.parse())?;
    let lengths = args.next().unwrap_or_else(|| "512".into());
    let prompts: Vec<usize> = lengths
        .split(',')
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    let trials: usize = args.next().map_or(Ok(3), |s| s.parse())?;
    if prompts.contains(&0) || trials == 0 || args.next().is_some() {
        return Err("expected positive prompt length and repetitions".into());
    }
    let longest = prompts.iter().copied().max().unwrap_or(512);
    let context = longest
        .checked_add(if prefill_only { 1 } else { DECODE + 1 })
        .ok_or("context length overflow")?;
    let file = GgufFile::open(&path)?;
    let model = kinetic_models::load(&file)?;
    let physical = devices()?.into_iter().nth(index).ok_or("no such device")?;
    let gpu = VulkanModel::load_on(&model, context, &physical, true)?;
    let vocab = gpu.n_vocab() as u64;
    let tokens: Vec<u32> = (0..longest as u64)
        .map(|i| (i.wrapping_mul(2_654_435_761) % vocab) as u32)
        .collect();

    let mut state = gpu.new_state()?;
    for prompt in prompts {
        bench(&gpu, &mut state, &tokens[..prompt], trials, prefill_only)?;
    }
    Ok(())
}

fn bench(
    gpu: &VulkanModel<'_>,
    state: &mut VulkanState,
    tokens: &[u32],
    trials: usize,
    prefill_only: bool,
) -> kinetic_vulkan::Result<()> {
    let prompt = tokens.len();
    let (mut pp, mut tg) = (Vec::with_capacity(trials), Vec::with_capacity(trials));
    // Warm the graph once at full size before recording samples.
    for run in 0..=trials {
        gpu.reset(state)?;
        gpu.set_prompt(state, true);
        let start = Instant::now();
        let next = if prefill_only {
            std::hint::black_box(gpu.prompt_logits(state, tokens, Some(1)));
            None
        } else {
            Some(gpu.run_greedy(state, tokens, false)?.0[0])
        };
        let prefill = prompt as f64 / start.elapsed().as_secs_f64();
        if run != 0 {
            pp.push(prefill);
        }
        let Some(mut token) = next else {
            continue;
        };

        gpu.reset(state)?;
        let start = Instant::now();
        for _ in 0..DECODE {
            token = gpu.run_greedy(state, &[token], false)?.0[0];
        }
        let decode = DECODE as f64 / start.elapsed().as_secs_f64();
        if run != 0 {
            tg.push(decode);
        }
    }
    let best = |samples: &[f64]| samples.iter().copied().fold(0.0, f64::max);
    if prefill_only {
        let mut sorted = pp.clone();
        sorted.sort_by(f64::total_cmp);
        let median = (sorted[(trials - 1) / 2] + sorted[trials / 2]) / 2.0;
        println!(
            "{}: pp{prompt} {median:.1} t/s (median of {trials}), best {:.1} t/s",
            gpu.device_name(),
            best(&pp),
        );
        println!("pp{prompt} samples: {pp:.2?}");
        return Ok(());
    }
    println!(
        "{}: pp{prompt} {:.1} t/s, tg{DECODE} {:.1} t/s (best of {trials})",
        gpu.device_name(),
        best(&pp),
        best(&tg),
    );
    println!("pp{prompt} samples: {pp:.2?}\ntg{DECODE} samples: {tg:.2?}");
    Ok(())
}
