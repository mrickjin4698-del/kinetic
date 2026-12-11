//! Checkpoints in a resident prompt at complete image boundaries.

use crate::sequence::{common_prefix, PREFILL_CHUNK};
use crate::ImageKey;

/// The image identities of the last request and its live device marks.
pub(crate) struct VisualPrefix {
    images: Vec<ImageKey>,
    checkpoints: Vec<usize>,
}

#[derive(Default)]
pub(crate) struct Plan {
    pub(crate) reuse: usize,
    pub(crate) checkpoints: Vec<usize>,
}

impl VisualPrefix {
    pub(crate) fn new(images: &[ImageKey], checkpoints: Vec<usize>) -> Self {
        Self {
            images: images.to_vec(),
            checkpoints,
        }
    }

    fn shared(&self, previous: &[u32], prompt: &[u32], images: &[ImageKey]) -> usize {
        let matching = self
            .images
            .iter()
            .zip(images)
            .take_while(|(a, b)| a == b)
            .count();
        let first_change = self
            .images
            .get(matching)
            .into_iter()
            .chain(images.get(matching))
            .map(|image| image.at)
            .min();
        let tokens = common_prefix(previous, prompt).min(prompt.len().saturating_sub(1));
        first_change.map_or(tokens, |at| tokens.min(at))
    }

    fn checkpoint_at_or_before(&self, shared: usize, images: &[ImageKey]) -> usize {
        self.checkpoints
            .iter()
            .rev()
            .copied()
            .find(|&at| {
                // Cutting a merged text segment can change a device's prefill
                // batch shape. Use boundaries of the new prompt as well.
                at <= shared && images.iter().any(|image| at == image.at || at == image.end)
            })
            .unwrap_or(0)
    }

    pub(crate) fn reuses(&self, previous: &[u32], prompt: &[u32], images: &[ImageKey]) -> usize {
        self.checkpoint_at_or_before(self.shared(previous, prompt, images), images)
    }

    pub(crate) fn plan(&self, previous: &[u32], prompt: &[u32], images: &[ImageKey]) -> Plan {
        let shared = self.shared(previous, prompt, images);
        let reuse = self.checkpoint_at_or_before(shared, images);
        // Wait until two requests share a boundary before paying to save it.
        let can_save = |at| {
            at >= PREFILL_CHUNK && at <= shared && (at >= reuse || self.checkpoints.contains(&at))
        };
        let after = images
            .last()
            .map(|last| last.end)
            .filter(|&at| can_save(at));
        // Several tail images can change together. Save the last boundary
        // in the shared prefix. When only trailing text changes, keep the
        // earlier mark so the next image update can still use it.
        let before = images
            .iter()
            .flat_map(|image| [image.at, image.end])
            .filter(|&at| after != Some(at) && can_save(at))
            .max_by_key(|&at| (after.is_some() && self.checkpoints.contains(&at), at));
        let checkpoints = before.into_iter().chain(after).collect();
        Plan { reuse, checkpoints }
    }
}

impl Plan {
    #[cfg(any(feature = "cuda", feature = "vulkan"))]
    pub(crate) fn report(&self, profile: Option<&mut crate::BackendProfile>) {
        if let Some(profile) = profile {
            profile.cache_source = Some(if self.reuse == 0 { "cold" } else { "resident" });
            profile.cache_miss = (self.reuse == 0).then_some("visual_prefix");
            profile.resident_reusable_tokens = Some(self.reuse);
        }
    }

    /// Run the suffix in the same text and image segments as a cold prompt.
    pub(crate) fn suffix(
        &self,
        last: usize,
    ) -> impl Iterator<Item = (std::ops::Range<usize>, bool)> + '_ {
        let mut start = self.reuse;
        self.checkpoints
            .iter()
            .copied()
            .filter(|&at| at > self.reuse)
            .map(|at| (at, true))
            .chain(std::iter::once((last, false)))
            .map(move |(end, mark)| {
                let range = start..end;
                start = end;
                (range, mark)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(at: usize, bytes: &[u8]) -> ImageKey {
        ImageKey::new(at, at + 64, 0, blake3::hash(bytes))
    }

    #[test]
    fn matching_requires_same_images_at_the_same_positions() {
        let old = [image(64, b"first"), image(320, b"last")];
        let prefix = VisualPrefix::new(&old, vec![320, 384]);
        let tokens = vec![1; 400];

        let plan = prefix.plan(&tokens, &tokens, &old);
        assert_eq!(plan.reuse, 384);
        assert_eq!(plan.checkpoints, [320, 384]);

        let replaced = [old[0], image(320, b"new last")];
        let plan = prefix.plan(&tokens, &tokens, &replaced);
        assert_eq!(plan.reuse, 320);
        assert_eq!(plan.checkpoints, [320]);
        assert_eq!(plan.suffix(399).collect::<Vec<_>>(), [(320..399, false)]);

        let reordered = [image(64, b"last"), image(320, b"first")];
        assert_eq!(prefix.reuses(&tokens, &tokens, &reordered), 0);
        assert_eq!(prefix.reuses(&tokens, &tokens, &[old[1]]), 0);
        assert_eq!(prefix.reuses(&tokens, &tokens, &[old[0]]), 0);
        let mut another_projector = old;
        another_projector[0].projector = 1;
        assert_eq!(prefix.reuses(&tokens, &tokens, &another_projector), 0);

        let mut edited = tokens.clone();
        edited[319] = 2;
        assert_eq!(prefix.reuses(&tokens, &edited, &old), 0);
        assert_eq!(prefix.reuses(&tokens, &tokens[..384], &old), 320);
    }

    #[test]
    fn only_records_boundaries_when_they_recur() {
        let old = [image(64, b"first"), image(320, b"last")];
        let prefix = VisualPrefix::new(&old, Vec::new());
        let tokens = vec![1; 400];
        let plan = prefix.plan(&tokens, &tokens, &old);
        assert_eq!(plan.reuse, 0);
        assert_eq!(plan.checkpoints, [320, 384]);
        assert_eq!(
            plan.suffix(399).collect::<Vec<_>>(),
            [(0..320, true), (320..384, true), (384..399, false)]
        );

        let changed = [image(64, b"other"), old[1]];
        assert!(prefix
            .plan(&tokens, &tokens, &changed)
            .checkpoints
            .is_empty());
    }

    #[test]
    fn keeps_the_checkpoint_when_several_tail_images_change() {
        let old = [
            image(64, b"history"),
            image(272, b"frame"),
            image(352, b"map"),
        ];
        let next = [old[0], image(272, b"next frame"), image(352, b"next map")];
        let tokens = vec![1; 460];
        let prefix = VisualPrefix::new(&old, Vec::new());
        let plan = prefix.plan(&tokens, &tokens, &next);
        assert_eq!(plan.reuse, 0);
        assert_eq!(plan.checkpoints, [272]);

        let prefix = VisualPrefix::new(&next, plan.checkpoints);
        let plan = prefix.plan(&tokens, &tokens, &next);
        assert_eq!(plan.reuse, 272);
        assert_eq!(plan.checkpoints, [272, 416]);

        let prefix = VisualPrefix::new(&next, plan.checkpoints);
        let plan = prefix.plan(&tokens, &tokens, &old);
        assert_eq!(plan.reuse, 272);
        assert_eq!(plan.checkpoints, [272]);
        assert_eq!(plan.suffix(459).collect::<Vec<_>>(), [(272..459, false)]);
    }

    #[test]
    fn an_appended_image_can_advance_the_checkpoint() {
        let first = [image(64, b"history"), image(320, b"old frame")];
        let longer = [first[0], first[1], image(420, b"new frame")];
        let tokens = vec![1; 550];
        let prefix = VisualPrefix::new(&first, vec![320]);
        let plan = prefix.plan(&tokens[..410], &tokens, &longer);
        assert_eq!(plan.reuse, 320);
        assert_eq!(plan.checkpoints, [384]);
        assert_eq!(
            plan.suffix(549).collect::<Vec<_>>(),
            [(320..384, true), (384..549, false)]
        );
    }
}
