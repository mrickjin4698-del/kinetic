//! Keep recently encoded images for clients that resend visual history.

use std::collections::VecDeque;
use std::mem::size_of;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use kinetic_vision::Embeddings;

const MAX_IMAGES: usize = 32;
const MAX_BYTES: usize = 64 * 1024 * 1024;
const MAX_GRIDS: usize = 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct ImageGrid {
    width: usize,
    height: usize,
}

impl ImageGrid {
    pub(crate) fn len(self) -> usize {
        self.width * self.height
    }
}

impl From<&Embeddings> for ImageGrid {
    fn from(image: &Embeddings) -> Self {
        Self {
            width: image.width,
            height: image.height,
        }
    }
}

/// One cache per loaded projector. Only identical input bytes share embeddings.
#[derive(Default)]
pub(crate) struct ImageCache {
    entries: Mutex<Entries>,
}

impl ImageCache {
    /// The grid of an image that encoded successfully in this projector.
    /// It can remain available after the floating-point rows are evicted.
    pub(crate) fn grid(&self, key: blake3::Hash) -> Option<ImageGrid> {
        self.lock().grid(key)
    }

    pub(crate) fn get_or_encode<E>(
        &self,
        key: blake3::Hash,
        encode: impl FnOnce() -> Result<Embeddings, E>,
    ) -> Result<Arc<Embeddings>, E> {
        let cached = self.lock().get(key);
        if let Some(image) = cached {
            return Ok(image);
        }

        // A cold encode can take much longer than a cache hit. Keep the lock
        // free during encoding.
        let image = Arc::new(encode()?);
        Ok(self.lock().insert(key, image, MAX_IMAGES, MAX_BYTES))
    }

    fn lock(&self) -> MutexGuard<'_, Entries> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[derive(Default)]
struct Entries {
    // Oldest first. The small entry limit keeps a linear lookup inexpensive.
    lru: VecDeque<(blake3::Hash, Arc<Embeddings>)>,
    allocated: usize,
    grids: VecDeque<(blake3::Hash, ImageGrid)>,
}

impl Entries {
    fn grid(&mut self, key: blake3::Hash) -> Option<ImageGrid> {
        let index = self.grids.iter().position(|(stored, _)| *stored == key)?;
        let entry = self.grids.remove(index)?;
        self.grids.push_back(entry);
        Some(entry.1)
    }

    fn remember_grid(&mut self, key: blake3::Hash, image: &Embeddings) {
        if self.grid(key).is_some() {
            return;
        }
        if self.grids.len() == MAX_GRIDS {
            self.grids.pop_front();
        }
        self.grids.push_back((key, image.into()));
    }

    fn get(&mut self, key: blake3::Hash) -> Option<Arc<Embeddings>> {
        let index = self.lru.iter().position(|(stored, _)| *stored == key)?;
        let entry = self.lru.remove(index)?;
        let image = Arc::clone(&entry.1);
        self.lru.push_back(entry);
        self.remember_grid(key, &image);
        Some(image)
    }

    fn insert(
        &mut self,
        key: blake3::Hash,
        image: Arc<Embeddings>,
        max_images: usize,
        max_bytes: usize,
    ) -> Arc<Embeddings> {
        // Another request may have encoded the same image while we were out
        // of the lock. Keep only one copy in the cache.
        if let Some(cached) = self.get(key) {
            return cached;
        }
        self.remember_grid(key, &image);
        let bytes = allocation(&image);
        if bytes > max_bytes {
            return image;
        }
        while self.lru.len() >= max_images || self.allocated > max_bytes - bytes {
            let (_, entry) = self.lru.pop_front().expect("image cache is full");
            self.allocated -= allocation(&entry);
        }
        self.allocated += bytes;
        self.lru.push_back((key, Arc::clone(&image)));
        image
    }
}

fn allocation(image: &Embeddings) -> usize {
    image.rows.capacity() * size_of::<f32>()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(rows: Vec<f32>) -> Embeddings {
        Embeddings {
            rows,
            width: 2,
            height: 1,
        }
    }

    #[test]
    fn matches_full_image_bytes_and_retains_the_embedding_grid() {
        let cache = ImageCache::default();
        let first = blake3::hash(b"frame 1");
        let second = blake3::hash(b"frame 2");
        let same = || -> Result<Embeddings, &str> { Err("unexpected encode on a hit") };
        assert!(cache.get_or_encode(first, same).is_err());
        assert!(cache.grid(first).is_none());
        let inserted = cache
            .get_or_encode(first, || Ok::<_, &str>(image(vec![-0.0, 2.0])))
            .unwrap();
        let different = cache
            .get_or_encode(second, || Ok::<_, &str>(image(vec![3.0, 4.0])))
            .unwrap();
        assert_eq!(different.rows, [3.0, 4.0]);

        let cached = cache.get_or_encode(first, same).unwrap();
        assert!(Arc::ptr_eq(&cached, &inserted));
        assert_eq!(cache.grid(first).map(ImageGrid::len), Some(2));
        assert_eq!((cached.width, cached.height), (2, 1));
        assert_eq!(cached.rows[0].to_bits(), (-0.0f32).to_bits());
        assert_eq!(cached.rows[1], 2.0);
    }

    #[test]
    fn evicts_least_recent_images_at_either_limit_and_skips_oversized_images() {
        let mut entries = Entries::default();
        let a = blake3::hash(b"a");
        let b = blake3::hash(b"b");
        let c = blake3::hash(b"c");
        let d = blake3::hash(b"d");
        let small = Arc::new(image(vec![0.0; 2]));
        let bytes = allocation(&small);
        entries.insert(a, Arc::clone(&small), 2, bytes * 3);
        entries.insert(b, Arc::clone(&small), 2, bytes * 3);
        entries.get(a).unwrap();
        entries.insert(c, Arc::clone(&small), 2, bytes * 3);
        assert!(entries.get(b).is_none());

        let large = Arc::new(image(vec![0.0; 4]));
        assert!(Arc::ptr_eq(
            &entries.insert(a, Arc::clone(&large), 3, bytes * 2),
            &small,
        ));
        entries.insert(d, large, 3, bytes * 2);
        assert!(entries.get(a).is_none());
        assert!(entries.get(c).is_none());
        assert!(entries.get(d).is_some());
        assert_eq!(entries.grid(a).map(ImageGrid::len), Some(2));
        assert_eq!(entries.grid(c).map(ImageGrid::len), Some(2));
        assert_eq!(entries.lru.len(), 1);
        assert_eq!(entries.allocated, bytes * 2);

        let oversized = Arc::new(image(vec![0.0; 8]));
        entries.insert(b, Arc::clone(&oversized), 3, bytes * 2);
        assert!(entries.get(b).is_none());
        assert_eq!(entries.grid(b).map(ImageGrid::len), Some(2));
        assert!(entries.get(d).is_some());
        assert_eq!(entries.allocated, bytes * 2);
    }
}
