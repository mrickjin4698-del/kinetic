use super::argmax;
use crate::{Model, State};

/// A model speculative decoding can drive: it runs batches, picks greedy
/// tokens from what a run returns and rolls its state back exactly.
pub trait Target {
    type State;
    /// What a run leaves for choosing the greedy token after each of its
    /// rows; logits for [`Model`].
    type Scores;

    fn n_embd(&self) -> usize;

    fn n_vocab(&self) -> usize;

    /// Runs `tokens` in order. Returns scores for every row with `all_rows`,
    /// otherwise only for the last, and the normalized final hidden state of
    /// every token.
    fn score(
        &self,
        state: &mut Self::State,
        tokens: &[u32],
        all_rows: bool,
    ) -> (Self::Scores, Vec<f32>);

    /// Advances `state` and returns the normalized hidden state of each token.
    fn advance(&self, state: &mut Self::State, tokens: &[u32]) -> Vec<f32> {
        self.score(state, tokens, false).1
    }

    /// Runs tokens when only the updated sequence state is needed.
    fn advance_state(&self, state: &mut Self::State, tokens: &[u32]) {
        drop(self.advance(state, tokens));
    }

    /// Runs `tokens` like [`Target::score`] but returns the logits of each
    /// row, [`Target::n_vocab`] values apiece.
    fn logits(
        &self,
        state: &mut Self::State,
        tokens: &[u32],
        all_rows: bool,
    ) -> (Vec<f32>, Vec<f32>);

    /// [`Target::logits`] for a choice that depends only on the `top`
    /// highest logits of a row, ties going to the lower token: those must
    /// be exact, the others may be negative infinity. See [`Model::run_top`].
    fn top_logits(
        &self,
        state: &mut Self::State,
        tokens: &[u32],
        all_rows: bool,
        _top: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        self.logits(state, tokens, all_rows)
    }

    /// Scores the last prompt token when hidden states are not needed.
    /// With `top`, the same highest logits as [`Target::top_logits`] suffice.
    fn prompt_logits(
        &self,
        state: &mut Self::State,
        tokens: &[u32],
        top: Option<usize>,
    ) -> Vec<f32> {
        match top {
            Some(top) => self.top_logits(state, tokens, false, top).0,
            None => self.logits(state, tokens, false).0,
        }
    }

    /// Runs a tree of tokens in one pass after [`Target::checkpoint`]:
    /// token `i` follows token `parents[i]`, an earlier one, or the tokens
    /// already run when `None`. Returns what [`Target::score`] returns for
    /// every row, each row exactly what running its path alone gives; follow
    /// it with [`Target::rollback_rows`]. `None`, having run nothing, when
    /// the target cannot run trees.
    fn score_tree(
        &self,
        _state: &mut Self::State,
        _tokens: &[u32],
        _parents: &[Option<usize>],
    ) -> Option<(Self::Scores, Vec<f32>)> {
        None
    }

    /// [`Target::score_tree`] with the logits of each row, as
    /// [`Target::logits`] returns them.
    fn logits_tree(
        &self,
        _state: &mut Self::State,
        _tokens: &[u32],
        _parents: &[Option<usize>],
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        None
    }

    /// Marks the tokens runs of `state` take from now on as a prompt's
    /// (`true`) or as generated ones. A target whose prompt passes give
    /// other bits than decoding runs every prompt token in them, so that
    /// where a prompt is cut changes no bit; others ignore it.
    fn set_prompt(&self, _state: &mut Self::State, _prompt: bool) {}

    /// The greedy token after row `row` of `scores`.
    fn greedy(&self, scores: &Self::Scores, row: usize) -> u32;

    /// See [`Model::checkpoint`].
    fn checkpoint(&self, state: &mut Self::State);

    /// See [`Model::rollback`].
    fn rollback(&self, state: &mut Self::State, keep: usize);

    /// See [`Model::rollback_rows`]. Targets that cannot run trees only
    /// keep leading rows.
    fn rollback_rows(&self, state: &mut Self::State, rows: &[usize]) {
        assert!(
            rows.iter().enumerate().all(|(i, &r)| i == r),
            "only leading rows can be kept"
        );
        self.rollback(state, rows.len());
    }
}

impl Target for Model<'_> {
    type State = State;
    type Scores = Vec<f32>;

    fn n_embd(&self) -> usize {
        Model::n_embd(self)
    }

    fn n_vocab(&self) -> usize {
        Model::n_vocab(self)
    }

    fn score(&self, state: &mut State, tokens: &[u32], all_rows: bool) -> (Vec<f32>, Vec<f32>) {
        self.top_logits(state, tokens, all_rows, 1)
    }

    fn advance(&self, state: &mut State, tokens: &[u32]) -> Vec<f32> {
        self.advance_prompt(state, tokens, true)
    }

    fn advance_state(&self, state: &mut State, tokens: &[u32]) {
        self.advance_prompt(state, tokens, false);
    }

    fn logits(&self, state: &mut State, tokens: &[u32], all_rows: bool) -> (Vec<f32>, Vec<f32>) {
        let f = self.run(state, tokens, all_rows);
        (f.logits, f.hidden)
    }

    fn top_logits(
        &self,
        state: &mut State,
        tokens: &[u32],
        all_rows: bool,
        top: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let f = self.run_top(state, tokens, all_rows, top);
        (f.logits, f.hidden)
    }

    fn score_tree(
        &self,
        state: &mut State,
        tokens: &[u32],
        parents: &[Option<usize>],
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        let f = self.run_tree(state, tokens, parents);
        Some((f.logits, f.hidden))
    }

    fn logits_tree(
        &self,
        state: &mut State,
        tokens: &[u32],
        parents: &[Option<usize>],
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        self.score_tree(state, tokens, parents)
    }

    fn greedy(&self, scores: &Vec<f32>, row: usize) -> u32 {
        let vocab = self.n_vocab();
        argmax(&scores[row * vocab..][..vocab])
    }

    fn checkpoint(&self, state: &mut State) {
        Model::checkpoint(self, state);
    }

    fn rollback(&self, state: &mut State, keep: usize) {
        Model::rollback(self, state, keep);
    }

    fn rollback_rows(&self, state: &mut State, rows: &[usize]) {
        Model::rollback_rows(self, state, rows);
    }
}
