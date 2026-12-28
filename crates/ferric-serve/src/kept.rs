//! **Where conversations stood**, for a model whose state only goes forward.
//!
//! Every question comes with the whole conversation before it. A state that cannot be cut back to a shared beginning is
//! kept instead at the places the next question goes on from: the start of the last turn, before the model writes it,
//! and the start of the second one, behind what every conversation begins with (its instructions and tools).
//!
//! A prompt is fed turn by turn whether anything was kept or not, so an answer is the same to the last digit either way.

pub(crate) struct Kept<C> {
    /// How many are kept.
    most: usize,
    /// The token that begins a turn.
    turn: u32,
    /// What was fed, and the state after it. The last one was needed last.
    held: Vec<(Vec<u32>, C)>,
}

impl<C: Clone> Kept<C> {
    pub fn new(most: usize, turn: u32) -> Kept<C> { Kept { most, turn, held: Vec::new() } }

    /// Brings an empty `cache` to the start of the prompt's last turn, from the nearest place that was kept, and says
    /// how many tokens that is. The rest, never nothing, is for the caller to feed.
    pub fn read(&mut self, prompt: &[u32], cache: &mut C, mut feed: impl FnMut(&[u32], &mut C)) -> usize {
        let turns: Vec<usize> = (1..prompt.len()).filter(|&i| prompt[i] == self.turn).collect();
        let (Some(&first), Some(&last)) = (turns.first(), turns.last()) else { return 0 };
        let near = (0..self.held.len()).filter(|&i| self.held[i].0.len() <= last && prompt.starts_with(&self.held[i].0)).max_by_key(|&i| self.held[i].0.len());
        let mut at = 0;
        if let Some(i) = near {
            let one = self.held.remove(i);
            (at, *cache) = (one.0.len(), one.1.clone());
            // A conversation that went on needs only the place where it stands now.
            if at == first || at == last { self.held.push(one); }
        }
        for turn in turns {
            if turn <= at { continue; }
            feed(&prompt[at..turn], cache);
            at = turn;
            if at == first || at == last { self.held.push((prompt[..at].to_vec(), cache.clone())); }
        }
        let over = self.held.len().saturating_sub(self.most);
        self.held.drain(..over);
        last
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A state that knows what it was fed, and in what pieces.
    type Fed = Vec<Vec<u32>>;

    fn read(kept: &mut Kept<Fed>, prompt: &[u32]) -> (usize, Fed, usize) {
        let (mut state, mut fed) = (Fed::new(), 0);
        let at = kept.read(prompt, &mut state, |piece, c| { fed += piece.len(); c.push(piece.to_vec()) });
        (at, state, fed)
    }

    #[test]
    fn a_conversation_goes_on_from_where_it_stood() {
        let mut kept = Kept::new(3, 9);
        // 9 begins a turn: instructions, a question, and the turn to be written.
        let one = [9, 1, 1, 9, 2, 9, 3];
        assert_eq!(read(&mut kept, &one), (5, vec![vec![9, 1, 1], vec![9, 2]], 5));
        // The same again reads nothing, and a longer one only what is new, in the pieces it would be read in at first.
        assert_eq!(read(&mut kept, &one).2, 0);
        let two = [9, 1, 1, 9, 2, 9, 3, 4, 9, 5, 9, 3];
        let went_on = read(&mut kept, &two);
        assert_eq!((went_on.0, went_on.2), (10, 5));
        assert_eq!(went_on.1, read(&mut Kept::new(3, 9), &two).1);
        // Another conversation shares what they all begin with, also after many others.
        for q in 20..30 { assert_eq!(read(&mut kept, &[9, 1, 1, 9, q, 9, 3]).2, 2); }
        assert_eq!(kept.held.len(), 3);
        // One with other instructions shares nothing, and one without turns is left alone.
        assert_eq!(read(&mut kept, &[9, 7, 9, 2, 9, 3]).2, 4);
        assert_eq!(read(&mut kept, &[1, 2, 3]), (0, vec![], 0));
    }

    #[test]
    fn nothing_is_kept_when_nothing_may_be() {
        let mut kept = Kept::new(0, 9);
        for _ in 0..2 { assert_eq!(read(&mut kept, &[9, 1, 9, 2, 9, 3]).2, 4); }
        assert!(kept.held.is_empty());
    }
}
