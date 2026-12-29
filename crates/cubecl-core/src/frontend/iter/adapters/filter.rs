use crate::prelude::*;

/// The expand half of [`Filter`](core::iter::Filter).
#[derive(new)]
pub struct FilterExpand<I, P> {
    iter: I,
    predicate: P,
}

impl<I, P> Iterable for FilterExpand<I, P>
where
    I: Iterable,
    P: FnMut(&Scope, &I::Item) -> NativeExpand<bool>,
{
    type Item = I::Item;

    fn expand(self, scope: &Scope, body: &mut dyn FnMut(&Scope, I::Item)) {
        self.expand_with_likely_uniform(scope, false, body)
    }

    fn expand_with_likely_uniform(
        mut self,
        scope: &Scope,
        likely_uniform: bool,
        body: &mut dyn FnMut(&Scope, I::Item),
    ) {
        self.iter
            .expand_with_likely_uniform(scope, likely_uniform, &mut |scope, item| {
                let keep = (self.predicate)(scope, &item);
                if_expand(scope, keep, false, |scope| body(scope, item));
            });
    }

    fn expand_unroll(mut self, scope: &Scope, body: &mut dyn FnMut(&Scope, I::Item)) {
        self.iter.expand_unroll(scope, &mut |scope, item| {
            let keep = (self.predicate)(scope, &item);
            if_expand(scope, keep, false, |scope| body(scope, item));
        });
    }
}

impl<I, P> IteratorExpand for FilterExpand<I, P>
where
    I: IteratorExpand,
    P: FnMut(&Scope, &I::Item) -> NativeExpand<bool>,
{
}
