use cubecl_ir::OpInserter;

use crate::{self as cubecl, ir::Scope, prelude::*};

#[cube]
pub trait SizedContainer<I: CubePrimitive> {
    /// Return the length of the container.
    fn len(&self) -> I;
}

impl<T: CubeIndex<usize> + SizedContainer<usize> + CubeType<ExpandType = NativeExpand<T>>> Iterable
    for NativeExpand<T>
where
    <T::Output as CubeType>::ExpandType: DerefExpand<Target = <T::Output as CubeType>::ExpandType>,
{
    type Item = <T::Output as CubeType>::ExpandType;

    fn expand(self, scope: &Scope, body: &mut dyn FnMut(&Scope, Self::Item)) {
        self.expand_with_likely_uniform(scope, false, body)
    }

    fn expand_with_likely_uniform(
        self,
        scope: &Scope,
        likely_uniform: bool,
        body: &mut dyn FnMut(&Scope, Self::Item),
    ) {
        let len = self.__expand_len_method(scope);

        let start = scope.const_usize(0);
        let end = len.read_value(scope);
        let step = scope.const_usize(1);

        let range_loop = new_range_loop(scope, start, end, step, likely_uniform);
        let i = range_loop.iter_var(scope.ctx());
        let loop_body = range_loop.loop_body(scope.ctx());

        let mut child = scope.loop_child(OpInserter::new_at_block_end(loop_body));

        let index = NativeExpand::new(i.into());
        let item = self
            .__expand_index_method(&child, index)
            .__expand_deref_method(&child);
        body(&mut child, item);
        child.terminate_yield();

        register_range_loop::<usize>(scope, &range_loop, &child);
        scope.update_flags_after_loop(&[child]);
    }

    fn expand_unroll(self, _scope: &Scope, _body: &mut dyn FnMut(&Scope, Self::Item)) {
        unimplemented!("Can't unroll array iterator")
    }
}
