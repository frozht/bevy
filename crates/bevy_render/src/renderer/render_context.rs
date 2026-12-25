use crate::diagnostic::internal::DiagnosticsRecorder;
use crate::render_phase::TrackedRenderPass;
use crate::render_resource::{CommandEncoder, RenderPassDescriptor};
use crate::renderer::{
    command_finisher::{CommandFinisher, FinishTime, FinishingCommandBuffer},
    wgpu_wrapper, RenderDevice,
};
use alloc::borrow::Cow;
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::change_detection::Tick;
use bevy_ecs::component::ComponentId;
use bevy_ecs::prelude::*;
use bevy_ecs::query::{QueryData, QueryFilter, QueryState};
use bevy_ecs::system::{
    Deferred, SystemAccess, SystemBuffer, SystemMeta, SystemName, SystemParam,
    SystemParamAccessConflict, SystemParamExclusivity, SystemParamValidationError,
};
use bevy_ecs::world::unsafe_world_cell::UnsafeWorldCell;
use bevy_ecs::world::DeferredWorld;
use bevy_log::info;
#[cfg(feature = "trace")]
use bevy_log::info_span;
use bevy_platform::time::Instant;
#[cfg(not(target_family = "wasm"))]
use bevy_tasks::ComputeTaskPool;
use core::{marker::PhantomData, time::Duration};
use wgpu::CommandBuffer;

struct PendingCommandBuffersInner {
    commands: Vec<PendingCommandBuffer>,
    finish_timer: Option<FinishTimer>,
}

/// Measures how long [`PendingCommandBuffers::finish`] holds up its caller.
#[derive(Default)]
struct FinishTimer {
    waits: Vec<Duration>,
    /// How long the render thread finished encoders while it waited for schedules. This is not part
    /// of `waits`.
    in_schedules: Duration,
    encoders: usize,
    started_early: usize,
    last: Option<Duration>,
}

impl FinishTimer {
    /// The number of calls that are summarized in one log message.
    const LOG_INTERVAL: usize = 1000;

    fn record(
        &mut self,
        wait: Duration,
        in_schedules: Duration,
        encoders: usize,
        started_early: usize,
    ) {
        self.last = Some(wait);
        self.waits.push(wait);
        self.in_schedules += in_schedules;
        self.encoders += encoders;
        self.started_early += started_early;
        if self.waits.len() < Self::LOG_INTERVAL {
            return;
        }

        self.waits.sort_unstable();
        let calls = self.waits.len();
        let micros = |wait: Duration| wait.as_secs_f64() * 1e6;
        info!(
            "Waited for command encoders to finish: mean {:.0} us, p50 {:.0} us, p99 {:.0} us, \
            max {:.0} us; finished on the render thread during schedules: mean {:.0} us \
            ({calls} calls, {:.1} encoders each, {:.1} of them started before)",
            micros(self.waits.iter().sum::<Duration>()) / calls as f64,
            micros(self.waits[calls / 2]),
            micros(self.waits[calls * 99 / 100]),
            micros(self.waits[calls - 1]),
            micros(self.in_schedules) / calls as f64,
            self.encoders as f64 / calls as f64,
            self.started_early as f64 / calls as f64,
        );
        self.waits.clear();
        self.in_schedules = Duration::ZERO;
        self.encoders = 0;
        self.started_early = 0;
    }
}

enum PendingCommandBuffer {
    Buffer(CommandBuffer),
    Encoder {
        encoder: CommandEncoder,
        #[cfg(feature = "trace")]
        name: Cow<'static, str>,
    },
    /// An encoder that a [`CommandFinisher`] finishes, usually before this is submitted.
    Finishing(FinishingCommandBuffer),
}

wgpu_wrapper!(struct WgpuPendingCommandBuffersInner(PendingCommandBuffersInner));

/// A resource that holds command buffers and encoders that are pending submission to the render queue.
///
/// Set the environment variable `BEVY_MEASURE_COMMAND_FINISH` to measure how long
/// [`PendingCommandBuffers::finish`] holds up the render thread. A summary is logged every 1000
/// calls, and the last wait is available from [`PendingCommandBuffers::last_finish_wait`].
#[derive(Resource)]
pub struct PendingCommandBuffers(WgpuPendingCommandBuffersInner);

impl Default for PendingCommandBuffers {
    fn default() -> Self {
        Self(WgpuPendingCommandBuffersInner::new(
            PendingCommandBuffersInner {
                commands: Vec::new(),
                finish_timer: std::env::var_os("BEVY_MEASURE_COMMAND_FINISH")
                    .map(|_| FinishTimer::default()),
            },
        ))
    }
}

impl PendingCommandBuffers {
    pub fn push(&mut self, buffers: impl IntoIterator<Item = CommandBuffer>) {
        self.0
            .commands
            .extend(buffers.into_iter().map(PendingCommandBuffer::Buffer));
    }

    fn append(&mut self, commands: &mut Vec<PendingCommandBuffer>) {
        self.0.commands.append(commands);
    }

    pub fn push_encoder(&mut self, encoder: CommandEncoder, name: impl Into<Cow<'static, str>>) {
        #[cfg(not(feature = "trace"))]
        let _ = name;

        self.0.commands.push(PendingCommandBuffer::Encoder {
            encoder,
            #[cfg(feature = "trace")]
            name: name.into(),
        });
    }

    pub fn finish(&mut self) -> impl Iterator<Item = CommandBuffer> {
        #[cfg(feature = "trace")]
        let _finish_command_buffers_span = info_span!("finish_command_buffers").entered();

        let PendingCommandBuffersInner {
            commands,
            finish_timer,
        } = &mut *self.0;

        let encoders = commands
            .iter()
            .filter(|command| !matches!(command, PendingCommandBuffer::Buffer(_)))
            .count();
        // Without encoders there is nothing to finish, for example if this was called before.
        let timer = finish_timer
            .as_mut()
            .filter(|_| encoders > 0)
            .map(|timer| {
                let mut started_early = 0;
                let mut in_schedules = Duration::ZERO;
                for command in commands.iter() {
                    if let PendingCommandBuffer::Finishing(finishing) = command
                        && finishing.is_started()
                    {
                        started_early += 1;
                        in_schedules += finishing.render_thread_time();
                    }
                }
                (timer, in_schedules, started_early, Instant::now())
            });

        #[cfg(target_family = "wasm")]
        let command_buffers = finish_sequential(commands.drain(..));
        #[cfg(not(target_family = "wasm"))]
        let command_buffers = finish_parallel(commands.drain(..));

        if let Some((timer, in_schedules, started_early, start)) = timer {
            timer.record(start.elapsed(), in_schedules, encoders, started_early);
        }

        command_buffers
    }

    /// How long the last [`PendingCommandBuffers::finish`] that had encoders to finish took.
    ///
    /// `None` unless the environment variable `BEVY_MEASURE_COMMAND_FINISH` is set. This doesn't
    /// include encoders that the render thread finished while it waited for a schedule, which the
    /// log has a separate figure for. It isn't meaningful on wasm, where encoders are finished while
    /// they are submitted.
    pub fn last_finish_wait(&self) -> Option<Duration> {
        self.0.finish_timer.as_ref()?.last
    }

    pub fn is_empty(&self) -> bool {
        self.0.commands.is_empty()
    }

    pub fn len(&self) -> usize {
        self.0.commands.len()
    }
}

/// Finishes pending command buffers sequentially, preserving their order.
///
/// Used on wasm, where wgpu command encoders and buffers are `!Send` and so
/// cannot be finished across task pool threads.
#[cfg(target_family = "wasm")]
fn finish_sequential(
    commands: impl Iterator<Item = PendingCommandBuffer>,
) -> impl Iterator<Item = CommandBuffer> {
    commands.into_iter().map(|command| match command {
        PendingCommandBuffer::Buffer(command_buffer) => command_buffer,
        PendingCommandBuffer::Encoder { encoder, .. } => encoder.finish(),
        PendingCommandBuffer::Finishing(finishing) => finishing
            .wait()
            .unwrap_or_else(|payload| std::panic::resume_unwind(payload)),
    })
}

/// Finishes pending command encoders in parallel on the [`ComputeTaskPool`],
/// then reassembles the command buffers in their original order.
///
/// This thread finishes all encoders that no other thread has started, and then waits for the rest.
#[cfg(not(target_family = "wasm"))]
fn finish_parallel(
    commands: impl Iterator<Item = PendingCommandBuffer>,
) -> impl Iterator<Item = CommandBuffer> {
    let mut command_buffers = Vec::with_capacity(commands.size_hint().0);
    let mut finishing_encoders = Vec::new();
    let finished_encoders = ComputeTaskPool::get().batch_scope(|scope| {
        for (index, command) in commands.into_iter().enumerate() {
            match command {
                PendingCommandBuffer::Buffer(command_buffer) => {
                    command_buffers.push((index, command_buffer));
                }
                PendingCommandBuffer::Encoder {
                    encoder,
                    #[cfg(feature = "trace")]
                    name,
                } => {
                    scope.spawn(move || {
                        #[cfg(feature = "trace")]
                        let _span =
                            info_span!("finish_command_buffer", system = name.as_ref()).entered();
                        Some((index, encoder.finish()))
                    });
                }
                PendingCommandBuffer::Finishing(finishing) => {
                    if !finishing.is_started() {
                        let finishing = finishing.clone();
                        scope.spawn(move || {
                            finishing.run();
                            None
                        });
                    }
                    finishing_encoders.push((index, finishing));
                }
            }
        }
    });

    command_buffers.extend(finished_encoders.into_iter().flatten());

    // Wait for all of these before propagating a panic of one of them. If one of the encoders that
    // were not handed to a `CommandFinisher` panicked, then `batch_scope` has already unwound.
    let finished_encoders: Vec<_> = finishing_encoders
        .into_iter()
        .map(|(index, finishing)| (index, finishing.wait()))
        .collect();
    for (index, result) in finished_encoders {
        match result {
            Ok(command_buffer) => command_buffers.push((index, command_buffer)),
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }

    command_buffers.sort_unstable_by_key(|(index, _)| *index);
    command_buffers
        .into_iter()
        .map(|(_, command_buffer)| command_buffer)
}

#[derive(Default)]
struct RenderContextStateInner {
    command_encoder: Option<CommandEncoder>,
    commands: Vec<PendingCommandBuffer>,
    render_device: Option<RenderDevice>,
    finish_time: FinishTime,
}

impl RenderContextStateInner {
    fn flush_encoder(&mut self) {
        if let Some(encoder) = self.command_encoder.take() {
            self.commands.push(PendingCommandBuffer::Encoder {
                encoder,
                #[cfg(feature = "trace")]
                name: "RenderContextState::flush_encoder".into(),
            });
        }
    }

    /// Like [`Self::flush_encoder`], but other threads may finish the encoder from now on.
    fn finish_encoder(&mut self, finisher: &CommandFinisher, system_name: &str) {
        if let Some(encoder) = self.command_encoder.take() {
            let finishing = finisher.finish(encoder, system_name, &self.finish_time);
            self.commands
                .push(PendingCommandBuffer::Finishing(finishing));
        }
    }
}

wgpu_wrapper!(struct WgpuRenderContextStateInner(RenderContextStateInner));

/// A resource that holds the current render context state, including command encoder and command buffers.
/// This is used internally by the [`RenderContext`] system parameter. Implements [`SystemBuffer`] to
/// append command buffers and unfinished encoders in topological system order. Pending encoders are
/// finished in parallel, either by a [`CommandFinisher`] once their system is done, or immediately
/// before submission.
pub struct RenderContextState(WgpuRenderContextStateInner);

impl Default for RenderContextState {
    fn default() -> Self {
        Self(WgpuRenderContextStateInner::new(
            RenderContextStateInner::default(),
        ))
    }
}

impl RenderContextState {
    fn command_encoder(&mut self, label: &str) -> &mut CommandEncoder {
        let render_device = self
            .0
            .render_device
            .clone()
            .expect("RenderDevice must be set before accessing command_encoder");

        self.0.command_encoder.get_or_insert_with(|| {
            render_device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
        })
    }
}

impl SystemBuffer for RenderContextState {
    fn queue(&mut self, _system_meta: &SystemMeta, mut world: DeferredWorld) {
        #[cfg(feature = "trace")]
        let _span =
            info_span!("RenderContextState::apply", system = %_system_meta.name()).entered();

        let inner = &mut *self.0;

        inner.flush_encoder();

        #[cfg(feature = "trace")]
        for command in &mut inner.commands {
            if let PendingCommandBuffer::Encoder { name, .. } = command {
                *name = _system_meta.name().clone().into();
            }
        }

        if !inner.commands.is_empty() {
            let mut pending = world.resource_mut::<PendingCommandBuffers>();
            pending.append(&mut inner.commands);
        }

        inner.render_device = None;
    }
}

/// A system parameter that provides access to a command encoder and render device for issuing
/// rendering commands inside any system running beneath the root [`super::RenderGraph`] schedule in the
/// [`super::render_system`] system.
#[derive(SystemParam)]
pub struct RenderContext<'w, 's> {
    state: Deferred<'s, RenderContextState>,
    system_name: SystemName,
    render_device: Res<'w, RenderDevice>,
    diagnostics_recorder: Option<Res<'w, DiagnosticsRecorder>>,
    command_finisher: Option<Res<'w, CommandFinisher>>,
}

impl Drop for RenderContext<'_, '_> {
    fn drop(&mut self) {
        // After a panic, or without a `CommandFinisher`, the encoder is flushed when the state is
        // applied. That is too late to start here, as it only happens after the whole schedule.
        if !std::thread::panicking() && self.command_finisher.is_some() {
            self.flush_encoder();
        }
    }
}

impl<'w, 's> RenderContext<'w, 's> {
    fn ensure_device(&mut self) {
        if self.state.0.render_device.is_none() {
            self.state.0.render_device = Some(self.render_device.clone());
        }
    }

    fn flush_encoder(&mut self) {
        match &self.command_finisher {
            Some(finisher) => self
                .state
                .0
                .finish_encoder(finisher, self.system_name.as_str()),
            None => self.state.0.flush_encoder(),
        }
    }

    /// Returns the render device associated with this render context.
    pub fn render_device(&self) -> &RenderDevice {
        &self.render_device
    }

    /// Returns the diagnostics recorder, if available.
    pub fn diagnostic_recorder(&self) -> Option<Res<'w, DiagnosticsRecorder>> {
        self.diagnostics_recorder.as_ref().map(Res::clone)
    }

    /// Returns the current command encoder, creating one if it does not already exist.
    pub fn command_encoder(&mut self) -> &mut CommandEncoder {
        self.ensure_device();
        self.state.command_encoder(self.system_name.as_str())
    }

    /// Begins a tracked render pass with the given descriptor.
    pub fn begin_tracked_render_pass<'a>(
        &'a mut self,
        descriptor: RenderPassDescriptor<'_>,
    ) -> TrackedRenderPass<'a> {
        self.ensure_device();

        let command_encoder = self.state.0.command_encoder.get_or_insert_with(|| {
            self.render_device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some(self.system_name.as_str()),
                })
        });

        let render_pass = command_encoder.begin_render_pass(&descriptor);
        TrackedRenderPass::new(&self.render_device, render_pass)
    }

    /// Adds a finished command buffer to be submitted later.
    pub fn add_command_buffer(&mut self, command_buffer: CommandBuffer) {
        self.flush_encoder();
        self.state
            .0
            .commands
            .push(PendingCommandBuffer::Buffer(command_buffer));
    }
}

/// A system parameter that can be used to explicitly flush pending command buffers to the render queue.
/// This is typically not necessary, as command buffers are automatically flushed at the end of each
/// render system. However, in some cases it may be useful to flush command buffers earlier.
#[derive(SystemParam)]
pub struct FlushCommands<'w> {
    pending: ResMut<'w, PendingCommandBuffers>,
    queue: Res<'w, super::RenderQueue>,
}

impl<'w> FlushCommands<'w> {
    /// Flushes all pending command buffers to the render queue.
    pub fn flush(&mut self) {
        let mut buffers = self.pending.finish().peekable();
        if buffers.peek().is_some() {
            self.queue.submit(buffers);
        }
    }
}

/// The entity corresponding to the current view being rendered.
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq, Deref, DerefMut)]
pub struct CurrentView(pub Entity);

/// A query that fetches components for the entity corresponding to the current view being rendered,
/// as defined by the [`CurrentView`] resource, equivalent to `query.get(current_view.entity())`.
pub struct ViewQuery<'w, 's, D: QueryData, F: QueryFilter = ()> {
    entity: Entity,
    item: D::Item<'w, 's>,
    _filter: PhantomData<F>,
}

impl<'w, 's, D: QueryData, F: QueryFilter> ViewQuery<'w, 's, D, F> {
    #[inline]
    pub fn entity(&self) -> Entity {
        self.entity
    }

    #[inline]
    pub fn into_inner(self) -> D::Item<'w, 's> {
        self.item
    }
}

pub struct ViewQueryState<D: QueryData, F: QueryFilter> {
    resource_id: ComponentId,
    query_state: QueryState<D, F>,
}

// SAFETY: ViewQuery accesses the CurrentView resource (read) and query components.
// Access is properly registered in init_access.
unsafe impl<'a, D: QueryData + 'static, F: QueryFilter + 'static> SystemParam
    for ViewQuery<'a, '_, D, F>
{
    type State = ViewQueryState<D, F>;
    type Item<'w, 's> = ViewQuery<'w, 's, D, F>;
    const EXCLUSIVITY: SystemParamExclusivity = SystemParamExclusivity::Never;

    fn init_state(world: &mut World) -> Self::State {
        ViewQueryState {
            resource_id: Res::<CurrentView>::init_state(world),
            query_state: Query::init_state(world),
        }
    }

    fn init_access(
        state: &Self::State,
        system_meta: &mut SystemMeta,
        system_access: &mut SystemAccess,
    ) -> Result<(), SystemParamAccessConflict> {
        Res::<CurrentView>::init_access(&state.resource_id, system_meta, system_access)?;
        Query::init_access(&state.query_state, system_meta, system_access)?;
        Ok(())
    }

    #[inline]
    unsafe fn get_param<'w, 's>(
        state: &'s mut Self::State,
        system_meta: &SystemMeta,
        world: UnsafeWorldCell<'w>,
        change_tick: Tick,
    ) -> Result<Self::Item<'w, 's>, SystemParamValidationError> {
        // SAFETY: We have registered resource read access in init_access
        let current_view = unsafe {
            Res::<CurrentView>::get_param(&mut state.resource_id, system_meta, world, change_tick)
        }
        .map_err(|_| {
            SystemParamValidationError::skipped::<Self>("CurrentView resource not present")
        })?;

        let entity = current_view.entity();

        // SAFETY: Query state access is properly registered in init_access.
        // The caller ensures the world matches the one used in init_state.
        let query =
            unsafe { Query::get_param(&mut state.query_state, system_meta, world, change_tick) }?;
        let item = query.get_inner(entity).map_err(|_| {
            SystemParamValidationError::skipped::<Self>("Current view entity does not match query")
        })?;

        Ok(ViewQuery {
            entity,
            item,
            _filter: PhantomData,
        })
    }
}

// SAFETY: ViewQuery with ReadOnlyQueryData only reads from the world.
unsafe impl<'w, 's, D: bevy_ecs::query::ReadOnlyQueryData + 'static, F: QueryFilter + 'static>
    bevy_ecs::system::ReadOnlySystemParam for ViewQuery<'w, 's, D, F>
{
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{renderer::RenderQueue, test_utils::create_dummy_device};
    use alloc::sync::Arc;
    use bevy_ecs::schedule::ScheduleBuildSettings;
    use bevy_tasks::TaskPool;
    use std::sync::Mutex;
    use wgpu::PollType;

    /// The numbers of the submitted encoders, in order.
    #[derive(Resource, Clone, Default)]
    struct Submitted(Arc<Mutex<Vec<usize>>>);

    impl Submitted {
        fn track(&self, encoder: &CommandEncoder, number: usize) {
            let submitted = self.0.clone();
            encoder.on_submitted_work_done(move || submitted.lock().unwrap().push(number));
        }
    }

    fn pass<const NUMBER: usize>(mut ctx: RenderContext, submitted: Res<Submitted>) {
        submitted.track(ctx.command_encoder(), NUMBER);
    }

    /// Records before and after a command buffer from elsewhere, like an upscaler does.
    fn external_pass(mut ctx: RenderContext, submitted: Res<Submitted>) {
        submitted.track(ctx.command_encoder(), 3);
        let encoder = ctx
            .render_device()
            .create_command_encoder(&Default::default());
        submitted.track(&encoder, 4);
        ctx.add_command_buffer(encoder.finish());
        submitted.track(ctx.command_encoder(), 5);
    }

    fn test_world() -> World {
        ComputeTaskPool::get_or_init(TaskPool::new);
        let (device, queue) = create_dummy_device();
        let mut world = World::new();
        world.insert_resource(device);
        world.insert_resource(queue);
        world.init_resource::<PendingCommandBuffers>();
        world.init_resource::<Submitted>();
        world
    }

    fn push_encoder(world: &mut World, number: usize) {
        let encoder = world
            .resource::<RenderDevice>()
            .create_command_encoder(&Default::default());
        world.resource::<Submitted>().track(&encoder, number);
        world
            .resource_mut::<PendingCommandBuffers>()
            .push_encoder(encoder, "test");
    }

    /// Runs a schedule like that of a camera, and checks the order of submission.
    fn render_frames(mut world: World) {
        let mut schedule = Schedule::default();
        schedule.set_build_settings(ScheduleBuildSettings {
            auto_insert_apply_deferred: false,
            ..Default::default()
        });
        schedule.add_systems((pass::<1>, pass::<2>, external_pass, pass::<6>, pass::<7>).chain());

        for _ in 0..50 {
            push_encoder(&mut world, 0);
            schedule.run(&mut world);
            push_encoder(&mut world, 8);

            let command_buffers: Vec<_> = world
                .resource_mut::<PendingCommandBuffers>()
                .finish()
                .collect();
            world.resource::<RenderQueue>().submit(command_buffers);
            world
                .resource::<RenderDevice>()
                .poll(PollType::wait_indefinitely())
                .unwrap();
            let submitted = core::mem::take(&mut *world.resource::<Submitted>().0.lock().unwrap());
            assert_eq!(submitted, [0, 1, 2, 3, 4, 5, 6, 7, 8]);
        }
    }

    #[test]
    fn submits_in_system_order() {
        render_frames(test_world());
    }

    #[cfg(all(not(target_family = "wasm"), feature = "multi_threaded"))]
    #[test]
    fn submits_in_system_order_when_finished_early() {
        let mut world = test_world();
        let finisher = CommandFinisher::always_wake();
        finisher.set_render_thread();
        world.insert_resource(finisher);
        render_frames(world);
    }

    #[cfg(all(not(target_family = "wasm"), feature = "multi_threaded"))]
    #[test]
    fn encoders_are_handed_over_when_the_system_is_done() {
        let mut world = test_world();
        world.insert_resource(CommandFinisher::default());
        let mut schedule = Schedule::default();
        schedule.add_systems(external_pass);

        schedule.run(&mut world);
        let pending = &world.resource::<PendingCommandBuffers>().0.commands;
        assert!(matches!(
            pending[..],
            [
                PendingCommandBuffer::Finishing(_),
                PendingCommandBuffer::Buffer(_),
                PendingCommandBuffer::Finishing(_),
            ]
        ));

        world.remove_resource::<CommandFinisher>();
        world.resource_mut::<PendingCommandBuffers>().0.commands = Vec::new();
        schedule.run(&mut world);
        let pending = &world.resource::<PendingCommandBuffers>().0.commands;
        assert!(matches!(
            pending[..],
            [
                PendingCommandBuffer::Encoder { .. },
                PendingCommandBuffer::Buffer(_),
                PendingCommandBuffer::Encoder { .. },
            ]
        ));
    }

    #[cfg(all(not(target_family = "wasm"), feature = "multi_threaded"))]
    #[test]
    fn validation_errors_reach_the_error_handler() {
        let mut world = test_world();
        let finisher = CommandFinisher::always_wake();
        finisher.set_render_thread();
        world.insert_resource(finisher);
        let errors = Arc::new(Mutex::new(0));
        let device = world.resource::<RenderDevice>().clone();
        let counter = errors.clone();
        device
            .wgpu_device()
            .on_uncaptured_error(Arc::new(move |_| *counter.lock().unwrap() += 1));

        let mut schedule = Schedule::default();
        schedule.add_systems(|mut ctx: RenderContext| {
            // This group is never popped, which is only noticed when the encoder is finished.
            ctx.command_encoder().push_debug_group("test");
        });
        schedule.run(&mut world);
        let mut pending = world.resource_mut::<PendingCommandBuffers>();
        assert_eq!(pending.finish().count(), 1);
        assert_eq!(*errors.lock().unwrap(), 1);
    }

    #[cfg(all(not(target_family = "wasm"), feature = "multi_threaded"))]
    #[test]
    fn a_panic_surfaces_after_all_encoders_are_finished() {
        let mut world = test_world();
        push_encoder(&mut world, 0);
        let mut pending = world.resource_mut::<PendingCommandBuffers>();
        let panicking = FinishingCommandBuffer::from_work(|| panic!("finish panicked"));
        let slow = FinishingCommandBuffer::from_work(|| {
            std::thread::sleep(Duration::from_millis(20));
            panic!("a later panic");
        });
        pending.append(&mut vec![
            PendingCommandBuffer::Finishing(panicking),
            PendingCommandBuffer::Finishing(slow.clone()),
        ]);

        let result = std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| {
            pending.finish().count()
        }));
        let payload = result.unwrap_err();
        assert_eq!(payload.downcast_ref(), Some(&"finish panicked"));
        assert!(slow.is_started());

        // The next frame is not affected.
        assert!(pending.is_empty());
        push_encoder(&mut world, 1);
        let mut pending = world.resource_mut::<PendingCommandBuffers>();
        assert_eq!(pending.finish().count(), 1);
    }

    #[test]
    fn measures_only_calls_that_finish_encoders() {
        let mut world = test_world();
        let device = world.resource::<RenderDevice>().clone();
        let mut pending = world.resource_mut::<PendingCommandBuffers>();
        pending.0.finish_timer = Some(FinishTimer::default());

        assert_eq!(pending.finish().count(), 0);
        assert_eq!(pending.last_finish_wait(), None);

        pending.push_encoder(device.create_command_encoder(&Default::default()), "test");
        let command_buffers: Vec<_> = pending.finish().collect();
        assert_eq!(command_buffers.len(), 1);
        let wait = pending.last_finish_wait();
        assert!(wait.is_some());

        pending.push(command_buffers);
        assert_eq!(pending.finish().count(), 1);
        assert_eq!(pending.last_finish_wait(), wait);
        assert_eq!(pending.0.finish_timer.as_ref().unwrap().waits.len(), 1);
    }
}
