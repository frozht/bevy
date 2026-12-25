//! Helpers for this crate's unit tests.

use bevy_platform::future::block_on;
use bevy_render::renderer::{RenderDevice, RenderQueue};
use bevy_utils::default;

/// Creates a dummy [`RenderDevice`] and [`RenderQueue`] on `wgpu`'s noop backend, which needs no GPU.
///
/// Keep the queue if the test records commands: `wgpu` needs it for that.
pub fn create_dummy_device() -> (RenderDevice, RenderQueue) {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::NOOP,
        flags: default(),
        memory_budget_thresholds: default(),
        display: None,
        backend_options: wgpu::BackendOptions {
            noop: wgpu::NoopBackendOptions {
                enable: true,
                ..default()
            },
            ..default()
        },
    });
    let adapter = block_on(instance.request_adapter(&default())).unwrap();
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..default()
    }))
    .unwrap();
    (RenderDevice::from(device), RenderQueue::new(queue))
}
