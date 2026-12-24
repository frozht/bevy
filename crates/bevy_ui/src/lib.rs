#![expect(missing_docs, reason = "Not all docs are written yet, see #3492.")]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(
    html_logo_url = "https://bevy.org/assets/icon.png",
    html_favicon_url = "https://bevy.org/assets/icon.png"
)]

//! This crate contains Bevy's UI system, which can be used to create UI for both 2D and 3D games
//! # Basic usage
//! Spawn UI elements with [`widget::Button`], [`ImageNode`](widget::ImageNode), [`Text`](prelude::Text) and [`Node`]
//! This UI is laid out with the Flexbox and CSS Grid layout models (see <https://cssreference.io/flexbox/>)

extern crate alloc;

pub mod auto_directional_navigation;
pub mod interaction_states;
pub mod measurement;
pub mod update;
pub mod widget;

pub mod gradients;
#[cfg(feature = "bevy_picking")]
pub mod picking_backend;
pub mod ui_transform;

use bevy_derive::{Deref, DerefMut};
#[cfg(feature = "bevy_picking")]
use bevy_picking::PickingSystems;
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
mod accessibility;
pub use accessibility::AccessibilityUiSystems;
mod focus;
mod geometry;
mod layout;
mod scroll_into_view;
mod stack;
mod ui_node;
mod val;

use bevy_text::{detect_text_needs_rerender, EditableTextSystems};
pub use focus::*;
pub use geometry::*;
pub use gradients::*;
pub use interaction_states::{
    Checkable, Checked, Expandable, Expanded, InteractionDisabled, Pressed, Selectable, Selected,
};
pub use layout::*;
pub use measurement::*;
pub use scroll_into_view::{ScrollIntoView, ScrollIntoViewContainer};
pub use ui_node::*;
pub use ui_transform::*;
pub use val::*;
pub use widget::TextNodeFlags;

/// The UI prelude.
///
/// This includes the most common types in this crate, re-exported for your convenience.
pub mod prelude {
    pub use crate::accessibility::AccessibleLabel;
    #[doc(hidden)]
    #[cfg(feature = "bevy_picking")]
    pub use crate::picking_backend::{UiPickingCamera, UiPickingPlugin, UiPickingSettings};
    #[doc(hidden)]
    pub use crate::widget::{Text, TextShadow, TextUiReader, TextUiWriter};
    #[expect(
        deprecated,
        reason = "Should be removed after 0.20 is released when Button & Interaction are removed."
    )]
    #[doc(hidden)]
    pub use crate::{widget::Button, Interaction};
    #[doc(hidden)]
    pub use {
        crate::{
            geometry::*,
            gradients::*,
            ui_node::*,
            ui_transform::*,
            val::*,
            widget::{ImageNode, InlineImage, Label, NodeImageMode, ViewportNode},
            UiScale,
        },
        // `bevy_sprite` re-exports for texture slicing
        bevy_sprite::{BorderRect, SliceScaleMode, SpriteImageMode, TextureSlicer},
        bevy_text::{EmSize, RemSize, TextBackgroundColor},
    };
}

use bevy_app::{prelude::*, HierarchyPropagatePlugin, PropagateSet};
use bevy_camera::CameraUpdateSystems;
use bevy_ecs::prelude::*;
use bevy_input::InputSystems;
use layout::clipping::update_clipping_system;
use stack::ui_stack_system;
pub use stack::{ComputedStackIndex, UiStack};
use update::propagate_ui_target_cameras;

/// The basic plugin for Bevy UI
#[derive(Default)]
pub struct UiPlugin;

/// The label enum labeling the types of systems in the Bevy UI
#[derive(Debug, Hash, PartialEq, Eq, Clone, SystemSet)]
pub enum UiSystems {
    /// After this label, input interactions with UI entities have been updated for this frame.
    ///
    /// Runs in [`PreUpdate`].
    Focus,
    /// All UI systems in [`PostUpdate`] will run in or after this label.
    Prepare,
    /// Propagate UI component values needed by layout.
    Propagate,
    /// Update content requirements before layout.
    Content,
    /// After this label, the UI layout state has been updated.
    ///
    /// Runs in [`PostUpdate`].
    Layout,
    /// After this, UI clipping has been updated.
    ///
    /// Runs in [`PostUpdate`]
    Clipping,
    /// UI systems ordered after `UiSystems::Layout` and `UiSystems::Clipping`.
    ///
    /// Runs in [`PostUpdate`].
    PostLayout,
    /// After this label, the [`UiStack`] resource has been updated.
    ///
    /// Runs in [`PostUpdate`].
    Stack,
}

/// The current scale of the UI.
///
/// A multiplier to fixed-sized UI values.
/// **Note:** This will only affect fixed UI values like [`Val::Px`]
#[derive(Debug, Reflect, Resource, Deref, DerefMut)]
#[reflect(Resource, Debug, Default)]
pub struct UiScale(pub f32);

impl Default for UiScale {
    fn default() -> Self {
        Self(1.0)
    }
}

// Marks systems that can be ambiguous with [`widget::text_system`] if the `bevy_text` feature is enabled.
// See https://github.com/bevyengine/bevy/pull/11391 for more details.
#[derive(SystemSet, Debug, Hash, PartialEq, Eq, Clone)]
struct AmbiguousWithText;

#[derive(SystemSet, Debug, Hash, PartialEq, Eq, Clone)]
struct AmbiguousWithUpdateText2dLayout;

impl Plugin for UiPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<UiScale>()
            .init_resource::<UiStack>()
            .init_resource::<UiRoots>()
            .register_required_components::<
                bevy_text::EditableText,
                widget::EditableTextContentSizeState,
            >()
            .configure_sets(
                PostUpdate,
                (
                    CameraUpdateSystems,
                    UiSystems::Prepare,
                    UiSystems::Propagate,
                    UiSystems::Content,
                    UiSystems::Layout,
                    UiSystems::Clipping,
                    UiSystems::PostLayout,
                )
                    .chain_weak(),
            )
            .configure_sets(
                PostUpdate,
                PropagateSet::<ComputedUiTargetCamera>::default().in_set(UiSystems::Propagate),
            )
            .add_plugins(HierarchyPropagatePlugin::<ComputedUiTargetCamera>::new(
                PostUpdate,
            ))
            .configure_sets(
                PostUpdate,
                PropagateSet::<ComputedUiRenderTargetInfo>::default().in_set(UiSystems::Propagate),
            )
            .add_plugins(HierarchyPropagatePlugin::<ComputedUiRenderTargetInfo>::new(
                PostUpdate,
            ))
            .add_systems(
                PreUpdate,
                ui_focus_system.in_set(UiSystems::Focus).after(InputSystems),
            );

        #[cfg(feature = "bevy_picking")]
        app.add_plugins(picking_backend::UiPickingPlugin)
            .add_systems(
                First,
                widget::viewport_picking.in_set(PickingSystems::PostInput),
            );

        app.add_systems(
            PostUpdate,
            (
                propagate_ui_target_cameras
                    .in_set(UiSystems::Prepare)
                    .before(bevy_app::TransformGizmoRenderStep),
                clear_transient_dirty_flags.in_set(UiSystems::Prepare),
                (
                    update_ui_roots,
                    sync_taffy_styles_with_nodes,
                    mark_dirty_ui_trees,
                    ui_layout_system.ambiguous_with(bevy_sprite::update_text2d_layout),
                    update_computed_nodes,
                    update_border_radius,
                )
                    .chain()
                    .in_set(UiSystems::Layout),
                ui_stack_system.in_set(UiSystems::Stack),
                update_clipping_system.in_set(UiSystems::Clipping),
                // Potential conflicts: `Assets<Image>`
                // They run independently since `widget::image_node_system` will only ever observe
                // its own ImageNode, and `widget::text_system` & `bevy_text::update_text2d_layout`
                // will never modify a pre-existing `Image` asset.
                widget::update_image_content_size_system
                    .in_set(UiSystems::Content)
                    .in_set(AmbiguousWithText)
                    .in_set(AmbiguousWithUpdateText2dLayout),
                // Potential conflicts: `Assets<Image>`
                // `widget::text_system` and `bevy_text::update_text2d_layout` run independently
                // since this system will only ever update viewport images.
                widget::update_viewport_render_target_size
                    .in_set(UiSystems::PostLayout)
                    .in_set(AmbiguousWithText)
                    .in_set(AmbiguousWithUpdateText2dLayout),
            ),
        );

        app.add_plugins(accessibility::AccessibilityPlugin);

        app.add_observer(interaction_states::on_add_disabled)
            .add_observer(interaction_states::on_remove_disabled)
            .add_observer(interaction_states::on_add_checkable)
            .add_observer(interaction_states::on_remove_checkable)
            .add_observer(interaction_states::on_add_checked)
            .add_observer(interaction_states::on_remove_checked)
            .add_observer(interaction_states::on_add_expandable)
            .add_observer(interaction_states::on_remove_expandable)
            .add_observer(interaction_states::on_add_expanded)
            .add_observer(interaction_states::on_remove_expanded)
            .add_observer(interaction_states::on_add_selectable)
            .add_observer(interaction_states::on_remove_selectable)
            .add_observer(interaction_states::on_add_selected)
            .add_observer(interaction_states::on_remove_selected)
            .add_observer(scroll_into_view::on_scroll_into_view)
            .add_observer(scroll_into_view::on_navigated_focus);

        build_text_interop(app);
    }
}

fn build_text_interop(app: &mut App) {
    app.add_systems(
        PostUpdate,
        (
            widget::update_inline_image_boxes
                .before(detect_text_needs_rerender)
                .in_set(UiSystems::Content),
            widget::measure_text_system
                .after(detect_text_needs_rerender)
                .after(bevy_text::load_font_assets_into_font_collection)
                .in_set(UiSystems::Content)
                // Text and Text2d are independent.
                // Potential conflict: `Assets<Image>`
                // Since both systems will only ever insert new [`Image`] assets,
                // they will never observe each other's effects.
                .ambiguous_with(bevy_sprite::update_text2d_layout)
                // We assume Text is on disjoint UI entities to ImageNode and UiTextureAtlasImage
                // FIXME: Add an archetype invariant for this https://github.com/bevyengine/bevy/issues/1481.
                .ambiguous_with(widget::update_image_content_size_system)
                .ambiguous_with(EditableTextSystems),
            widget::text_system
                .in_set(UiSystems::PostLayout)
                .after(bevy_text::load_font_assets_into_font_collection)
                .before(bevy_asset::AssetEventSet::of::<bevy_image::Image>())
                // Text2d and bevy_ui text are entirely on separate entities
                .ambiguous_with(bevy_sprite::update_text2d_layout)
                .ambiguous_with(bevy_sprite::calculate_bounds_text2d),
            (
                widget::update_editable_text_content_size,
                widget::update_editable_text_styles,
            )
                .chain()
                .in_set(UiSystems::Content)
                .after(bevy_text::load_font_assets_into_font_collection)
                .before(EditableTextSystems)
                .ambiguous_with(widget::update_image_content_size_system)
                .ambiguous_with(widget::measure_text_system)
                .ambiguous_with(bevy_sprite::update_text2d_layout),
            widget::sync_editable_text_viewports
                .after(UiSystems::Clipping)
                .before(EditableTextSystems),
            widget::update_editable_text_layout
                .in_set(UiSystems::PostLayout)
                // This is unlikely to result in real conflicts,
                // as FocusChangeEvents only mutates internal state of InputFocus,
                // and editable_text_system only reads from it.
                // However, in case this changes in the future, this is a safer choice,
                // as editable_text_system or related systems could generate focus changes
                // which should be processed ASAP.
                .before(bevy_input_focus::InputFocusSystems::FocusChangeEvents)
                .before(bevy_asset::AssetEventSet::of::<bevy_image::Image>())
                .ambiguous_with(widget::text_system)
                .ambiguous_with(bevy_sprite::update_text2d_layout)
                .ambiguous_with(bevy_sprite::calculate_bounds_text2d),
            sync_font_size_to_em_size
                .in_set(UiSystems::Content)
                .after(bevy_text::load_font_assets_into_font_collection),
        ),
    );

    app.configure_sets(
        PostUpdate,
        AmbiguousWithText.ambiguous_with(widget::text_system),
    );

    app.configure_sets(
        PostUpdate,
        AmbiguousWithUpdateText2dLayout.ambiguous_with(bevy_sprite::update_text2d_layout),
    );

    // We cannot set this up in bevy_text as this would create a circular dependency between bevy_ui and bevy_text
    app.configure_sets(
        PostUpdate,
        EditableTextSystems
            .after(UiSystems::Layout)
            .before(UiSystems::PostLayout),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_asset::{AssetEvent, AssetEventSet, AssetEventSystems, AssetPlugin};
    use bevy_camera::{
        visibility::{calculate_bounds, VisibilityPlugin},
        Camera, Camera2d, ComputedCameraValues, RenderTargetInfo,
    };
    use bevy_ecs::schedule::{
        graph::Direction, InternedSystemSet, NodeId, Schedule, ScheduleBuildMetadata,
    };
    use bevy_image::{Image, ImagePlugin};
    use bevy_math::UVec2;
    use bevy_mesh::{mark_3d_meshes_as_changed_if_their_assets_changed, Mesh, MeshPlugin};
    use bevy_platform::collections::HashSet;
    use bevy_sprite::SpritePlugin;
    use bevy_text::{FontAtlasSet, TextPlugin};
    use bevy_time::{Real, Time};
    use bevy_transform::TransformPlugin;

    fn app() -> App {
        let mut app = App::new();
        app.add_plugins((
            TaskPoolPlugin::default(),
            AssetPlugin::default(),
            ImagePlugin::default(),
            MeshPlugin,
            TransformPlugin,
            VisibilityPlugin,
            TextPlugin,
            SpritePlugin,
            UiPlugin,
        ))
        .init_resource::<Time<Real>>();
        app
    }

    /// Whether the built schedule runs a system in `before` before one in `after`, through any path
    /// of sets, systems and automatically inserted sync points.
    fn is_ordered(
        schedule: &Schedule,
        metadata: &ScheduleBuildMetadata,
        before: InternedSystemSet,
        after: InternedSystemSet,
    ) -> bool {
        let hierarchy = schedule.graph().hierarchy().graph();
        let dependency = schedule.graph().dependency().graph();
        let members = |set: InternedSystemSet| {
            let key = schedule.graph().system_sets.get_key(set).unwrap();
            let members: Vec<_> = hierarchy
                .neighbors_directed(NodeId::Set(key), Direction::Outgoing)
                .collect();
            assert!(!members.is_empty(), "{set:?} is empty");
            members
        };

        let mut reached = HashSet::<NodeId>::default();
        let mut pending = members(before);
        while let Some(node) = pending.pop() {
            if !reached.insert(node) {
                continue;
            }
            pending.extend(hierarchy.neighbors_directed(node, Direction::Outgoing));
            // What runs after a set also runs after everything in that set.
            let mut containing = vec![node];
            while let Some(node) = containing.pop() {
                pending.extend(dependency.neighbors_directed(node, Direction::Outgoing));
                containing.extend(hierarchy.neighbors_directed(node, Direction::Incoming));
            }
            pending.extend(
                metadata
                    .edges_added_by_build_passes
                    .iter()
                    .filter(|(from, _)| NodeId::System(*from) == node)
                    .map(|(_, to)| NodeId::System(*to)),
            );
        }
        members(after).iter().any(|node| reached.contains(node))
    }

    #[test]
    fn meshes_do_not_wait_for_text() {
        fn before_all_events() {}
        fn after_all_events() {}

        let mut app = app();
        app.add_systems(
            PostUpdate,
            (
                before_all_events.before(AssetEventSystems),
                after_all_events.after(AssetEventSystems),
            ),
        );
        app.world_mut().schedule_scope(PostUpdate, |world, schedule| {
            let metadata = schedule.initialize(world).unwrap().unwrap();
            let is_ordered = |before, after| is_ordered(schedule, &metadata, before, after);

            let image_events = AssetEventSet::of::<Image>().intern();
            let mesh_events = AssetEventSet::of::<Mesh>().intern();
            let before_all_events = before_all_events.into_system_set().intern();
            let after_all_events = after_all_events.into_system_set().intern();
            let text_systems = [
                widget::text_system.into_system_set().intern(),
                widget::update_editable_text_layout.into_system_set().intern(),
                bevy_sprite::update_text2d_layout.into_system_set().intern(),
            ];
            let mesh_systems = [
                calculate_bounds.into_system_set().intern(),
                mark_3d_meshes_as_changed_if_their_assets_changed
                    .into_system_set()
                    .intern(),
            ];

            for text_system in text_systems {
                assert!(is_ordered(text_system, image_events));
                assert!(is_ordered(text_system, after_all_events));
                assert!(!is_ordered(text_system, mesh_events));
                for mesh_system in mesh_systems {
                    assert!(!is_ordered(text_system, mesh_system));
                }
            }
            for mesh_system in mesh_systems {
                assert!(is_ordered(mesh_events, mesh_system));
                assert!(is_ordered(before_all_events, mesh_system));
            }
        });
    }

    #[test]
    fn glyph_images_send_their_events_in_the_same_frame() {
        let mut app = app();
        app.world_mut().spawn((
            Camera2d,
            Camera {
                computed: ComputedCameraValues {
                    target_info: Some(RenderTargetInfo {
                        physical_size: UVec2::splat(1000),
                        scale_factor: 1.0,
                    }),
                    ..Default::default()
                },
                ..Default::default()
            },
        ));
        app.world_mut().spawn(prelude::Text::new("text"));

        // It takes more than one frame until the text is drawn. The messages accumulate, as only
        // `PostUpdate` runs.
        for _ in 0..4 {
            app.world_mut().run_schedule(PostUpdate);
            let events = app.world().resource::<Messages<AssetEvent<Image>>>();
            for atlas in app.world().resource::<FontAtlasSet>().values().flatten() {
                let id = atlas.texture.id();
                assert!(events
                    .iter_current_update_messages()
                    .any(|event| event.is_added(id)));
            }
        }
        assert!(!app.world().resource::<FontAtlasSet>().is_empty());
    }
}
