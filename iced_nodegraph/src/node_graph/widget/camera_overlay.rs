//! [`CameraOverlay`]: camera-aware wrapper for node pop-out overlays.

use super::*;

/// Camera-aware wrapper for node pop-out overlays (combo box menus, tooltips).
///
/// Node elements lay out - and produce their overlays - in the widget's
/// layout-absolute space, while node content is drawn through the camera
/// transform. This wrapper applies that same transform to the pop-out so it
/// stays anchored to and scales with the node beneath it, and maps the screen
/// cursor back into layout-absolute space for the wrapped overlay's
/// hit-testing (the inverse of the draw transform, mirroring
/// [`Camera2D::cursor_screen_to_layout`]).
///
/// An overlay lays itself out when it is made, against the window size handed
/// to `Widget::overlay`. The graph hands on that size divided by zoom, because
/// the content places itself in layout-absolute space: a menu deciding whether
/// it fits below its anchor has to be told that, or at zoom 2 it believes it
/// has twice the space.
///
/// The region's ORIGIN is the accepted limitation: only a `Size` is handed on,
/// so under pan the content is told how much room it has but not where the room
/// starts, and an edge-flip decision can misjudge by the pan distance.
pub(super) struct CameraOverlay<'a, Message, Renderer> {
    pub(super) content: overlay::Element<'a, Message, Theme, Renderer>,
    pub(super) camera: crate::node_graph::camera::Camera2D,
}

impl<Message, Renderer> overlay::Overlay<Message, Theme, Renderer>
    for CameraOverlay<'_, Message, Renderer>
where
    Renderer: iced_wgpu::core::renderer::Renderer,
{
    fn draw(
        &self,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        cursor: mouse::Cursor,
    ) {
        let cursor = self.camera.cursor_screen_to_layout(cursor);
        renderer.with_transformation(self.camera.layer_transformation(), |renderer| {
            self.content
                .as_overlay()
                .draw(renderer, theme, style, cursor);
        });
    }

    fn update(
        &mut self,
        event: &Event,
        cursor: mouse::Cursor,
        renderer: &Renderer,
        shell: &mut Shell<'_, Message>,
    ) {
        let cursor = self.camera.cursor_screen_to_layout(cursor);
        self.content
            .as_overlay_mut()
            .update(event, cursor, renderer, shell);
    }

    fn mouse_interaction(&self, cursor: mouse::Cursor, renderer: &Renderer) -> mouse::Interaction {
        let cursor = self.camera.cursor_screen_to_layout(cursor);
        self.content
            .as_overlay()
            .mouse_interaction(cursor, renderer)
    }

    fn operate(&mut self, renderer: &Renderer, operation: &mut dyn widget::Operation) {
        self.content.as_overlay_mut().operate(renderer, operation);
    }

    fn overlay<'c>(
        &'c mut self,
        renderer: &Renderer,
    ) -> Vec<overlay::Element<'c, Message, Theme, Renderer>> {
        let camera = self.camera;
        self.content
            .as_overlay_mut()
            .overlay(renderer)
            .into_iter()
            .map(|content| {
                overlay::Element::new(Box::new(CameraOverlay { content, camera })
                    as Box<dyn overlay::Overlay<_, _, _>>)
            })
            .collect()
    }

    fn index(&self) -> f32 {
        self.content.as_overlay().index()
    }
}
