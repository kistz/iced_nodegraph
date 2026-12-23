//! Overlay-forwarding tests: NodeGraph must hand each node's pop-out overlay
//! (combo box menu, tooltip, vanilla `menu`, ...) up through `Widget::overlay`,
//! wrapped in the camera transform. The wrapper has three jobs, one test each:
//!
//! 1. forward only when a child actually produces an overlay (else `None`),
//! 2. draw the pop-out through the same world->screen transform as node content,
//!    so it anchors to and scales with the node beneath it,
//! 3. map the screen cursor back into layout space (the inverse transform) for
//!    the wrapped overlay's hit-testing.
//!
//! Like the sibling recording-renderer tests, these use a fake renderer: the
//! guarantees live in the overlay element's presence, the absolute rect it
//! draws at, and the cursor it receives -- not in pixel output.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use iced::advanced::renderer::Renderer as _;
use iced::advanced::widget::{self, Tree, Widget};
use iced::advanced::{Layout, layout, mouse, overlay, renderer};
use iced::{Background, Color, Element, Length, Point, Rectangle, Size, Theme, Vector};

use iced_nodegraph::{NodeGraph, node};
use iced_wgpu::core::shell::{Bus, Shell, Waker};
use iced_wgpu::core::window::Headless;

mod common;

use common::record::{Recorded, Recorder};

// ---------------------------------------------------------------------------
// An overlay that paints a 10x10 quad at a fixed anchor and records what it was
// handed. The anchor is captured (in layout-absolute space) when the host
// widget produces the overlay.
// ---------------------------------------------------------------------------

/// What a probe records about the frame it was drawn in.
#[derive(Default)]
struct ProbeLog {
    /// Cursor the overlay's `update` received.
    cursor: Cell<Option<Point>>,
    /// Window size the host widget was given to place its overlay in.
    window: Cell<Option<Size>>,
}

struct ProbeOverlay {
    anchor: Point,
    log: Rc<ProbeLog>,
}

impl overlay::Overlay<(), Theme, Recorder> for ProbeOverlay {
    fn draw(
        &self,
        renderer: &mut Recorder,
        _theme: &Theme,
        _style: &renderer::Style,
        _cursor: mouse::Cursor,
    ) {
        renderer.fill_quad(
            renderer::Quad {
                bounds: Rectangle::new(self.anchor, Size::new(10.0, 10.0)),
                border: iced::Border::default(),
                shadow: iced::Shadow::default(),
                snap: false,
            },
            Background::Color(Color::WHITE),
        );
    }
    fn update(
        &mut self,
        _event: &iced::Event,
        cursor: mouse::Cursor,
        _renderer: &Recorder,
        _shell: &mut Shell<'_, ()>,
    ) {
        self.log.cursor.set(cursor.position());
    }
}

// ---------------------------------------------------------------------------
// A leaf node-content widget that produces `ProbeOverlay` (mirrors combo_box /
// tooltip exposing a pop-out). The anchor it captures is its own layout
// position plus the incoming translation, exactly as the real widgets do.
// ---------------------------------------------------------------------------
struct OverlayProbe {
    log: Rc<ProbeLog>,
}

impl Widget<(), Theme, Recorder> for OverlayProbe {
    fn size(&self) -> Size<Length> {
        Size::new(Length::Fixed(40.0), Length::Fixed(20.0))
    }
    fn layout(&mut self, tree: &mut Tree, _: &Recorder, limits: &layout::Limits) {
        tree.size = limits.resolve(Length::Fixed(40.0), Length::Fixed(20.0), Size::ZERO);
    }
    fn draw(
        &self,
        _: &Tree,
        _: &mut Recorder,
        _: &Theme,
        _: &renderer::Style,
        _: Layout,
        _: mouse::Cursor,
        _: &Rectangle,
    ) {
    }
    fn overlay<'a>(
        &'a mut self,
        _tree: &'a mut Tree,
        layout: Layout,
        _renderer: &Recorder,
        _viewport: &Rectangle,
        translation: Vector,
        window: Size,
    ) -> Vec<overlay::Element<'a, (), Theme, Recorder>> {
        let anchor = layout.position() + translation;
        self.log.window.set(Some(window));
        vec![overlay::Element::new(Box::new(ProbeOverlay {
            anchor,
            log: self.log.clone(),
        }))]
    }
}

impl widget::Meta for OverlayProbe {}

// A leaf with no overlay (the trait default returns `None`).
struct PlainLeaf;
impl Widget<(), Theme, Recorder> for PlainLeaf {
    fn size(&self) -> Size<Length> {
        Size::new(Length::Fixed(40.0), Length::Fixed(20.0))
    }
    fn layout(&mut self, tree: &mut Tree, _: &Recorder, limits: &layout::Limits) {
        tree.size = limits.resolve(Length::Fixed(40.0), Length::Fixed(20.0), Size::ZERO);
    }
    fn draw(
        &self,
        _: &Tree,
        _: &mut Recorder,
        _: &Theme,
        _: &renderer::Style,
        _: Layout,
        _: mouse::Cursor,
        _: &Rectangle,
    ) {
    }
}
impl widget::Meta for PlainLeaf {}

const VIEWPORT: Size = Size::new(1024.0, 768.0);

/// Lays out a single-node graph at `origin` with the given camera, runs one
/// no-op update so `view()` syncs into the widget camera, and returns the parts
/// needed to drive `overlay()`.
fn graph_with_node(
    origin: Vector,
    node_world: Point,
    camera_pos: Point,
    camera_zoom: f32,
    element: Element<'static, (), Theme, Recorder>,
    renderer: &Recorder,
) -> (NodeGraph<'static, usize, usize, (), (), Recorder>, Tree) {
    let mut graph: NodeGraph<'static, usize, usize, (), (), Recorder> = NodeGraph::default()
        .width(Length::Fixed(400.0))
        .height(Length::Fixed(400.0))
        .view(camera_pos, camera_zoom);
    graph.push_node(node(0usize, node_world, element));

    let mut tree = Tree::new(&graph);
    tree.diff(&mut graph);
    graph.layout(
        &mut tree,
        renderer,
        &layout::Limits::new(Size::ZERO, VIEWPORT),
    );

    // Sync `view()` into the widget camera (host value differs from the unset
    // last-synced value); the event itself is a no-op. Mirrors the real
    // pipeline, where update() runs before overlay().
    let layout = Layout::new(tree.size).move_to(Point::ORIGIN + origin);
    let viewport = Rectangle::new(Point::ORIGIN, VIEWPORT);
    let mut bus: Bus<()> = Bus::new();
    let mut shell = Shell::new(&Headless, Waker::noop(), &mut bus);
    graph.update(
        &mut tree,
        &iced::Event::Mouse(mouse::Event::CursorMoved {
            position: Point::new(-1.0, -1.0),
        }),
        layout,
        mouse::Cursor::Unavailable,
        renderer,
        &mut shell,
        &viewport,
    );

    (graph, tree)
}

#[test]
fn overlay_forwarded_when_child_has_one() {
    let renderer = Recorder::new(Rc::new(RefCell::new(Recorded::default())));
    let (mut graph, mut tree) = graph_with_node(
        Vector::ZERO,
        Point::new(50.0, 50.0),
        Point::ORIGIN,
        1.0,
        OverlayProbe { log: Rc::default() }._boxed(),
        &renderer,
    );
    let layout = Layout::new(tree.size);
    let viewport = Rectangle::new(Point::ORIGIN, VIEWPORT);

    let ov = graph.overlay(
        &mut tree,
        layout,
        &renderer,
        &viewport,
        Vector::ZERO,
        VIEWPORT,
    );
    assert!(
        ov.len() == 1,
        "a node whose child produces an overlay must surface it through NodeGraph::overlay",
    );
}

#[test]
fn no_overlay_when_no_child_has_one() {
    let renderer = Recorder::new(Rc::new(RefCell::new(Recorded::default())));
    let (mut graph, mut tree) = graph_with_node(
        Vector::ZERO,
        Point::new(50.0, 50.0),
        Point::ORIGIN,
        1.0,
        PlainLeaf._boxed(),
        &renderer,
    );
    let layout = Layout::new(tree.size);
    let viewport = Rectangle::new(Point::ORIGIN, VIEWPORT);

    let ov = graph.overlay(
        &mut tree,
        layout,
        &renderer,
        &viewport,
        Vector::ZERO,
        VIEWPORT,
    );
    assert!(
        ov.is_empty(),
        "with no child overlay, NodeGraph must yield no overlay ",
    );
}

#[test]
fn overlay_draws_through_camera_transform() {
    // The crux: the pop-out must be drawn at the same screen pixel as the node
    // content beneath it -- origin + (world + camera_pos) * zoom -- so it tracks
    // the node under zoom, pan, and a non-zero widget origin.
    let origin = Vector::new(0.0, 100.0);
    let world = Point::new(30.0, 40.0);
    let cam_pos = Point::new(20.0, -10.0);
    let zoom = 2.0;

    let out = Rc::new(RefCell::new(Recorded::default()));
    let mut renderer = Recorder::new(out.clone());
    let (mut graph, mut tree) = graph_with_node(
        origin,
        world,
        cam_pos,
        zoom,
        OverlayProbe { log: Rc::default() }._boxed(),
        &renderer,
    );
    let layout = Layout::new(tree.size).move_to(Point::ORIGIN + origin);
    let viewport = Rectangle::new(Point::ORIGIN, VIEWPORT);

    let ov = graph
        .overlay(
            &mut tree,
            layout,
            &renderer,
            &viewport,
            Vector::ZERO,
            VIEWPORT,
        )
        .pop()
        .expect("overlay must be present");
    ov.as_overlay().draw(
        &mut renderer,
        &Theme::Dark,
        &renderer::Style {
            text_color: Color::WHITE,
        },
        mouse::Cursor::Unavailable,
    );

    let drawn = out
        .borrow()
        .quads
        .first()
        .copied()
        .expect("overlay drew a quad");
    let expected = Point::new(
        origin.x + (world.x + cam_pos.x) * zoom,
        origin.y + (world.y + cam_pos.y) * zoom,
    );
    assert!(
        (drawn.x - expected.x).abs() < 0.5 && (drawn.y - expected.y).abs() < 0.5,
        "overlay drawn at {drawn:?} should sit at {expected:?} (origin {origin:?}, zoom {zoom})",
    );
    // The pop-out scales with the camera too: a 10px anchor box -> 10 * zoom.
    assert!(
        (drawn.width - 10.0 * zoom).abs() < 0.5,
        "overlay should scale with zoom: width {} expected {}",
        drawn.width,
        10.0 * zoom,
    );
}

#[test]
fn overlay_maps_cursor_into_layout_space() {
    // Round trip: a screen cursor placed where the overlay anchor draws must
    // reach the wrapped overlay as the anchor's layout-absolute coordinate
    // (origin + world) -- the inverse of the draw transform.
    let origin = Vector::new(0.0, 100.0);
    let world = Point::new(30.0, 40.0);
    let cam_pos = Point::new(20.0, -10.0);
    let zoom = 2.0;

    let log = Rc::new(ProbeLog::default());
    let renderer = Recorder::new(Rc::new(RefCell::new(Recorded::default())));
    let (mut graph, mut tree) = graph_with_node(
        origin,
        world,
        cam_pos,
        zoom,
        OverlayProbe { log: log.clone() }._boxed(),
        &renderer,
    );
    let layout = Layout::new(tree.size).move_to(Point::ORIGIN + origin);
    let viewport = Rectangle::new(Point::ORIGIN, VIEWPORT);

    let mut ov = graph
        .overlay(
            &mut tree,
            layout,
            &renderer,
            &viewport,
            Vector::ZERO,
            VIEWPORT,
        )
        .pop()
        .expect("overlay must be present");

    // Screen pixel where the anchor draws (same mapping as the draw test).
    let screen = Point::new(
        origin.x + (world.x + cam_pos.x) * zoom,
        origin.y + (world.y + cam_pos.y) * zoom,
    );
    let mut bus: Bus<()> = Bus::new();
    let mut shell = Shell::new(&Headless, Waker::noop(), &mut bus);
    ov.as_overlay_mut().update(
        &iced::Event::Mouse(mouse::Event::CursorMoved { position: screen }),
        mouse::Cursor::Available(screen),
        &renderer,
        &mut shell,
    );

    let seen = log.cursor.get().expect("overlay must receive a cursor");
    let expected = Point::new(origin.x + world.x, origin.y + world.y);
    assert!(
        (seen.x - expected.x).abs() < 0.5 && (seen.y - expected.y).abs() < 0.5,
        "cursor reached overlay as {seen:?}, expected layout-absolute {expected:?}",
    );
}

#[test]
fn overlay_lays_out_in_layout_units() {
    // The content lays out in layout-absolute space while the window arrives in
    // screen pixels, so a menu deciding whether it fits below its anchor has to
    // be handed the window divided by zoom - otherwise at zoom 2 it believes it
    // has twice the room it has.
    let zoom = 2.0;
    let log = Rc::new(ProbeLog::default());
    let renderer = Recorder::detached();
    let (mut graph, mut tree) = graph_with_node(
        Vector::ZERO,
        Point::new(30.0, 40.0),
        Point::ORIGIN,
        zoom,
        OverlayProbe { log: log.clone() }._boxed(),
        &renderer,
    );
    let layout = Layout::new(tree.size);
    let viewport = Rectangle::new(Point::ORIGIN, VIEWPORT);

    let _ = graph.overlay(
        &mut tree,
        layout,
        &renderer,
        &viewport,
        Vector::ZERO,
        VIEWPORT,
    );

    let seen = log.window.get().expect("the overlay must be asked for");
    let expected = Size::new(VIEWPORT.width / zoom, VIEWPORT.height / zoom);
    assert!(
        (seen.width - expected.width).abs() < 0.5 && (seen.height - expected.height).abs() < 0.5,
        "content overlay laid out against {seen:?}, expected {expected:?} at zoom {zoom}",
    );
}
