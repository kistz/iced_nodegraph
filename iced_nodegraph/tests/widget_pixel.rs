//! Full-widget GPU pixel oracle.
//!
//! The SDF crate's `pixel_tests` render SDF primitives in isolation; the unit
//! `coordinate_tests` drive the full `NodeGraph::draw` path but through a MOCK
//! recording renderer (draw-call rects, no rasterization). Neither rasterizes the
//! whole widget - SDF layers AND hosted iced content (text) - to real pixels.
//!
//! This harness does: it drives `NodeGraph::draw` through the REAL
//! `iced_wgpu::Renderer` headlessly (via the shared `common` harness) and reads
//! back the framebuffer via `Renderer::screenshot`. That is the oracle the plan
//! calls for ("the golden harness must drive the FULL widget path ... with a real
//! text+caret node"), and the prerequisite for pixel-gating widget-level Phase C
//! work (layer collapse, static-background cache) without a human in the loop.
//!
//! Tests that need a GPU adapter skip gracefully when none is present (CI without
//! a GPU), exactly like a developer running headless.
#![cfg(not(target_arch = "wasm32"))]

mod common;

use iced::advanced::renderer::Renderer as _;
use iced::advanced::widget::{Tree, Widget};
use iced::advanced::{Layout, layout, mouse, renderer};
use iced::widget::text;
use iced::{Color, Length, Point, Rectangle, Size, Theme};
use iced_wgpu::core::renderer::Scale;
use iced_wgpu::core::shell::{Bus, Shell, Waker};
use iced_wgpu::core::window::Headless;

use common::shared;
use iced_nodegraph::{
    ColorQuad, EdgeStyle, NodeGraph, NodeStyle, PinDirection, PinRef, PinSide, default_edge_style,
    default_node_style, edge, node, node_pin,
};
use iced_wgpu::Renderer;
use iced_wgpu::graphics::Viewport;

const W: u32 = 320;
const H: u32 = 240;

/// Render a one-node graph (node carries hosted text content) to RGBA pixels.
/// Returns `None` if no GPU is available.
fn render_one_node() -> Option<Vec<[u8; 4]>> {
    let mut guard = shared()?;
    let renderer = &mut *guard;

    // Camera centred so the node (world origin) lands mid-viewport at zoom 1.
    let mut graph: NodeGraph<'static, usize, usize, (), (), Renderer> = NodeGraph::default()
        .width(Length::Fixed(W as f32))
        .height(Length::Fixed(H as f32))
        .view(
            Point::new(W as f32 * 0.5 - 40.0, H as f32 * 0.5 - 20.0),
            1.0,
        );
    graph.push_node(node(0_usize, Point::new(0.0, 0.0), text("Hi")._boxed()));

    let mut tree = Tree::new(&graph);
    tree.diff(&mut graph);
    graph.layout(
        &mut tree,
        &*renderer,
        &layout::Limits::new(Size::ZERO, Size::new(W as f32, H as f32)),
    );
    let layout = Layout::new(tree.size);
    let viewport_rect = Rectangle::new(Point::ORIGIN, Size::new(W as f32, H as f32));

    // One update syncs the controlled `view()` into the widget camera.
    let mut bus: Bus<()> = Bus::new();
    let mut shell = Shell::new(&Headless, Waker::noop(), &mut bus);
    graph.update(
        &mut tree,
        &iced::Event::Mouse(mouse::Event::CursorMoved {
            position: Point::new(-1.0, -1.0),
        }),
        layout,
        mouse::Cursor::Unavailable,
        &*renderer,
        &mut shell,
        &viewport_rect,
    );

    graph.draw(
        &tree,
        renderer,
        &Theme::Dark,
        &renderer::Style {
            text_color: Color::WHITE,
        },
        layout,
        mouse::Cursor::Unavailable,
        &viewport_rect,
    );

    let bytes = renderer.screenshot(
        &Viewport::with_physical_size(Size::new(W, H), Scale::default()),
        Color::TRANSPARENT,
    );
    Some(bytes.as_chunks::<4>().0.to_vec())
}

/// The full widget rasterizes end-to-end: a full-bounds background PLUS a
/// localized node (fill/border/hosted text) on top. The node is detected against
/// the background - the most-frequent colour is the background; it must dominate
/// (so the frame is not full-screen garbage) yet not cover EVERYTHING (so the
/// node actually drew). Several distinct colours (bg + fill + border + text)
/// rule out a blank or single-colour frame.
#[test]
fn full_widget_renders_localized_node() {
    use std::collections::HashMap;

    let Some(px) = render_one_node() else {
        eprintln!("no GPU adapter - skipping full_widget_renders_localized_node");
        return;
    };
    assert_eq!(px.len(), (W * H) as usize);

    let mut counts: HashMap<[u8; 4], usize> = HashMap::new();
    for p in &px {
        *counts.entry(*p).or_default() += 1;
    }
    let distinct = counts.len();
    let (&bg, &bg_count) = counts.iter().max_by_key(|(_, c)| **c).unwrap();
    let bg_frac = bg_count as f32 / px.len() as f32;

    assert!(
        distinct > 3,
        "near-uniform frame ({distinct} distinct colours): background or node \
         failed to render",
    );
    assert!(
        bg_frac < 0.97,
        "node did not render: background colour {bg:?} covers {:.1}% of the frame",
        bg_frac * 100.0,
    );
    assert!(
        bg_frac > 0.30,
        "full-screen garbage: no dominant background (top colour only {:.1}%)",
        bg_frac * 100.0,
    );
}

/// Render a zoom-out node GRID through the real widget and count nodes whose red
/// body fill is missing or mis-sized at its expected screen centre. `frames` runs
/// the SAME scene through the SHARED (persistent) pipeline that many times before
/// scoring the LAST frame: a static camera repeated across frames drives the
/// background cache Direct -> Populate -> Blit, the cross-frame state the live app
/// hits but a single render never does.
fn zoomout_grid_missing_nodes(scale: f32, frames: u32) -> Option<usize> {
    zoomout_grid_missing_nodes_at(scale, frames, Point::new(-327.7, -132.0), 0.24131)
}

fn zoomout_grid_missing_nodes_at(scale: f32, frames: u32, cam: Point, zoom: f32) -> Option<usize> {
    use iced::widget::container;
    use iced::widget::text;

    // Logical viewport; physical = logical * scale (DPI).
    const GW: u32 = 640;
    const GH: u32 = 480;
    let pw = (GW as f32 * scale) as u32;
    let ph = (GH as f32 * scale) as u32;

    let mut guard = shared()?;
    let renderer = &mut *guard;

    // Camera-relative node grid: a FIXED screen lattice (top-left screen px),
    // with each node's WORLD position derived from the current camera so the grid
    // always fills the viewport at any pan offset. This models panning across
    // content - the node's world coordinate AND cam both vary, the way they do
    // when the user pans right looking for the flicker position.
    let nw = 60.0_f32;
    let nh = 40.0_f32;
    let lattice: Vec<(f32, f32)> = {
        let mut v = Vec::new();
        let mut tly = 30.0;
        while tly < GH as f32 - 30.0 {
            let mut tlx = 30.0;
            while tlx < GW as f32 - 30.0 {
                v.push((tlx, tly));
                tlx += 42.0;
            }
            tly += 38.0;
        }
        v
    };
    // world top-left = screen_topleft/zoom - cam; screen centre = topleft + body/2.
    let world_of = |tlx: f32, tly: f32| (tlx / zoom - cam.x, tly / zoom - cam.y);
    let centers: Vec<(f32, f32)> = lattice
        .iter()
        .map(|&(tlx, tly)| (tlx + nw * zoom * 0.5, tly + nh * zoom * 0.5))
        .collect();

    let viewport_rect = Rectangle::new(Point::ORIGIN, Size::new(GW as f32, GH as f32));
    let mut px: Vec<[u8; 4]> = Vec::new();
    for _ in 0..frames.max(1) {
        // Rebuild the view each frame, exactly as a live app does.
        let mut graph: NodeGraph<'static, usize, usize, (), (), Renderer> = NodeGraph::default()
            .width(Length::Fixed(GW as f32))
            .height(Length::Fixed(GH as f32))
            .view(cam, zoom);
        for (id, &(tlx, tly)) in lattice.iter().enumerate() {
            let (wx, wy) = world_of(tlx, tly);
            graph.push_node(
                node(
                    id,
                    Point::new(wx, wy),
                    container(text(""))
                        .width(Length::Fixed(nw))
                        .height(Length::Fixed(nh))
                        ._boxed(),
                )
                .style(|theme, status| NodeStyle {
                    fill_color: ColorQuad::solid(Color::from_rgb(1.0, 0.0, 0.0)),
                    ..default_node_style(theme, status)
                }),
            );
        }

        let mut tree = Tree::new(&graph);
        tree.diff(&mut graph);
        graph.layout(
            &mut tree,
            &*renderer,
            &layout::Limits::new(Size::ZERO, Size::new(GW as f32, GH as f32)),
        );
        let layout = Layout::new(tree.size);

        let mut bus: Bus<()> = Bus::new();
        let mut shell = Shell::new(&Headless, Waker::noop(), &mut bus);
        graph.update(
            &mut tree,
            &iced::Event::Mouse(mouse::Event::CursorMoved {
                position: Point::new(-1.0, -1.0),
            }),
            layout,
            mouse::Cursor::Unavailable,
            &*renderer,
            &mut shell,
            &viewport_rect,
        );

        graph.draw(
            &tree,
            renderer,
            &Theme::Dark,
            &renderer::Style {
                text_color: Color::WHITE,
            },
            layout,
            mouse::Cursor::Unavailable,
            &viewport_rect,
        );

        let bytes = renderer.screenshot(
            &Viewport::with_physical_size(
                Size::new(pw, ph),
                Scale {
                    window: scale,
                    application: 1.0,
                },
            ),
            Color::TRANSPARENT,
        );
        px = bytes.as_chunks::<4>().0.to_vec();
    }

    let is_red = |p: &[u8; 4]| p[0] > 120 && p[1] < 90 && p[2] < 90;
    // Expected node body size in PHYSICAL pixels at this camera.
    let exp_w = nw * zoom * scale;
    let exp_h = nh * zoom * scale;
    let mut missing = 0usize;
    for (scx, scy) in &centers {
        // Only score nodes whose centre lands comfortably inside the viewport.
        if *scx < 16.0 || *scy < 16.0 || *scx > (GW as f32 - 16.0) || *scy > (GH as f32 - 16.0) {
            continue;
        }
        // Sample a generous window (PHYSICAL px) around the expected centre and
        // measure the red bounding box - both presence AND size. A "collapsed"
        // node is empty, shrunk, or blown up well past its true footprint.
        let cx = (*scx * scale) as i32;
        let cy = (*scy * scale) as i32;
        let win = (24.0 * scale) as i32;
        let (mut rminx, mut rminy, mut rmaxx, mut rmaxy) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
        let mut red = 0;
        for dy in -win..=win {
            for dx in -win..=win {
                let x = cx + dx;
                let y = cy + dy;
                if x < 0 || y < 0 || x >= pw as i32 || y >= ph as i32 {
                    continue;
                }
                if is_red(&px[(y as u32 * pw + x as u32) as usize]) {
                    red += 1;
                    rminx = rminx.min(x);
                    rminy = rminy.min(y);
                    rmaxx = rmaxx.max(x);
                    rmaxy = rmaxy.max(y);
                }
            }
        }
        if red < 4 {
            missing += 1;
            continue;
        }
        let bw = (rmaxx - rminx + 1) as f32;
        let bh = (rmaxy - rminy + 1) as f32;
        // Flag a node whose red footprint is far from its true body size in either
        // axis (shrunk to a speck or ballooned across neighbours).
        let wrong_size = bw < exp_w * 0.5
            || bh < exp_h * 0.5
            || bw > exp_w * 2.2 + 6.0
            || bh > exp_h * 2.2 + 6.0;
        if wrong_size {
            missing += 1;
        }
    }
    Some(missing)
}

#[test]
fn zoomout_grid_all_nodes_render() {
    for scale in [1.0_f32, 1.5, 2.0] {
        let Some(missing) = zoomout_grid_missing_nodes(scale, 1) else {
            eprintln!("no GPU adapter - skipping zoomout_grid_all_nodes_render");
            return;
        };
        assert_eq!(
            missing, 0,
            "{missing} node fills did not render at zoom 0.24, scale {scale} \
             (zoom-out float collapse)",
        );
    }
}

/// Root-cause repro for the pan-dependent washed nodes (fill over text, no
/// border/pins): iced PREPARES every custom-primitive instance but SKIPS drawing
/// the ones whose bounds snap empty / fall off the viewport. The SDF pipeline pairs
/// prepare-order to draw-order with a draw counter, so ONE skipped node desyncs the
/// `DrawData` index of every later node - they then read the wrong camera/tiles and
/// misrender. Here node 0 sits off the right of the framebuffer (graph wider than
/// the screenshot viewport) so iced skips drawing it; the fully-visible nodes that
/// follow must still render their fill AND text.
#[test]
fn offscreen_node_does_not_desync_later_nodes() {
    use iced::widget::{container, text};

    // Graph wider than the framebuffer so a node can sit off-viewport-right.
    const GW: u32 = 800;
    const GH: u32 = 320;
    const VW: u32 = 640; // screenshot viewport (framebuffer) width
    let zoom = 1.0_f32;
    let cam = Point::new(0.0, 0.0);
    let nw = 80.0_f32;
    let nh = 44.0_f32;

    let Some(mut guard) = shared() else {
        eprintln!("no GPU adapter - skipping offscreen_node_does_not_desync_later_nodes");
        return;
    };
    let renderer = &mut *guard;

    // Node 0 is off the right of the framebuffer (x = 700, framebuffer is 640 wide)
    // but inside the 800-wide graph, so it is PREPARED yet skipped in render.
    // Nodes 1..=3 are fully visible and submitted after it.
    let visible = [(60.0_f32, 120.0_f32), (240.0, 120.0), (420.0, 120.0)];
    let mut worlds = vec![(700.0_f32, 120.0_f32)];
    worlds.extend_from_slice(&visible);

    let mut graph: NodeGraph<'static, usize, usize, (), (), Renderer> = NodeGraph::default()
        .width(Length::Fixed(GW as f32))
        .height(Length::Fixed(GH as f32))
        .view(cam, zoom);
    for (id, &(wx, wy)) in worlds.iter().enumerate() {
        graph.push_node(
            node(
                id,
                Point::new(wx, wy),
                container(text("Xy"))
                    .width(Length::Fixed(nw))
                    .height(Length::Fixed(nh))
                    ._boxed(),
            )
            .style(|theme, status| NodeStyle {
                fill_color: ColorQuad::solid(Color::from_rgb(0.10, 0.15, 0.55)),
                shadow_distance: 0.0,
                shadow_color: Color::TRANSPARENT,
                ..default_node_style(theme, status)
            }),
        );
    }

    let mut tree = Tree::new(&graph);
    tree.diff(&mut graph);
    graph.layout(
        &mut tree,
        &*renderer,
        &layout::Limits::new(Size::ZERO, Size::new(GW as f32, GH as f32)),
    );
    let layout = Layout::new(tree.size);
    let viewport_rect = Rectangle::new(Point::ORIGIN, Size::new(GW as f32, GH as f32));

    let mut bus: Bus<()> = Bus::new();
    let mut shell = Shell::new(&Headless, Waker::noop(), &mut bus);
    graph.update(
        &mut tree,
        &iced::Event::Mouse(mouse::Event::CursorMoved {
            position: Point::new(-1.0, -1.0),
        }),
        layout,
        mouse::Cursor::Unavailable,
        &*renderer,
        &mut shell,
        &viewport_rect,
    );
    graph.draw(
        &tree,
        renderer,
        &Theme::Dark,
        &renderer::Style {
            text_color: Color::WHITE,
        },
        layout,
        mouse::Cursor::Unavailable,
        &viewport_rect,
    );

    let bytes = renderer.screenshot(
        &Viewport::with_physical_size(Size::new(VW, GH), Scale::default()),
        Color::from_rgb(0.0, 0.0, 0.0),
    );
    let px: Vec<[u8; 4]> = bytes.as_chunks::<4>().0.to_vec();

    let is_fill = |p: &[u8; 4]| p[2] > 90 && p[2] as i32 > p[0] as i32 + 30;
    let is_text = |p: &[u8; 4]| p[0] > 170 && p[1] > 170 && p[2] > 170;
    let mut broken = Vec::new();
    for (i, &(wx, wy)) in visible.iter().enumerate() {
        let cx = ((wx + nw * 0.5 + cam.x) * zoom) as i32;
        let cy = ((wy + nh * 0.5 + cam.y) * zoom) as i32;
        let (mut fill_px, mut text_px) = (0, 0);
        for dy in -20..=20i32 {
            for dx in -36..=36i32 {
                let x = cx + dx;
                let y = cy + dy;
                if x < 0 || y < 0 || x >= VW as i32 || y >= GH as i32 {
                    continue;
                }
                let p = &px[(y as u32 * VW + x as u32) as usize];
                if is_fill(p) {
                    fill_px += 1;
                }
                if is_text(p) {
                    text_px += 1;
                }
            }
        }
        if fill_px < 100 || text_px < 3 {
            broken.push((i + 1, fill_px, text_px));
        }
    }
    assert!(
        broken.is_empty(),
        "off-viewport node 0 desynced later nodes' DrawData: broken (node, fill_px, text_px) = {broken:?}",
    );
}

/// The full-widget render is deterministic: a static graph produces byte-
/// identical pixels across renders. This is the property layer-collapse and the
/// background-texture cache must preserve, and what makes a golden image stable.
#[test]
fn full_widget_render_is_deterministic() {
    let Some(a) = render_one_node() else {
        eprintln!("no GPU adapter - skipping full_widget_render_is_deterministic");
        return;
    };
    let b = render_one_node().expect("GPU was available a moment ago");
    let differ = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
    assert_eq!(differ, 0, "full-widget render flickered on {differ} pixels");
}

/// Writes idle and selected renders of the same node side by side, for eyeballing
/// the theme-derived selection default.
#[test]
#[ignore = "visual probe: writes selected_node_idle.png / selected_node_sel.png"]
fn probe_selected_node_appearance() {
    for (selected, name) in [(false, "idle"), (true, "sel")] {
        let Some(px) = render_node_selection(selected) else {
            eprintln!("no GPU adapter; skipping");
            return;
        };
        let path = format!("selected_node_{name}.png");
        let file = std::fs::File::create(&path).unwrap();
        let mut enc = png::Encoder::new(std::io::BufWriter::new(file), W, H);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().unwrap();
        let flat: Vec<u8> = px.iter().flat_map(|p| p.iter().copied()).collect();
        w.write_image_data(&flat).unwrap();
        eprintln!("wrote {path}");
    }
}

/// One node, optionally selected via the controlled `selection()` channel.
fn render_node_selection(selected: bool) -> Option<Vec<[u8; 4]>> {
    let mut guard = shared()?;
    let renderer = &mut *guard;

    let mut graph: NodeGraph<'static, usize, usize, (), (), Renderer> = NodeGraph::default()
        .width(Length::Fixed(W as f32))
        .height(Length::Fixed(H as f32))
        .view(
            Point::new(W as f32 * 0.5 - 40.0, H as f32 * 0.5 - 20.0),
            1.0,
        );
    // A realistically sized body: the halo is judged relative to the node, and a
    // bare text label is an order of magnitude smaller than a real node.
    graph.push_node(
        node(
            0_usize,
            Point::new(0.0, 0.0),
            iced::widget::container(text("Node"))
                .width(Length::Fixed(160.0))
                .height(Length::Fixed(90.0))
                ._boxed(),
        )
        .selected(selected),
    );

    let mut tree = Tree::new(&graph);
    tree.diff(&mut graph);
    graph.layout(
        &mut tree,
        &*renderer,
        &layout::Limits::new(Size::ZERO, Size::new(W as f32, H as f32)),
    );
    let layout = Layout::new(tree.size);
    let viewport_rect = Rectangle::new(Point::ORIGIN, Size::new(W as f32, H as f32));

    let mut bus: Bus<()> = Bus::new();
    let mut shell = Shell::new(&Headless, Waker::noop(), &mut bus);
    graph.update(
        &mut tree,
        &iced::Event::Mouse(mouse::Event::CursorMoved {
            position: Point::new(-1.0, -1.0),
        }),
        layout,
        mouse::Cursor::Unavailable,
        &*renderer,
        &mut shell,
        &viewport_rect,
    );
    graph.draw(
        &tree,
        renderer,
        &Theme::Dark,
        &renderer::Style {
            text_color: Color::WHITE,
        },
        layout,
        mouse::Cursor::Unavailable,
        &viewport_rect,
    );
    let bytes = renderer.screenshot(
        &Viewport::with_physical_size(Size::new(W, H), Scale::default()),
        Color::TRANSPARENT,
    );
    Some(bytes.as_chunks::<4>().0.to_vec())
}

/// One node whose single Output pin is drawn as `shape` in an unmistakable
/// magenta, big enough that its footprint spans tens of pixels.
fn render_pin_shape(shape: iced_nodegraph::PinShape) -> Option<Vec<[u8; 4]>> {
    render_pin(shape, iced_nodegraph::PinFill::ByDirection)
}

/// [`render_pin_shape`] with the indicator filled as `fill` says.
fn render_pin(
    shape: iced_nodegraph::PinShape,
    fill: iced_nodegraph::PinFill,
) -> Option<Vec<[u8; 4]>> {
    render_pin_with(shape, fill, iced_nodegraph::PinBrackets::None)
}

/// [`render_pin`] with `brackets` around the indicator.
fn render_pin_with(
    shape: iced_nodegraph::PinShape,
    fill: iced_nodegraph::PinFill,
    brackets: iced_nodegraph::PinBrackets,
) -> Option<Vec<[u8; 4]>> {
    use iced_nodegraph::{PinDirection, PinSide, PinStyle, default_pin_style, node_pin};

    let mut guard = shared()?;
    let renderer = &mut *guard;

    let mut graph: NodeGraph<'static, usize, usize, (), (), Renderer> = NodeGraph::default()
        .width(Length::Fixed(W as f32))
        .height(Length::Fixed(H as f32))
        .view(Point::ORIGIN, 1.0);
    graph.push_node(
        node(
            0_usize,
            Point::new(90.0, 70.0),
            iced::widget::container(
                node_pin(PinSide::Left, 0_usize, text("")).direction(PinDirection::Output),
            )
            .width(Length::Fixed(120.0))
            .height(Length::Fixed(80.0))
            ._boxed(),
        )
        .pin_style(move |theme, _pin, _peer, status| PinStyle {
            color: Color::from_rgb(1.0, 0.0, 1.0).into(),
            radius: 20.0,
            shape,
            fill,
            brackets,
            // A cutout or a border would add geometry outside the indicator and
            // blur the footprint this test measures.
            cutout_radius: 0.0,
            border_width: 0.0,
            ..default_pin_style(theme, status)
        }),
    );

    let mut tree = Tree::new(&graph);
    tree.diff(&mut graph);
    graph.layout(
        &mut tree,
        &*renderer,
        &layout::Limits::new(Size::ZERO, Size::new(W as f32, H as f32)),
    );
    let layout = Layout::new(tree.size);
    let viewport_rect = Rectangle::new(Point::ORIGIN, Size::new(W as f32, H as f32));

    let mut bus: Bus<()> = Bus::new();
    let mut shell = Shell::new(&Headless, Waker::noop(), &mut bus);
    graph.update(
        &mut tree,
        &iced::Event::Mouse(mouse::Event::CursorMoved {
            position: Point::new(-1.0, -1.0),
        }),
        layout,
        mouse::Cursor::Unavailable,
        &*renderer,
        &mut shell,
        &viewport_rect,
    );
    graph.draw(
        &tree,
        renderer,
        &Theme::Dark,
        &renderer::Style {
            text_color: Color::WHITE,
        },
        layout,
        mouse::Cursor::Unavailable,
        &viewport_rect,
    );
    let bytes = renderer.screenshot(
        &Viewport::with_physical_size(Size::new(W, H), Scale::default()),
        Color::TRANSPARENT,
    );
    Some(bytes.as_chunks::<4>().0.to_vec())
}

fn is_magenta(p: &[u8; 4]) -> bool {
    p[0] > 200 && p[2] > 200 && p[1] < 60
}

/// The bounding box of the magenta footprint, inclusive.
fn magenta_box(px: &[[u8; 4]]) -> (u32, u32, u32, u32) {
    let (mut x0, mut y0, mut x1, mut y1) = (W, H, 0u32, 0u32);
    for (i, p) in px.iter().enumerate() {
        if is_magenta(p) {
            let (x, y) = (i as u32 % W, i as u32 / W);
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
        }
    }
    assert!(x0 < x1 && y0 < y1, "pin indicator did not render");
    (x0, y0, x1, y1)
}

/// Fraction of the magenta footprint's bounding box that the footprint covers.
/// A disc fills PI/4 of its box; an axis-aligned square fills all of it.
fn magenta_box_fill(px: &[[u8; 4]]) -> f32 {
    let hit = |p: &[u8; 4]| p[0] > 200 && p[2] > 200 && p[1] < 60;
    let (mut x0, mut y0, mut x1, mut y1) = (W, H, 0u32, 0u32);
    let mut count = 0u32;
    for (i, p) in px.iter().enumerate() {
        if !hit(p) {
            continue;
        }
        let (x, y) = (i as u32 % W, i as u32 / W);
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
        count += 1;
    }
    assert!(count > 300, "pin indicator did not render ({count} px)");
    count as f32 / ((x1 - x0 + 1) * (y1 - y0 + 1)) as f32
}

/// `PinShape` is a rendering contract, not a label: every variant must reach
/// the GPU as its own silhouette. Circle and Square are drawn at equal area, so
/// only the footprint's shape tells them apart - a disc leaves its bounding
/// box's corners empty, a square fills them.
#[test]
fn every_pin_shape_draws_its_own_silhouette() {
    use iced_nodegraph::PinShape;

    let Some(circle) = render_pin_shape(PinShape::Circle) else {
        eprintln!("no GPU adapter - skipping every_pin_shape_draws_its_own_silhouette");
        return;
    };
    let square = render_pin_shape(PinShape::Square).expect("GPU was available a moment ago");

    let circle_fill = magenta_box_fill(&circle);
    let square_fill = magenta_box_fill(&square);
    assert!(
        circle_fill < 0.85,
        "Circle filled {circle_fill:.3} of its bounding box; a disc covers about 0.785",
    );
    assert!(
        square_fill > 0.93,
        "Square filled {square_fill:.3} of its bounding box; a square covers about 1.0 - \
         it is being drawn as a disc",
    );
}

/// Brackets stand left and right of the indicator, apart from it: the row
/// through the centre is empty between the circle and each bracket, and a
/// brace reaches further out than a square bracket with its point.
#[test]
fn brackets_stand_beside_the_pin() {
    use iced_nodegraph::{PinBrackets, PinFill, PinShape};

    let render = |brackets| render_pin_with(PinShape::Circle, PinFill::Solid, brackets);
    let Some(plain) = render(PinBrackets::None) else {
        eprintln!("no GPU adapter - skipping brackets_stand_beside_the_pin");
        return;
    };
    let square = render(PinBrackets::Square).expect("GPU was available a moment ago");
    let curly = render(PinBrackets::Curly).expect("GPU was available a moment ago");

    let width = |px: &[[u8; 4]]| {
        let (x0, _, x1, _) = magenta_box(px);
        x1 - x0 + 1
    };
    let (plain_w, square_w, curly_w) = (width(&plain), width(&square), width(&curly));
    // The circle is 40 px wide, the brackets stand 0.6 radii apart from it.
    assert!((38..=42).contains(&plain_w), "{plain_w}");
    assert!(square_w > plain_w + 25, "{square_w} {plain_w}");
    assert!(curly_w > square_w + 10, "{curly_w} {square_w}");

    // Between the circle and a bracket there is a gap.
    let (x0, y0, x1, y1) = magenta_box(&plain);
    let (cx, cy) = ((x0 + x1) / 2, (y0 + y1) / 2);
    for dx in [-26i32, 26] {
        let x = (cx as i32 + dx) as u32;
        assert!(
            !is_magenta(&square[(cy * W + x) as usize]),
            "no gap at {dx}"
        );
    }
    // And the brackets are taller than the circle.
    let (_, sy0, _, sy1) = magenta_box(&square);
    assert!(sy1 - sy0 > y1 - y0 + 10, "{} {}", sy1 - sy0, y1 - y0);
}

/// The fill is the style's choice, not the direction's: an output pin can be
/// a ring. Measured along the row through the centre, over the middle half
/// of the indicator, which a ring leaves open and a solid square covers.
#[test]
fn an_output_pin_can_be_a_ring() {
    use iced_nodegraph::{PinFill, PinShape};

    let inner = |px: &[[u8; 4]]| {
        let (x0, y0, x1, y1) = magenta_box(px);
        let (from, to) = (x0 + (x1 - x0) / 4, x1 - (x1 - x0) / 4);
        let y = (y0 + y1) / 2;
        let hits = (from..=to)
            .filter(|x| is_magenta(&px[(y * W + x) as usize]))
            .count();
        hits as f32 / (to - from + 1) as f32
    };
    let Some(ring) = render_pin(PinShape::Square, PinFill::Ring) else {
        eprintln!("no GPU adapter - skipping an_output_pin_can_be_a_ring");
        return;
    };
    let solid =
        render_pin(PinShape::Square, PinFill::ByDirection).expect("GPU was available a moment ago");
    let (ring, solid) = (inner(&ring), inner(&solid));
    assert!(ring < 0.3, "the ring covers {ring:.2} of its middle");
    assert!(
        solid > 0.9,
        "an output is solid by its direction, it covers {solid:.2}"
    );
}

/// Links are drawn on the first frame, before any event reached the graph.
///
/// The pins an edge attaches to are read from the layout. While their positions
/// were stored by `Widget::update`, a graph that had only been laid out drew
/// its nodes but no links until the mouse moved.
#[test]
fn links_are_drawn_before_the_first_event() {
    let Some(mut guard) = shared() else {
        eprintln!("no GPU adapter - skipping links_are_drawn_before_the_first_event");
        return;
    };
    let renderer = &mut *guard;
    const LINK: Color = Color::from_rgb(1.0, 0.0, 1.0);

    let pin_node = |id: usize, x: f32, side, direction| {
        let pin = node_pin(side, 0_usize, text("p").width(20.0)).direction(direction);
        node(id, Point::new(x, 100.0), pin)
    };
    let mut graph: NodeGraph<'static, usize, usize, (), (), Renderer> = NodeGraph::default()
        .width(Length::Fixed(W as f32))
        .height(Length::Fixed(H as f32));
    graph.push_node(pin_node(0, 40.0, PinSide::Right, PinDirection::Output));
    graph.push_node(pin_node(1, 240.0, PinSide::Left, PinDirection::Input));
    graph.push_edge(
        edge!(PinRef::new(0_usize, 0_usize), PinRef::new(1_usize, 0_usize)).style(
            |theme, status, _from, _to| EdgeStyle {
                stroke_color: ColorQuad::solid(LINK),
                ..default_edge_style(theme, status)
            },
        ),
    );

    let mut tree = Tree::new(&graph);
    tree.diff(&mut graph);
    graph.layout(
        &mut tree,
        &*renderer,
        &layout::Limits::new(Size::ZERO, Size::new(W as f32, H as f32)),
    );
    let layout = Layout::new(tree.size);
    renderer.reset(layout.bounds());
    graph.draw(
        &tree,
        renderer,
        &Theme::Dark,
        &renderer::Style {
            text_color: Color::WHITE,
        },
        layout,
        mouse::Cursor::Unavailable,
        &layout.bounds(),
    );
    let pixels = renderer.screenshot(
        &Viewport::with_physical_size(Size::new(W, H), Scale::default()),
        Color::TRANSPARENT,
    );

    // The gap between the two nodes, away from both pins.
    let crossed = (100..200)
        .filter(|x| {
            (0..H).any(|y| {
                let i = ((y * W + x) * 4) as usize;
                let [r, g, b] = [pixels[i], pixels[i + 1], pixels[i + 2]];
                r > 150 && b > 150 && g < 100
            })
        })
        .count();
    assert_eq!(crossed, 100, "the link must cross the whole gap");
}
