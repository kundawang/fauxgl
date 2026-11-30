package fauxgl

import (
	"math"
	"testing"
)

// pickCamera returns a camera looking down the +Z axis from -Z, so a triangle
// in the XY plane at z = depth is larger on screen the closer depth is to the
// near plane. The projection is intentionally square and unclipped by the
// viewport so tests can reason about screen coverage directly.
func pickCamera(width, height int) Matrix {
	eye := V(0, 0, -5)
	center := V(0, 0, 0)
	up := V(0, 1, 0)
	return LookAt(eye, center, up).Perspective(30, float64(width)/float64(height), 1, 20)
}

// flatTriangle returns a screen-filling CCW triangle in the z = depth plane.
func flatTriangle(depth float64) *Triangle {
	const r = 3.0
	return NewTriangleForPoints(
		V(-r, -r, depth),
		V(r, -r, depth),
		V(r, r, depth),
	)
}

// newPickContext builds a context with culling disabled so triangles that are
// deliberately wound either way are still rasterized.
func newPickContext(width, height int) *Context {
	dc := NewContext(width, height)
	dc.Cull = CullNone
	dc.Shader = NewSolidColorShader(pickCamera(width, height), White)
	return dc
}

// quad returns two triangles covering the axis-aligned NDC rectangle
// [x0,x1]x[y0,y1] at the given NDC depth. It is used with
// screenIdentityShader so tests can reason about screen coverage exactly.
func quad(x0, y0, x1, y1, z float64) []*Triangle {
	return []*Triangle{
		NewTriangleForPoints(V(x0, y0, z), V(x1, y0, z), V(x1, y1, z)),
		NewTriangleForPoints(V(x0, y0, z), V(x1, y1, z), V(x0, y1, z)),
	}
}

func TestPickNearestOverlappingTriangle(t *testing.T) {
	dc := NewContext(32, 32)
	dc.Cull = CullNone
	dc.Shader = &screenIdentityShader{}

	near := quad(-0.8, -0.8, 0.8, 0.8, 0.25) // closer
	far := quad(-0.8, -0.8, 0.8, 0.8, 0.75)  // farther
	for _, tris := range near {
		tris.ID = 11
	}
	for _, tris := range far {
		tris.ID = 22
	}

	// Draw the far geometry first and then the near one, exercising the
	// ordinary depth test over the fully overlapping region.
	dc.DrawTriangles(far)
	dc.DrawTriangles(near)

	for _, p := range [][2]int{{16, 16}, {10, 10}, {20, 15}, {8, 20}, {5, 5}, {26, 26}} {
		id, depth, hit := dc.Pick(p[0], p[1])
		if !hit {
			t.Fatalf("expected a hit at %v", p)
		}
		if id != 11 {
			t.Fatalf("at %v expected near primitive 11, got %d", p, id)
		}
		if depth < 0 || depth > 1 {
			t.Fatalf("depth at %v out of range: %v", p, depth)
		}
	}

	// Reversing the draw order must not change the result.
	dc2 := NewContext(32, 32)
	dc2.Cull = CullNone
	dc2.Shader = &screenIdentityShader{}
	dc2.DrawTriangles(near)
	dc2.DrawTriangles(far)
	id, _, hit := dc2.Pick(16, 16)
	if !hit || id != 11 {
		t.Fatalf("near primitive must stay visible when drawn first: id=%d hit=%v", id, hit)
	}
}

func TestPickOnlyFarTriangleRegion(t *testing.T) {
	// A narrow viewport where the far triangle reaches a corner the near
	// triangle does not cover. We build the geometry directly in screen space
	// by using an orthographic, identity-like projection.
	dc := NewContext(16, 16)
	dc.Cull = CullNone
	// Screen() maps NDC (-1..1) onto the viewport. Using it directly means a
	// vertex at NDC (-1,1) lands at the top-left corner of the canvas.
	dc.Shader = &screenIdentityShader{}

	// Near triangle occupies the left half of the canvas; far triangle covers
	// the whole canvas but at a larger depth.
	near := NewTriangleForPoints(
		V(-1, -1, 0.25),
		V(0, -1, 0.25),
		V(0, 1, 0.25),
	)
	near.ID = 7
	far := NewTriangleForPoints(
		V(-1, -1, 0.75),
		V(1, -1, 0.75),
		V(1, 1, 0.75),
	)
	far.ID = 9

	dc.DrawTriangle(far)
	dc.DrawTriangle(near)

	if id, _, hit := dc.Pick(6, 8); !hit || id != near.ID {
		t.Fatalf("left half should pick near, got id=%d hit=%v", id, hit)
	}
	if id, _, hit := dc.Pick(14, 8); !hit || id != far.ID {
		t.Fatalf("right edge should pick far, got id=%d hit=%v", id, hit)
	}
}

// screenIdentityShader writes NDC positions straight through; the context's
// screen matrix then maps them onto the viewport.
type screenIdentityShader struct{}

func (s *screenIdentityShader) Vertex(v Vertex) Vertex {
	v.Output = v.Position.VectorW()
	return v
}

func (s *screenIdentityShader) Fragment(v Vertex) Color {
	return White
}

func TestPickSameColorDifferentPrimitives(t *testing.T) {
	// Both primitives are pure white, so the color buffer cannot tell them
	// apart, yet the ID buffer must.
	dc := NewContext(24, 24)
	dc.Cull = CullNone
	dc.Shader = &screenIdentityShader{}

	// Two screen-space rectangles written as quads.
	leftID, rightID := 101, 202
	left := quad(-0.9, -0.9, -0.1, 0.9, 0.5)
	right := quad(0.1, -0.9, 0.9, 0.9, 0.5)
	for _, tri := range left {
		tri.ID = leftID
	}
	for _, tri := range right {
		tri.ID = rightID
	}

	dc.DrawTriangles(left)
	dc.DrawTriangles(right)

	idL, _, hitL := dc.Pick(6, 12)
	idR, _, hitR := dc.Pick(18, 12)
	if !hitL || !hitR {
		t.Fatalf("expected hits on both halves: %v %v", hitL, hitR)
	}
	if idL != leftID || idR != rightID {
		t.Fatalf("expected %d/%d, got %d/%d", leftID, rightID, idL, idR)
	}
	// The colors are identical, proving the ID is not derived from color.
	cL := dc.ColorBuffer.NRGBAAt(6, 12)
	cR := dc.ColorBuffer.NRGBAAt(18, 12)
	if cL != cR {
		t.Fatalf("test assumption broken: colors differ %v %v", cL, cR)
	}
}

func TestPickDrawOrderIndependentOverlap(t *testing.T) {
	for _, order := range [][2]bool{{true, false}, {false, true}} {
		dc := newPickContext(32, 32)
		near := flatTriangle(2)
		near.ID = 1
		far := flatTriangle(5)
		far.ID = 2
		if order[0] {
			dc.DrawTriangle(near)
			dc.DrawTriangle(far)
		} else {
			dc.DrawTriangle(far)
			dc.DrawTriangle(near)
		}
		for y := 0; y < 32; y++ {
			for x := 0; x < 32; x++ {
				if id, _, hit := dc.Pick(x, y); hit && id != near.ID {
					t.Fatalf("order %v: pixel (%d,%d) picked %d, want near %d", order, x, y, id, near.ID)
				}
			}
		}
	}
}

func TestPickDiscardedFragment(t *testing.T) {
	dc := newPickContext(16, 16)
	dc.Shader = &discardShader{}

	tri := flatTriangle(3)
	tri.ID = 55
	dc.DrawTriangle(tri)

	for y := 0; y < 16; y++ {
		for x := 0; x < 16; x++ {
			if _, _, hit := dc.Pick(x, y); hit {
				t.Fatalf("discarded fragment must not be pickable at (%d,%d)", x, y)
			}
		}
	}
	// The color buffer must also be untouched.
	if c := dc.ColorBuffer.NRGBAAt(8, 8); c.A != 0 {
		t.Fatalf("discarded fragment wrote color: %v", c)
	}
}

type discardShader struct{}

func (s *discardShader) Vertex(v Vertex) Vertex {
	v.Output = v.Position.VectorW()
	return v
}

func (s *discardShader) Fragment(v Vertex) Color {
	return Discard
}

func TestPickTransparentFragmentStillRecordsID(t *testing.T) {
	// A translucent fragment still owns the visible surface for picking
	// purposes; the ID identifies the geometry, not its opacity.
	dc := newPickContext(16, 16)
	dc.Shader = NewSolidColorShader(pickCamera(16, 16), Color{1, 0, 0, 0.5})
	tri := flatTriangle(3)
	tri.ID = 77
	dc.DrawTriangle(tri)

	id, _, hit := dc.Pick(8, 8)
	if !hit || id != 77 {
		t.Fatalf("transparent fragment should record ID: id=%d hit=%v", id, hit)
	}
}

func TestPickWireframe(t *testing.T) {
	dc := NewContext(24, 24)
	dc.Cull = CullNone
	dc.Wireframe = true
	dc.Shader = &screenIdentityShader{}
	tri := NewTriangleForPoints(V(-0.6, -0.6, 0.5), V(0.6, -0.6, 0.5), V(0, 0.6, 0.5))
	tri.ID = 31
	dc.DrawTriangle(tri)

	// The interior is empty but the edges are pickable. NDC (0,0) is the
	// canvas center, well inside this triangle and away from its edges.
	if _, _, hit := dc.Pick(12, 12); hit {
		t.Fatalf("wireframe interior should be empty")
	}
	found := false
	for y := 0; y < 24 && !found; y++ {
		for x := 0; x < 24; x++ {
			if id, _, hit := dc.Pick(x, y); hit {
				if id != tri.ID {
					t.Fatalf("wireframe pixel picked %d, want %d", id, tri.ID)
				}
				found = true
				break
			}
		}
	}
	if !found {
		t.Fatalf("wireframe produced no pickable pixels")
	}
}

func TestPickOutsideCanvas(t *testing.T) {
	dc := newPickContext(8, 8)
	tri := flatTriangle(3)
	tri.ID = 5
	dc.DrawTriangle(tri)

	for _, p := range [][2]int{{-1, 0}, {0, -1}, {8, 0}, {0, 8}, {100, 100}, {-100, -100}} {
		id, depth, hit := dc.Pick(p[0], p[1])
		if hit {
			t.Fatalf("outside pixel %v reported a hit", p)
		}
		if id != NoID {
			t.Fatalf("outside pixel %v reported id %d", p, id)
		}
		if depth != math.MaxFloat64 {
			t.Fatalf("outside pixel %v reported depth %v", p, depth)
		}
	}
}

func TestPickEmptyPixel(t *testing.T) {
	dc := newPickContext(8, 8)
	id, depth, hit := dc.Pick(4, 4)
	if hit || id != NoID || depth != math.MaxFloat64 {
		t.Fatalf("empty pixel should miss: id=%d depth=%v hit=%v", id, depth, hit)
	}
	// Inside the canvas with a miss, Pick returns whatever the depth buffer
	// holds, so callers can distinguish "far away" from "not covered".
	dc.ClearDepthBufferWith(3.5)
	_, depth, hit = dc.Pick(4, 4)
	if hit || depth != 3.5 {
		t.Fatalf("missed pixel should report buffer depth 3.5, got %v hit=%v", depth, hit)
	}
}

func TestPickWithoutExplicitID(t *testing.T) {
	// Drawing without an ID still counts as a hit; the ID is NoID.
	dc := newPickContext(16, 16)
	tri := flatTriangle(3)
	dc.DrawTriangle(tri)
	id, _, hit := dc.Pick(8, 8)
	if !hit {
		t.Fatalf("expected a hit from un-IDed geometry")
	}
	if id != NoID {
		t.Fatalf("expected NoID, got %d", id)
	}
}

func TestPickWithIDOverridesPrimitiveFields(t *testing.T) {
	dc := newPickContext(16, 16)
	tri := flatTriangle(3)
	tri.ID = 1
	dc.DrawTriangleWithID(tri, 2)
	if id, _, hit := dc.Pick(8, 8); !hit || id != 2 {
		t.Fatalf("DrawTriangleWithID should override: id=%d hit=%v", id, hit)
	}

	dc2 := newPickContext(16, 16)
	dc2.DrawTrianglesWithID([]*Triangle{tri}, 3)
	if id, _, hit := dc2.Pick(8, 8); !hit || id != 3 {
		t.Fatalf("DrawTrianglesWithID should override: id=%d hit=%v", id, hit)
	}

	mesh := NewTriangleMesh([]*Triangle{tri})
	meshtri := mesh.Triangles[0]
	meshtri.ID = 4
	dc3 := newPickContext(16, 16)
	dc3.DrawMesh(mesh)
	if id, _, hit := dc3.Pick(8, 8); !hit || id != 4 {
		t.Fatalf("DrawMesh should honor triangle ID: id=%d hit=%v", id, hit)
	}

	dc4 := newPickContext(16, 16)
	dc4.DrawMeshWithID(mesh, 5)
	if id, _, hit := dc4.Pick(8, 8); !hit || id != 5 {
		t.Fatalf("DrawMeshWithID should override: id=%d hit=%v", id, hit)
	}
}

func TestPickMeshIDField(t *testing.T) {
	mesh := NewTriangleMesh([]*Triangle{flatTriangle(3)})
	mesh.Triangles[0].ID = 8
	mesh.ID = 9
	dc := newPickContext(16, 16)
	dc.DrawMesh(mesh)
	if id, _, hit := dc.Pick(8, 8); !hit || id != 9 {
		t.Fatalf("mesh ID should override triangle IDs: id=%d hit=%v", id, hit)
	}
}

func TestPickClippedTriangleKeepsID(t *testing.T) {
	// A triangle that straddles the near plane must be clipped; the fragments
	// that survive should carry the original ID.
	dc := newPickContext(32, 32)
	// The camera is at z=-5 looking toward +z with near=1 (z= -4 in view
	// space). Points at z = -4.5 are behind the near plane, points at z = 0 are
	// in front, so this triangle is clipped.
	tri := NewTriangleForPoints(
		V(-4, -4, -4.5),
		V(4, -4, -4.5),
		V(0, 4, 0),
	)
	tri.ID = 123
	info := dc.DrawTriangle(tri)
	if info.UpdatedPixels == 0 {
		t.Fatalf("expected the clipped triangle to cover some pixels")
	}
	found := false
	for y := 0; y < 32 && !found; y++ {
		for x := 0; x < 32; x++ {
			if id, _, hit := dc.Pick(x, y); hit {
				if id != tri.ID {
					t.Fatalf("clipped fragment at (%d,%d) picked %d, want %d", x, y, id, tri.ID)
				}
				found = true
			}
		}
	}
	if !found {
		t.Fatalf("clipped triangle produced no pickable pixels")
	}
}

func TestPickClippedBehindCameraIsNotPickable(t *testing.T) {
	// An entirely behind-the-camera triangle produces no fragments and must
	// leave no IDs behind.
	dc := newPickContext(16, 16)
	tri := NewTriangleForPoints(
		V(-1, -1, -6),
		V(1, -1, -6),
		V(0, 1, -6),
	)
	tri.ID = 999
	dc.DrawTriangle(tri)
	for y := 0; y < 16; y++ {
		for x := 0; x < 16; x++ {
			if _, _, hit := dc.Pick(x, y); hit {
				t.Fatalf("fully clipped triangle should not be pickable at (%d,%d)", x, y)
			}
		}
	}
}

func TestPickDepthMatchesDepthBuffer(t *testing.T) {
	dc := newPickContext(16, 16)
	tri := flatTriangle(3)
	tri.ID = 3
	dc.DrawTriangle(tri)
	for y := 0; y < 16; y++ {
		for x := 0; x < 16; x++ {
			_, depth, hit := dc.Pick(x, y)
			if !hit {
				continue
			}
			if got := dc.DepthBuffer[y*16+x]; depth != got {
				t.Fatalf("pick depth %v != depth buffer %v at (%d,%d)", depth, got, x, y)
			}
		}
	}
}

func TestPickDepthTestRecordsNearerDepth(t *testing.T) {
	dc := newPickContext(16, 16)
	near := flatTriangle(2)
	near.ID = 1
	far := flatTriangle(8)
	far.ID = 2
	dc.DrawTriangle(far)
	dc.DrawTriangle(near)
	_, depthNear, _ := dc.Pick(8, 8)

	// Draw the far triangle into a fresh context to get its standalone depth.
	dc2 := newPickContext(16, 16)
	dc2.DrawTriangle(far)
	_, depthFar, _ := dc2.Pick(8, 8)

	if !(depthNear < depthFar) {
		t.Fatalf("near depth %v should be less than far depth %v", depthNear, depthFar)
	}
}

func TestClearDepthResetsIDBuffer(t *testing.T) {
	dc := newPickContext(16, 16)
	tri := flatTriangle(3)
	tri.ID = 6
	dc.DrawTriangle(tri)
	if _, _, hit := dc.Pick(8, 8); !hit {
		t.Fatalf("expected a hit before clearing")
	}
	dc.ClearDepthBuffer()
	if id, _, hit := dc.Pick(8, 8); hit || id != NoID {
		t.Fatalf("depth clear should reset IDs: id=%d hit=%v", id, hit)
	}
}

func TestClearColorResetsIDBuffer(t *testing.T) {
	dc := newPickContext(16, 16)
	tri := flatTriangle(3)
	tri.ID = 6
	dc.DrawTriangle(tri)
	dc.ClearColorBuffer()
	if _, _, hit := dc.Pick(8, 8); hit {
		t.Fatalf("color clear should reset ID state")
	}
}

func TestClearDepthWithKeepsConsistentState(t *testing.T) {
	dc := newPickContext(16, 16)
	tri := flatTriangle(3)
	tri.ID = 6
	dc.DrawTriangle(tri)
	// Clearing depth to a custom value is still a depth clear; IDs must reset.
	dc.ClearDepthBufferWith(0)
	if _, _, hit := dc.Pick(8, 8); hit {
		t.Fatalf("custom depth clear should reset ID state")
	}
	// Resume with the conventional far value and confirm drawing records IDs
	// again. (Clearing to 0 deliberately occludes everything, which is why the
	// reset is observable only through Pick.)
	dc.ClearDepthBuffer()
	dc.DrawTriangle(tri)
	if id, _, hit := dc.Pick(8, 8); !hit || id != 6 {
		t.Fatalf("draw after clear failed: id=%d hit=%v", id, hit)
	}
}

func TestPickNewContextIsEmpty(t *testing.T) {
	dc := NewContext(4, 4)
	id, depth, hit := dc.Pick(2, 2)
	if hit || id != NoID || depth != math.MaxFloat64 {
		t.Fatalf("new context should be empty: id=%d depth=%v hit=%v", id, depth, hit)
	}
}

func TestDrawLinesWithID(t *testing.T) {
	dc := newPickContext(24, 24)
	dc.Wireframe = false
	dc.Shader = NewSolidColorShader(pickCamera(24, 24), White)
	line := NewLineForPoints(V(0, 0, 3), V(3, 3, 3))
	line.ID = 44
	dc.DrawLine(line)
	found := false
	for y := 0; y < 24; y++ {
		for x := 0; x < 24; x++ {
			if id, _, hit := dc.Pick(x, y); hit {
				if id != 44 {
					t.Fatalf("line pixel picked %d, want 44", id)
				}
				found = true
			}
		}
	}
	if !found {
		t.Fatalf("line produced no pickable pixels")
	}
}

func TestIDBufferStaysEmptyOutsideGeometry(t *testing.T) {
	// A triangle in only part of the viewport should leave the rest at NoID.
	dc := newPickContext(32, 32)
	tri := NewTriangleForPoints(V(-1, -1, 3), V(0, -1, 3), V(0, 1, 3))
	tri.ID = 12
	dc.DrawTriangle(tri)
	id, _, hit := dc.Pick(30, 30)
	if hit {
		t.Fatalf("expected no hit in uncovered corner, got id=%d", id)
	}
}

func TestPickParallelMeshDrawIsConsistent(t *testing.T) {
	// DrawMesh splits work across goroutines. Whichever primitive wins the
	// depth test, Pick must agree with the depth buffer and the color that the
	// last writer produced.
	const w, h = 48, 48
	dc := NewContext(w, h)
	dc.Cull = CullNone
	dc.Shader = NewSolidColorShader(pickCamera(w, h), White)

	near := quad(-0.8, -0.8, 0.8, 0.8, 0.25)
	for _, tri := range near {
		tri.ID = 1
	}
	far := quad(-0.9, -0.9, 0.9, 0.9, 0.8)
	for _, tri := range far {
		tri.ID = 2
	}

	info := dc.DrawMesh(NewTriangleMesh(append(far, near...)))
	if info.UpdatedPixels == 0 {
		t.Fatalf("expected some pixels to be written")
	}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			id, depth, hit := dc.Pick(x, y)
			if !hit {
				continue
			}
			if depth != dc.DepthBuffer[y*w+x] {
				t.Fatalf("pick depth mismatch at (%d,%d)", x, y)
			}
			// The visible surface is always one of the two primitives; the
			// nearer quad wins wherever it covers the pixel.
			if id != 1 && id != 2 {
				t.Fatalf("unexpected id %d at (%d,%d)", id, x, y)
			}
		}
	}
	// Center is covered by both, so it must be the near primitive.
	if id, _, hit := dc.Pick(w/2, h/2); !hit || id != 1 {
		t.Fatalf("center should pick near primitive: id=%d hit=%v", id, hit)
	}
}

func TestDrawTriangleWithoutWriteDepth(t *testing.T) {
	// With depth writes disabled the depth buffer keeps its cleared value, so
	// the pixel cannot claim a visible primitive: Pick must report a miss
	// rather than inventing an ID for geometry that never entered the depth
	// buffer.
	dc := newPickContext(16, 16)
	dc.WriteDepth = false
	tri := flatTriangle(3)
	tri.ID = 9
	dc.DrawTriangle(tri)
	if id, _, hit := dc.Pick(8, 8); hit || id != NoID {
		t.Fatalf("no depth write should mean no pick: id=%d hit=%v", id, hit)
	}
}
