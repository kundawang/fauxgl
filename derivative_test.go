package fauxgl

import (
	"math"
	"testing"
)

// derivFragment is one observed fragment shader invocation.
type derivFragment struct {
	x, y         int
	uv           Vector
	dUVDx, dUVDy Vector
}

// coordinateDerivShader implements DerivativeShader and records every
// fragment together with its pixel coordinates. The shader interface only
// receives the interpolated Vertex, so pixel coordinates are recovered by
// projecting the interpolated clip-space Output back through the screen
// transform (tests use a fixed context size, halfWidth = halfHeight = 32).
type coordinateDerivShader struct {
	half      float64
	fragments []derivFragment
}

func (s *coordinateDerivShader) Vertex(v Vertex) Vertex { return v }

func (s *coordinateDerivShader) Fragment(v Vertex) Color { return White }

func (s *coordinateDerivShader) FragmentDerivative(v Vertex, dUVDx, dUVDy Vector) Color {
	ndc := v.Output.DivScalar(v.Output.W)
	sx := (ndc.X + 1) * s.half
	sy := (1 - ndc.Y) * s.half
	s.fragments = append(s.fragments, derivFragment{
		x: int(math.Floor(sx)), y: int(math.Floor(sy)),
		uv: v.Texture, dUVDx: dUVDx, dUVDy: dUVDy,
	})
	return White
}

// oldShader implements only the original Shader interface (no derivative
// method), exercising the backward-compatibility path.
type oldShader struct {
	fragmentCalls int
}

func (s *oldShader) Vertex(v Vertex) Vertex { return v }

func (s *oldShader) Fragment(v Vertex) Color {
	s.fragmentCalls++
	return White
}

// screenVertex builds a vertex whose clip-space position projects to pixel
// (px, py) in a context of the given size with homogeneous weight w. Its
// texture coordinates equal the screen position, so an axis-aligned
// triangle has exact derivatives dUV/dx == (1, 0) and dUV/dy == (0, 1).
func screenVertex(px, py, w float64, width, height int) Vertex {
	ndcX := px/(float64(width)/2) - 1
	ndcY := 1 - py/(float64(height)/2)
	return Vertex{
		Texture: Vector{px, py, 0},
		Output:  VectorW{ndcX * w, ndcY * w, 0, w},
	}
}

func newDerivTestContext(width, height int) *Context {
	dc := NewContext(width, height)
	dc.Cull = CullNone
	dc.ReadDepth = false
	dc.WriteDepth = false
	dc.ClearColor = Black
	dc.ClearColorBuffer()
	return dc
}

func fragMap(frags []derivFragment) map[[2]int]derivFragment {
	m := make(map[[2]int]derivFragment, len(frags))
	for _, f := range frags {
		m[[2]int{f.x, f.y}] = f
	}
	return m
}

// fdClose compares an analytic fragment derivative against a one-pixel
// finite difference. A forward finite difference of a perspective-correct
// interpolant carries O(second derivative) discretization error that grows
// with the w spread, so the check uses a 10% relative tolerance; the exact
// correctness bar is enforced separately by referenceDerivatives at 1e-9.
func fdClose(got, want Vector) bool {
	close1 := func(a, b float64) bool {
		tol := math.Max(1e-3, 0.1*math.Max(math.Abs(a), math.Abs(b)))
		return math.Abs(a-b) <= tol
	}
	return close1(got.X, want.X) && close1(got.Y, want.Y) && close1(got.Z, want.Z)
}

// finiteDifference returns one-pixel finite differences of the interpolated
// UV at (x, y) using neighboring rendered fragments. A border neighbor that
// was not rendered yields ok == false for that axis.
func finiteDifference(m map[[2]int]derivFragment, x, y int) (fdx, fdy Vector, okX, okY bool) {
	cur, has := m[[2]int{x, y}]
	if !has {
		return Vector{}, Vector{}, false, false
	}
	if right, has := m[[2]int{x + 1, y}]; has {
		fdx = right.uv.Sub(cur.uv)
		okX = true
	}
	if below, has := m[[2]int{x, y + 1}]; has {
		fdy = below.uv.Sub(cur.uv)
		okY = true
	}
	return fdx, fdy, okX, okY
}

// referenceDerivatives independently computes the perspective-correct UV
// derivatives at an arbitrary screen point, using the same quotient-rule
// math but driven directly from the triangle's vertices rather than from
// the rasterizer's internal state.
func referenceDerivatives(v0, v1, v2 Vertex, s0, s1, s2, p Vector) (dUVDx, dUVDy Vector, ok bool) {
	g0, g1, g2, area2 := gradientWeights(s0, s1, s2)
	if area2 == 0 || !finiteF(area2) {
		return Vector{}, Vector{}, false
	}
	b := Barycentric(s0, s1, s2, p)
	r0 := 1 / v0.Output.W
	r1 := 1 / v1.Output.W
	r2 := 1 / v2.Output.W
	r := b.X*r0 + b.Y*r1 + b.Z*r2
	gr := g0.MulScalar(r0).Add(g1.MulScalar(r1)).Add(g2.MulScalar(r2))
	grad := func(q0, q1, q2 float64) Vector {
		return g0.MulScalar(q0 * r0).
			Add(g1.MulScalar(q1 * r1)).
			Add(g2.MulScalar(q2 * r2))
	}
	t0, t1, t2 := v0.Texture, v1.Texture, v2.Texture
	gxX := grad(t0.X, t1.X, t2.X)
	gxY := grad(t0.Y, t1.Y, t2.Y)
	gxZ := grad(t0.Z, t1.Z, t2.Z)
	gux := Vector{gxX.X, gxY.X, gxZ.X}
	guy := Vector{gxX.Y, gxY.Y, gxZ.Y}
	// perspective-correct interpolated UV at p
	uv := t0.MulScalar(b.X * r0).
		Add(t1.MulScalar(b.Y * r1)).
		Add(t2.MulScalar(b.Z * r2)).
		MulScalar(1 / r)
	gu := uv.MulScalar(r)
	invR2 := 1 / (r * r)
	dx := gux.MulScalar(r).Sub(gu.MulScalar(gr.X)).MulScalar(invR2)
	dy := guy.MulScalar(r).Sub(gu.MulScalar(gr.Y)).MulScalar(invR2)
	return dx, dy, finiteV(dx) && finiteV(dy)
}

// TestDerivativesScreenAligned renders a screen-space right triangle whose
// UV components track screen x and y and checks every fragment reports
// dUV/dx == (1, 0) and dUV/dy == (0, 1).
func TestDerivativesScreenAligned(t *testing.T) {
	const size = 64
	dc := newDerivTestContext(size, size)
	shader := &coordinateDerivShader{half: size / 2}
	dc.Shader = shader

	tri := NewTriangle(
		screenVertex(8, 8, 1, size, size),
		screenVertex(56, 8, 1, size, size),
		screenVertex(8, 56, 1, size, size),
	)
	info := dc.DrawTriangle(tri)
	if len(shader.fragments) == 0 {
		t.Fatal("no fragments rendered")
	}
	if info.TotalPixels != uint64(len(shader.fragments)) {
		t.Fatalf("fragment count mismatch: %d vs %d", info.TotalPixels, len(shader.fragments))
	}
	for _, f := range shader.fragments {
		if !finiteV(f.dUVDx) || !finiteV(f.dUVDy) {
			t.Fatalf("non-finite derivative at (%d,%d): %v %v", f.x, f.y, f.dUVDx, f.dUVDy)
		}
		if math.Abs(f.dUVDx.X-1) > 1e-9 || math.Abs(f.dUVDx.Y) > 1e-9 {
			t.Fatalf("bad dUV/dx at (%d,%d): %v", f.x, f.y, f.dUVDx)
		}
		if math.Abs(f.dUVDy.X) > 1e-9 || math.Abs(f.dUVDy.Y-1) > 1e-9 {
			t.Fatalf("bad dUV/dy at (%d,%d): %v", f.x, f.y, f.dUVDy)
		}
	}
}

// TestDerivativesPerspective uses vertices with different w and checks that
// the reported derivatives are perspective-correct: they must match both an
// independent quotient-rule reference and one-pixel finite differences,
// while differing from the (1,0)/(0,1) result that affine interpolation
// would produce.
func TestDerivativesPerspective(t *testing.T) {
	const size = 64
	dc := newDerivTestContext(size, size)
	shader := &coordinateDerivShader{half: size / 2}
	dc.Shader = shader

	vs := [3]Vertex{
		screenVertex(6, 6, 1, size, size),
		screenVertex(58, 10, 7, size, size),
		screenVertex(14, 58, 3, size, size),
	}
	s0 := Vector{6, 6, 0}
	s1 := Vector{58, 10, 0}
	s2 := Vector{14, 58, 0}
	dc.DrawTriangle(NewTriangle(vs[0], vs[1], vs[2]))
	if len(shader.fragments) == 0 {
		t.Fatal("no fragments rendered")
	}
	m := fragMap(shader.fragments)

	affineMismatch := 0
	fdChecked := 0
	refChecked := 0
	for _, f := range m {
		if !finiteV(f.dUVDx) || !finiteV(f.dUVDy) {
			t.Fatalf("non-finite derivative at (%d,%d): %v %v", f.x, f.y, f.dUVDx, f.dUVDy)
		}
		// Plain affine interpolation of UVs equal to screen position would
		// give exactly (1,0)/(0,1) everywhere; perspective correction must
		// make the derivative deviate.
		if math.Abs(f.dUVDx.X-1) > 1e-6 || math.Abs(f.dUVDx.Y) > 1e-6 {
			affineMismatch++
		}
		// independent analytic reference at the fragment center
		center := Vector{float64(f.x) + 0.5, float64(f.y) + 0.5, 0}
		if rdx, rdy, ok := referenceDerivatives(vs[0], vs[1], vs[2], s0, s1, s2, center); ok {
			refChecked++
			if math.Abs(f.dUVDx.X-rdx.X) > 1e-9 || math.Abs(f.dUVDx.Y-rdx.Y) > 1e-9 {
				t.Fatalf("reference dUV/dx mismatch at (%d,%d): got %v want %v",
					f.x, f.y, f.dUVDx, rdx)
			}
			if math.Abs(f.dUVDy.X-rdy.X) > 1e-9 || math.Abs(f.dUVDy.Y-rdy.Y) > 1e-9 {
				t.Fatalf("reference dUV/dy mismatch at (%d,%d): got %v want %v",
					f.x, f.y, f.dUVDy, rdy)
			}
		}
		// one-pixel finite differences of the actual interpolated UVs
		fdx, fdy, okX, okY := finiteDifference(m, f.x, f.y)
		if okX {
			fdChecked++
			if !fdClose(f.dUVDx, fdx) {
				t.Fatalf("finite-diff dUV/dx mismatch at (%d,%d): got %v want %v",
					f.x, f.y, f.dUVDx, fdx)
			}
		}
		if okY {
			if !fdClose(f.dUVDy, fdy) {
				t.Fatalf("finite-diff dUV/dy mismatch at (%d,%d): got %v want %v",
					f.x, f.y, f.dUVDy, fdy)
			}
		}
	}
	if fdChecked == 0 || refChecked == 0 {
		t.Fatal("no interior fragments available for derivative verification")
	}
	if affineMismatch == 0 {
		t.Fatal("derivatives match affine interpolation everywhere; perspective correction missing")
	}
}

// TestDerivativesClipping forces clipping to generate new vertices and
// sub-triangles, then verifies every rendered fragment gets finite
// derivatives consistent with finite differences.
func TestDerivativesClipping(t *testing.T) {
	const size = 64
	dc := newDerivTestContext(size, size)
	shader := &coordinateDerivShader{half: size / 2}
	dc.Shader = shader

	clipVertex := func(cx, cy, cw, u, v float64) Vertex {
		return Vertex{
			Texture: Vector{u, v, 0},
			Output:  VectorW{cx, cy, 0, cw},
		}
	}
	src := NewTriangle(
		clipVertex(-1.6, -1.2, 1, 0, 0),
		clipVertex(1.8, -0.6, 1.3, 40, 10),
		clipVertex(0.4, 1.7, 0.6, 12, 50),
	)
	if clipped := ClipTriangle(src); len(clipped) < 2 {
		t.Fatalf("expected clipping to split the triangle, got %d", len(clipped))
	}
	dc.DrawTriangle(src)
	if len(shader.fragments) == 0 {
		t.Fatal("no fragments rendered after clipping")
	}
	m := fragMap(shader.fragments)
	checked := 0
	for _, f := range m {
		if !finiteV(f.dUVDx) || !finiteV(f.dUVDy) || !finiteV(f.uv) {
			t.Fatalf("non-finite value in clipped fragment: uv %v dx %v dy %v",
				f.uv, f.dUVDx, f.dUVDy)
		}
		fdx, fdy, okX, okY := finiteDifference(m, f.x, f.y)
		if okX {
			checked++
			if !fdClose(f.dUVDx, fdx) {
				t.Fatalf("clipped dUV/dx mismatch at (%d,%d): got %v want %v",
					f.x, f.y, f.dUVDx, fdx)
			}
		}
		if okY {
			if !fdClose(f.dUVDy, fdy) {
				t.Fatalf("clipped dUV/dy mismatch at (%d,%d): got %v want %v",
					f.x, f.y, f.dUVDy, fdy)
			}
		}
	}
	if checked == 0 {
		t.Fatal("no interior fragments in clipped output")
	}
}

// TestDerivativesDegenerate covers zero-area triangles and non-finite
// geometry. Zero-area triangles rasterize nothing; the basis constructor
// must also reject non-finite w/coordinates up front so such values can
// never propagate into a shader.
func TestDerivativesDegenerate(t *testing.T) {
	const size = 64
	dc := newDerivTestContext(size, size)
	shader := &coordinateDerivShader{half: size / 2}
	dc.Shader = shader

	raw := func(v0, v1, v2 Vertex) *Triangle {
		return &Triangle{v0, v1, v2} // skip NewTriangle's FixNormals
	}

	// collinear vertices: zero screen area
	dc.DrawTriangle(raw(
		screenVertex(10, 10, 1, size, size),
		screenVertex(30, 10, 1, size, size),
		screenVertex(50, 10, 1, size, size),
	))
	if len(shader.fragments) != 0 {
		t.Fatalf("collinear triangle produced %d derivative fragments", len(shader.fragments))
	}

	// duplicated vertex: zero area
	dc.DrawTriangle(raw(
		screenVertex(12, 12, 1, size, size),
		screenVertex(12, 12, 1, size, size),
		screenVertex(40, 44, 1, size, size),
	))
	if len(shader.fragments) != 0 {
		t.Fatalf("duplicated-vertex triangle produced %d derivative fragments", len(shader.fragments))
	}

	// basis-level guards against zero area and non-finite inputs
	s0 := Vector{1, 1, 0}
	s1 := Vector{3, 1, 0}
	s2 := Vector{5, 1, 0}
	goodV := func(px, py, ww float64) Vertex {
		return screenVertex(px, py, ww, size, size)
	}
	if _, ok := newDerivativeBasis(
		goodV(1, 1, 1), goodV(3, 1, 1), goodV(5, 1, 1), s0, s1, s2); ok {
		t.Fatal("zero-area basis must be rejected")
	}
	vNaN := goodV(4, 4, 1)
	vNaN.Output.W = math.NaN()
	s2ok := Vector{5, 5, 0}
	if _, ok := newDerivativeBasis(goodV(1, 1, 1), goodV(3, 1, 1), vNaN, s0, s1, s2ok); ok {
		t.Fatal("non-finite w basis must be rejected")
	}
	vInf := goodV(4, 4, 1)
	vInf.Output.W = math.Inf(1)
	// 1/Inf == 0 is finite, so the basis is valid; the per-fragment
	// derivative() guard is what keeps such geometry from reaching the
	// shader with a non-finite result.
	basis, ok := newDerivativeBasis(goodV(1, 1, 1), goodV(3, 1, 1), vInf, s0, s1, s2ok)
	if !ok {
		t.Fatal("1/Inf is finite; the basis should be usable until a fragment proves otherwise")
	}
	// w == 0 makes 1/w infinite: basis construction must reject it.
	vZeroW := goodV(4, 4, 1)
	vZeroW.Output.W = 0
	if _, ok := newDerivativeBasis(goodV(1, 1, 1), goodV(3, 1, 1), vZeroW, s0, s1, s2ok); ok {
		t.Fatal("zero w (infinite 1/w) basis must be rejected")
	}
	if _, _, ok := basis.derivative(0.5, 0.5, 0, Vector{1, 2, 0}); !ok {
		t.Fatal("ordinary fragment on this basis should evaluate fine")
	}
	vBadUV := goodV(4, 4, 1)
	vBadUV.Texture.Y = math.Inf(-1)
	if _, ok := newDerivativeBasis(goodV(1, 1, 1), goodV(3, 1, 1), vBadUV, s0, s1, s2ok); ok {
		t.Fatal("non-finite UV basis must be rejected")
	}
}

// TestDerivativesSharedEdge renders two triangles sharing an edge with
// different w sets. Each triangle is recorded separately so finite
// differences never cross the seam: the two triangles have different
// perspective parametrizations, so derivatives legitimately differ on
// either side of the shared edge (as they do for hardware quad-based
// derivatives as well). A combined pass additionally checks that every
// fragment, including the ones on the seam, stays finite.
func TestDerivativesSharedEdge(t *testing.T) {
	const size = 64

	a := screenVertex(10, 10, 1, size, size)
	b := screenVertex(54, 10, 5, size, size)
	c := screenVertex(54, 54, 2, size, size)
	d := screenVertex(10, 54, 1, size, size)
	tri1 := &Triangle{a, b, c}
	tri2 := &Triangle{a, c, d}

	checkOne := func(tri *Triangle) {
		dc := newDerivTestContext(size, size)
		shader := &coordinateDerivShader{half: size / 2}
		dc.Shader = shader
		dc.DrawTriangle(tri)
		if len(shader.fragments) == 0 {
			t.Fatal("no fragments rendered")
		}
		m := fragMap(shader.fragments)
		checked := 0
		for _, f := range m {
			if !finiteV(f.dUVDx) || !finiteV(f.dUVDy) {
				t.Fatalf("non-finite derivative near shared edge at (%d,%d)", f.x, f.y)
			}
			fdx, fdy, okX, okY := finiteDifference(m, f.x, f.y)
			if okX {
				checked++
				if !fdClose(f.dUVDx, fdx) {
					t.Fatalf("shared-edge dUV/dx mismatch at (%d,%d): got %v want %v",
						f.x, f.y, f.dUVDx, fdx)
				}
			}
			if okY && !fdClose(f.dUVDy, fdy) {
				t.Fatalf("shared-edge dUV/dy mismatch at (%d,%d): got %v want %v",
					f.x, f.y, f.dUVDy, fdy)
			}
		}
		if checked == 0 {
			t.Fatal("no interior fragments in shared-edge triangle")
		}
	}
	checkOne(tri1)
	checkOne(tri2)

	// combined pass: every seam fragment must still be finite
	dc := newDerivTestContext(size, size)
	shader := &coordinateDerivShader{half: size / 2}
	dc.Shader = shader
	dc.DrawTriangle(tri1)
	dc.DrawTriangle(tri2)
	if len(shader.fragments) == 0 {
		t.Fatal("no fragments rendered in combined pass")
	}
	for _, f := range shader.fragments {
		if !finiteV(f.dUVDx) || !finiteV(f.dUVDy) {
			t.Fatalf("non-finite seam derivative at (%d,%d): %v %v",
				f.x, f.y, f.dUVDx, f.dUVDy)
		}
	}
}

// TestDerivativesFragmentCenters places vertices at sub-pixel offsets so
// fragment centers sit close to triangle edges and checks finiteness and
// finite-difference agreement everywhere.
func TestDerivativesFragmentCenters(t *testing.T) {
	const size = 64
	dc := newDerivTestContext(size, size)
	shader := &coordinateDerivShader{half: size / 2}
	dc.Shader = shader

	tri := NewTriangle(
		screenVertex(8.37, 8.61, 1, size, size),
		screenVertex(55.19, 9.43, 2.5, size, size),
		screenVertex(9.83, 55.77, 4.5, size, size),
	)
	dc.DrawTriangle(tri)
	if len(shader.fragments) == 0 {
		t.Fatal("no fragments rendered")
	}
	m := fragMap(shader.fragments)
	for _, f := range m {
		if !finiteV(f.dUVDx) || !finiteV(f.dUVDy) || !finiteV(f.uv) {
			t.Fatalf("non-finite value near edge at (%d,%d)", f.x, f.y)
		}
		fdx, fdy, okX, okY := finiteDifference(m, f.x, f.y)
		if okX && !fdClose(f.dUVDx, fdx) {
			t.Fatalf("near-edge dUV/dx mismatch at (%d,%d): got %v want %v",
				f.x, f.y, f.dUVDx, fdx)
		}
		if okY && !fdClose(f.dUVDy, fdy) {
			t.Fatalf("near-edge dUV/dy mismatch at (%d,%d): got %v want %v",
				f.x, f.y, f.dUVDy, fdy)
		}
	}
}

// TestShaderWithoutDerivativesKeepsOldPath confirms a shader implementing
// only the original interface renders through Fragment unchanged.
func TestShaderWithoutDerivativesKeepsOldPath(t *testing.T) {
	const size = 32
	dc := newDerivTestContext(size, size)
	shader := &oldShader{}
	dc.Shader = shader
	tri := NewTriangle(
		screenVertex(4, 4, 1, size, size),
		screenVertex(28, 4, 1, size, size),
		screenVertex(4, 28, 1, size, size),
	)
	info := dc.DrawTriangle(tri)
	if shader.fragmentCalls == 0 {
		t.Fatal("old shader Fragment was never called")
	}
	if uint64(shader.fragmentCalls) != info.TotalPixels {
		t.Fatalf("old shader call count %d != rendered pixels %d",
			shader.fragmentCalls, info.TotalPixels)
	}
	if _, ok := interface{}(shader).(DerivativeShader); ok {
		t.Fatal("old shader must not satisfy DerivativeShader")
	}
}

// fallbackShader implements DerivativeShader and counts which entry point
// the pipeline picks, so the fallback behavior on unusable geometry can be
// observed.
type fallbackShader struct {
	fragmentCalls int
	derivCalls    int
}

func (s *fallbackShader) Vertex(v Vertex) Vertex { return v }
func (s *fallbackShader) Fragment(v Vertex) Color {
	s.fragmentCalls++
	return White
}
func (s *fallbackShader) FragmentDerivative(v Vertex, dUVDx, dUVDy Vector) Color {
	if !finiteV(dUVDx) || !finiteV(dUVDy) {
		panic("non-finite derivative reached FragmentDerivative")
	}
	s.derivCalls++
	return White
}

// TestDerivativeFallbackOnBadGeometry renders a DerivativeShader through a
// triangle whose zero-area geometry cannot support derivatives and checks
// that no non-finite value ever reaches FragmentDerivative. A healthy
// triangle rendered through the same shader must use the derivative entry
// point instead.
func TestDerivativeFallbackOnBadGeometry(t *testing.T) {
	const size = 64

	// healthy triangle: derivative entry point must be used
	dc := newDerivTestContext(size, size)
	shader := &fallbackShader{}
	dc.Shader = shader
	dc.DrawTriangle(NewTriangle(
		screenVertex(8, 8, 1, size, size),
		screenVertex(40, 8, 1, size, size),
		screenVertex(8, 40, 1, size, size),
	))
	if shader.derivCalls == 0 || shader.fragmentCalls != 0 {
		t.Fatalf("healthy triangle: deriv=%d fragment=%d",
			shader.derivCalls, shader.fragmentCalls)
	}

	// zero-area triangle: renders no fragments, but must not panic or
	// invoke the derivative entry point with bad data
	dc2 := newDerivTestContext(size, size)
	shader2 := &fallbackShader{}
	dc2.Shader = shader2
	dc2.DrawTriangle(&Triangle{
		screenVertex(10, 10, 1, size, size),
		screenVertex(30, 10, 1, size, size),
		screenVertex(50, 10, 1, size, size),
	})
	if shader2.derivCalls != 0 {
		t.Fatalf("degenerate triangle must not reach FragmentDerivative: %d calls",
			shader2.derivCalls)
	}

	// non-finite UV input on an otherwise solid triangle: the basis is
	// rejected up front and every fragment goes through plain Fragment
	dc3 := newDerivTestContext(size, size)
	shader3 := &fallbackShader{}
	dc3.Shader = shader3
	bad := NewTriangle(
		screenVertex(8, 8, 1, size, size),
		screenVertex(40, 8, 1, size, size),
		screenVertex(8, 40, 1, size, size),
	)
	bad.V2.Texture.X = math.NaN()
	dc3.DrawTriangle(bad)
	if shader3.derivCalls != 0 {
		t.Fatalf("non-finite-UV triangle must not reach FragmentDerivative: %d calls",
			shader3.derivCalls)
	}
	if shader3.fragmentCalls == 0 {
		t.Fatal("non-finite-UV triangle should still render via the Fragment fallback")
	}
}
