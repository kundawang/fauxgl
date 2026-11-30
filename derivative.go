package fauxgl

import "math"

// DerivativeShader is an optional Shader extension for fragment shaders
// that need the screen-space derivatives of the interpolated texture
// coordinates. A Shader that implements this interface receives, for every
// fragment of a solid triangle, the perspective-correct derivatives
// dUV/dx and dUV/dy (change per pixel in screen x and y). This lets a
// software shader pick a texture filter footprint from the on-screen rate
// of change of the UV coordinates, instead of from the single interpolated
// UV point alone.
//
// Shaders that do not implement this interface keep working unchanged:
// their Fragment method is invoked exactly as before and their rendered
// output is unaffected.
type DerivativeShader interface {
	Shader
	FragmentDerivative(v Vertex, dUVDx, dUVDy Vector) Color
}

// derivativeBasis holds the per-triangle constants needed to evaluate the
// perspective-correct UV derivatives at each fragment.
//
// The rasterizer interpolates attributes with the standard
// perspective-correct weighting. For a generic attribute u:
//
//	r  = b0/w0 + b1/w1 + b2/w2          (= 1/w at the fragment)
//	Gu = b0*u0/w0 + b1*u1/w1 + b2*u2/w2
//	u  = Gu / r
//
// The barycentric weights b are affine in screen space, so their gradients
// are constant across the triangle. r and Gu are therefore also affine in
// screen space and their gradients are constant. The quotient rule gives:
//
//	du/dx = (dGu/dx*r - Gu*dr/dx) / r^2
//	du/dy = (dGu/dy*r - Gu*dr/dy) / r^2
//
// This remains exact when the three vertices have different w, unlike an
// affine interpolation of the vertex UVs.
type derivativeBasis struct {
	r0, r1, r2 float64 // 1/w at each vertex
	grx, gry   float64 // gradients of r: dr/dx, dr/dy
	gux, guy   Vector  // gradients of Gu for each UV component
}

func finiteF(x float64) bool {
	return !math.IsNaN(x) && !math.IsInf(x, 0)
}

func finiteV(v Vector) bool {
	return finiteF(v.X) && finiteF(v.Y) && finiteF(v.Z)
}

// gradientWeights returns the constant screen-space gradients of the three
// barycentric weight functions b0, b1, b2 for the triangle with the given
// screen-space vertices. The weights satisfy b0+b1+b2 = 1, so the three
// gradients sum to zero.
func gradientWeights(s0, s1, s2 Vector) (g0, g1, g2 Vector, area2 float64) {
	// signed doubled area: edge(s0, s1, s2)
	area2 = (s1.X-s2.X)*(s0.Y-s2.Y) - (s1.Y-s2.Y)*(s0.X-s2.X)
	if area2 == 0 {
		return Vector{}, Vector{}, Vector{}, 0
	}
	inv := 1 / area2
	// b0 = edge(s1, s2, p) / area2
	g0 = Vector{
		-(s1.Y - s2.Y) * inv,
		(s1.X - s2.X) * inv,
		0,
	}
	// b1 = edge(s2, s0, p) / area2
	g1 = Vector{
		-(s2.Y - s0.Y) * inv,
		(s2.X - s0.X) * inv,
		0,
	}
	// b2 = edge(s0, s1, p) / area2
	g2 = Vector{
		-(s0.Y - s1.Y) * inv,
		(s0.X - s1.X) * inv,
		0,
	}
	return g0, g1, g2, area2
}

// newDerivativeBasis precomputes the per-triangle derivative constants for
// the given clip-space vertices and their screen-space projections. It
// returns ok == false when the geometry cannot produce finite derivatives
// (zero screen area, zero/non-finite homogeneous w, or non-finite screen
// positions and UVs); callers must then fall back to the plain Fragment
// path.
func newDerivativeBasis(v0, v1, v2 Vertex, s0, s1, s2 Vector) (derivativeBasis, bool) {
	g0, g1, g2, area2 := gradientWeights(s0, s1, s2)
	r0 := 1 / v0.Output.W
	r1 := 1 / v1.Output.W
	r2 := 1 / v2.Output.W
	if area2 == 0 ||
		!finiteF(area2) || !finiteF(r0) || !finiteF(r1) || !finiteF(r2) ||
		!finiteV(s0) || !finiteV(s1) || !finiteV(s2) ||
		!finiteV(v0.Texture) || !finiteV(v1.Texture) || !finiteV(v2.Texture) {
		return derivativeBasis{}, false
	}
	gr := g0.MulScalar(r0).Add(g1.MulScalar(r1)).Add(g2.MulScalar(r2))
	// Gq = b0*q0/w0 + b1*q1/w1 + b2*q2/w2 for any UV component q; its
	// gradient is g0*q0/w0 + g1*q1/w1 + g2*q2/w2.
	t0, t1, t2 := v0.Texture, v1.Texture, v2.Texture
	gradient := func(q0, q1, q2 float64) Vector {
		return g0.MulScalar(q0 * r0).
			Add(g1.MulScalar(q1 * r1)).
			Add(g2.MulScalar(q2 * r2))
	}
	gxX := gradient(t0.X, t1.X, t2.X)
	gxY := gradient(t0.Y, t1.Y, t2.Y)
	gxZ := gradient(t0.Z, t1.Z, t2.Z)
	gux := Vector{gxX.X, gxY.X, gxZ.X} // dGu/dx for each UV component
	guy := Vector{gxX.Y, gxY.Y, gxZ.Y} // dGu/dy for each UV component
	return derivativeBasis{
		r0: r0, r1: r1, r2: r2,
		grx: gr.X, gry: gr.Y,
		gux: gux, guy: guy,
	}, true
}

// derivative evaluates dUV/dx and dUV/dy for a fragment with barycentric
// weights b0, b1, b2 and the already perspective-correct interpolated
// texture coordinates uv. The returned flag is false when a non-finite
// result would otherwise be produced, in which case the caller must handle
// that fragment through the plain Fragment path.
func (db derivativeBasis) derivative(b0, b1, b2 float64, uv Vector) (dUVDx, dUVDy Vector, ok bool) {
	r := b0*db.r0 + b1*db.r1 + b2*db.r2
	if r == 0 || !finiteF(r) || !finiteV(uv) {
		return Vector{}, Vector{}, false
	}
	// Gu = uv * r because the rasterizer interpolates uv = Gu / r.
	gu := uv.MulScalar(r)
	invR2 := 1 / (r * r)
	dx := db.gux.MulScalar(r).Sub(gu.MulScalar(db.grx)).MulScalar(invR2)
	dy := db.guy.MulScalar(r).Sub(gu.MulScalar(db.gry)).MulScalar(invR2)
	if !finiteV(dx) || !finiteV(dy) {
		return Vector{}, Vector{}, false
	}
	return dx, dy, true
}
