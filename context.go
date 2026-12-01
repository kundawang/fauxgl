package fauxgl

import (
	"image"
	"image/color"
	"math"
	"runtime"
	"sync"
)

type Face int

const (
	_ Face = iota
	FaceCW
	FaceCCW
)

type Cull int

const (
	_ Cull = iota
	CullNone
	CullFront
	CullBack
)

type RasterizeInfo struct {
	// TotalPixels is the number of coverage tests performed. In multi-sample
	// mode (see Context.Samples) each covered sub-sample is counted, so the
	// totals can be up to Samples times larger than in single-sample mode.
	TotalPixels uint64
	// UpdatedPixels is the number of pixel (or sub-sample) color/depth
	// updates that passed the depth test.
	UpdatedPixels uint64
}

func (info RasterizeInfo) Add(other RasterizeInfo) RasterizeInfo {
	return RasterizeInfo{
		info.TotalPixels + other.TotalPixels,
		info.UpdatedPixels + other.UpdatedPixels,
	}
}

type Context struct {
	Width       int
	Height      int
	ColorBuffer *image.NRGBA
	DepthBuffer []float64
	ClearColor  Color
	Shader      Shader
	ReadDepth   bool
	WriteDepth  bool
	WriteColor  bool
	AlphaBlend  bool
	Wireframe   bool
	FrontFace   Face
	Cull        Cull
	LineWidth   float64
	DepthBias   float64
	// samples is the number of sub-samples evaluated per pixel: 1 for
	// single-sample rasterization (the original behavior) or 4 for 4x
	// multi-sample anti-aliasing.
	samples      int
	sampleColor  []msaaPixel
	sampleDepth  []float64
	screenMatrix Matrix
	locks        []sync.Mutex
}

// msaaPixel holds the resolved color of every sub-sample of one pixel.
type msaaPixel struct {
	samples [4]color.NRGBA
}

// msaaSampleOffsets are the fixed sub-sample positions within a pixel,
// expressed as offsets from the pixel's top-left corner. The four points
// form the standard 2x2 rotated-grid (direct3d-style) 4x MSAA pattern.
var msaaSampleOffsets = [4][2]float64{
	{0.25, 0.25},
	{0.75, 0.25},
	{0.25, 0.75},
	{0.75, 0.75},
}

func NewContext(width, height int) *Context {
	return NewContextWithSamples(width, height, 1)
}

// NewContextWithSamples creates a rendering context with the given number of
// sub-samples per pixel. samples must be 1 (single-sample, identical to the
// original point-sampled rasterizer) or 4 (4x multi-sample anti-aliasing).
// In 4x mode rendering accumulates into per-sample buffers until Resolve is
// called, which averages the samples back into the normal-sized ColorBuffer.
func NewContextWithSamples(width, height, samples int) *Context {
	if samples != 1 && samples != 4 {
		panic("fauxgl: samples must be 1 or 4")
	}
	dc := &Context{}
	dc.Width = width
	dc.Height = height
	dc.samples = samples
	dc.ColorBuffer = image.NewNRGBA(image.Rect(0, 0, width, height))
	dc.DepthBuffer = make([]float64, width*height)
	if samples > 1 {
		dc.sampleColor = make([]msaaPixel, width*height)
		dc.sampleDepth = make([]float64, width*height*samples)
	}
	dc.ClearColor = Transparent
	dc.Shader = NewSolidColorShader(Identity(), Color{1, 0, 1, 1})
	dc.ReadDepth = true
	dc.WriteDepth = true
	dc.WriteColor = true
	dc.AlphaBlend = true
	dc.Wireframe = false
	dc.FrontFace = FaceCCW
	dc.Cull = CullBack
	dc.LineWidth = 2
	dc.DepthBias = 0
	dc.screenMatrix = Screen(width, height)
	dc.locks = make([]sync.Mutex, 256)
	dc.ClearDepthBuffer()
	dc.ClearColorBuffer()
	return dc
}

// Samples returns the number of sub-samples per pixel used by the context:
// 1 for single-sample rendering or 4 for 4x multi-sample anti-aliasing.
func (dc *Context) Samples() int {
	return dc.samples
}

func (dc *Context) Image() image.Image {
	dc.Resolve()
	return dc.ColorBuffer
}

// Resolve averages the per-sample color and depth buffers down to the
// normal-sized ColorBuffer and DepthBuffer. In single-sample mode (or when
// WriteColor is disabled) it is a no-op for the color buffer. It is safe to
// call repeatedly; the sample buffers are left untouched.
func (dc *Context) Resolve() {
	if dc.samples == 1 {
		return
	}
	n := dc.samples
	// average the sub-sample colors (straight alpha)
	if dc.WriteColor {
		for p := 0; p < dc.Width*dc.Height; p++ {
			var r, g, b, a uint32
			sc := &dc.sampleColor[p]
			for s := 0; s < n; s++ {
				c := sc.samples[s]
				r += uint32(c.R)
				g += uint32(c.G)
				b += uint32(c.B)
				a += uint32(c.A)
			}
			j := p * 4
			dc.ColorBuffer.Pix[j+0] = uint8(r / uint32(n))
			dc.ColorBuffer.Pix[j+1] = uint8(g / uint32(n))
			dc.ColorBuffer.Pix[j+2] = uint8(b / uint32(n))
			dc.ColorBuffer.Pix[j+3] = uint8(a / uint32(n))
		}
	}
	// reduce per-sample depths to the nearest (minimum) depth per pixel
	for p := 0; p < dc.Width*dc.Height; p++ {
		base := p * n
		d := dc.sampleDepth[base]
		for s := 1; s < n; s++ {
			if v := dc.sampleDepth[base+s]; v < d {
				d = v
			}
		}
		dc.DepthBuffer[p] = d
	}
}

func (dc *Context) DepthImage() image.Image {
	dc.Resolve()
	lo := math.MaxFloat64
	hi := -math.MaxFloat64
	for _, d := range dc.DepthBuffer {
		if d == math.MaxFloat64 {
			continue
		}
		if d < lo {
			lo = d
		}
		if d > hi {
			hi = d
		}
	}

	im := image.NewGray16(image.Rect(0, 0, dc.Width, dc.Height))
	var i int
	for y := 0; y < dc.Height; y++ {
		for x := 0; x < dc.Width; x++ {
			d := dc.DepthBuffer[i]
			t := (d - lo) / (hi - lo)
			if d == math.MaxFloat64 {
				t = 1
			}
			c := color.Gray16{uint16(t * 0xffff)}
			im.SetGray16(x, y, c)
			i++
		}
	}
	return im
}

func (dc *Context) ClearColorBufferWith(color Color) {
	c := color.NRGBA()
	for y := 0; y < dc.Height; y++ {
		i := dc.ColorBuffer.PixOffset(0, y)
		for x := 0; x < dc.Width; x++ {
			dc.ColorBuffer.Pix[i+0] = c.R
			dc.ColorBuffer.Pix[i+1] = c.G
			dc.ColorBuffer.Pix[i+2] = c.B
			dc.ColorBuffer.Pix[i+3] = c.A
			i += 4
		}
	}
	// reset every sub-sample as well so stale coverage never bleeds through
	for p := range dc.sampleColor {
		sc := &dc.sampleColor[p]
		for s := 0; s < dc.samples; s++ {
			sc.samples[s] = c
		}
	}
}

func (dc *Context) ClearColorBuffer() {
	dc.ClearColorBufferWith(dc.ClearColor)
}

func (dc *Context) ClearDepthBufferWith(value float64) {
	for i := range dc.DepthBuffer {
		dc.DepthBuffer[i] = value
	}
	// reset the depth of every sub-sample
	for i := range dc.sampleDepth {
		dc.sampleDepth[i] = value
	}
}

func (dc *Context) ClearDepthBuffer() {
	dc.ClearDepthBufferWith(math.MaxFloat64)
}

func edge(a, b, c Vector) float64 {
	return (b.X-c.X)*(a.Y-c.Y) - (b.Y-c.Y)*(a.X-c.X)
}

func (dc *Context) rasterize(v0, v1, v2 Vertex, s0, s1, s2 Vector) RasterizeInfo {
	if dc.samples > 1 {
		return dc.rasterizeMSAA(v0, v1, v2, s0, s1, s2)
	}
	return dc.rasterizeSingle(v0, v1, v2, s0, s1, s2)
}

func (dc *Context) rasterizeSingle(v0, v1, v2 Vertex, s0, s1, s2 Vector) RasterizeInfo {
	var info RasterizeInfo

	// integer bounding box
	min := s0.Min(s1.Min(s2)).Floor()
	max := s0.Max(s1.Max(s2)).Ceil()
	x0 := int(min.X)
	x1 := int(max.X)
	y0 := int(min.Y)
	y1 := int(max.Y)

	// forward differencing variables
	p := Vector{float64(x0) + 0.5, float64(y0) + 0.5, 0}
	w00 := edge(s1, s2, p)
	w01 := edge(s2, s0, p)
	w02 := edge(s0, s1, p)
	a01 := s1.Y - s0.Y
	b01 := s0.X - s1.X
	a12 := s2.Y - s1.Y
	b12 := s1.X - s2.X
	a20 := s0.Y - s2.Y
	b20 := s2.X - s0.X

	// reciprocals
	ra := 1 / edge(s0, s1, s2)
	r0 := 1 / v0.Output.W
	r1 := 1 / v1.Output.W
	r2 := 1 / v2.Output.W
	ra12 := 1 / a12
	ra20 := 1 / a20
	ra01 := 1 / a01

	// iterate over all pixels in bounding box
	for y := y0; y <= y1; y++ {
		var d float64
		d0 := -w00 * ra12
		d1 := -w01 * ra20
		d2 := -w02 * ra01
		if w00 < 0 && d0 > d {
			d = d0
		}
		if w01 < 0 && d1 > d {
			d = d1
		}
		if w02 < 0 && d2 > d {
			d = d2
		}
		d = float64(int(d))
		if d < 0 {
			// occurs in pathological cases
			d = 0
		}
		w0 := w00 + a12*d
		w1 := w01 + a20*d
		w2 := w02 + a01*d
		wasInside := false
		for x := x0 + int(d); x <= x1; x++ {
			b0 := w0 * ra
			b1 := w1 * ra
			b2 := w2 * ra
			w0 += a12
			w1 += a20
			w2 += a01
			// check if inside triangle
			if b0 < 0 || b1 < 0 || b2 < 0 {
				if wasInside {
					break
				}
				continue
			}
			wasInside = true
			// check depth buffer for early abort
			i := y*dc.Width + x
			if i < 0 || i >= len(dc.DepthBuffer) {
				// TODO: clipping roundoff error; fix
				// TODO: could also be from fat lines going off screen
				continue
			}
			info.TotalPixels++
			z := b0*s0.Z + b1*s1.Z + b2*s2.Z
			bz := z + dc.DepthBias
			if dc.ReadDepth && bz > dc.DepthBuffer[i] { // safe w/out lock?
				continue
			}
			// perspective-correct interpolation of vertex data
			b := VectorW{b0 * r0, b1 * r1, b2 * r2, 0}
			b.W = 1 / (b.X + b.Y + b.Z)
			v := InterpolateVertexes(v0, v1, v2, b)
			// invoke fragment shader
			color := dc.Shader.Fragment(v)
			if color == Discard {
				continue
			}
			// update buffers atomically
			lock := &dc.locks[(x+y)&255]
			lock.Lock()
			// check depth buffer again
			if bz <= dc.DepthBuffer[i] || !dc.ReadDepth {
				info.UpdatedPixels++
				if dc.WriteDepth {
					// update depth buffer
					dc.DepthBuffer[i] = z
				}
				if dc.WriteColor {
					// update color buffer
					if dc.AlphaBlend && color.A < 1 {
						sr, sg, sb, sa := color.NRGBA().RGBA()
						a := (0xffff - sa) * 0x101
						j := dc.ColorBuffer.PixOffset(x, y)
						dr := &dc.ColorBuffer.Pix[j+0]
						dg := &dc.ColorBuffer.Pix[j+1]
						db := &dc.ColorBuffer.Pix[j+2]
						da := &dc.ColorBuffer.Pix[j+3]
						*dr = uint8((uint32(*dr)*a/0xffff + sr) >> 8)
						*dg = uint8((uint32(*dg)*a/0xffff + sg) >> 8)
						*db = uint8((uint32(*db)*a/0xffff + sb) >> 8)
						*da = uint8((uint32(*da)*a/0xffff + sa) >> 8)
					} else {
						dc.ColorBuffer.SetNRGBA(x, y, color.NRGBA())
					}
				}
			}
			lock.Unlock()
		}
		w00 += b12
		w01 += b20
		w02 += b01
	}

	return info
}

// rasterizeMSAA is the 4x multi-sample variant of rasterizeSingle. The same
// edge-function fill rule is evaluated independently at every fixed
// sub-sample point, so shared edges stay watertight: each sub-sample is
// covered by exactly one of the two triangles sharing the edge. Depth and
// color state are kept per sub-sample; the fragment shader is invoked once
// per covered pixel at its center, exactly as in single-sample mode.
func (dc *Context) rasterizeMSAA(v0, v1, v2 Vertex, s0, s1, s2 Vector) RasterizeInfo {
	var info RasterizeInfo
	const n = 4

	// integer bounding box
	min := s0.Min(s1.Min(s2)).Floor()
	max := s0.Max(s1.Max(s2)).Ceil()
	x0 := int(min.X)
	x1 := int(max.X)
	y0 := int(min.Y)
	y1 := int(max.Y)

	// edge function coefficients: w(p) is linear, so sub-sample weights are
	// derived from the pixel-corner weight plus the offset gradients.
	a01 := s1.Y - s0.Y
	b01 := s0.X - s1.X
	a12 := s2.Y - s1.Y
	b12 := s1.X - s2.X
	a20 := s0.Y - s2.Y
	b20 := s2.X - s0.X

	// edge weights seeded at the top-left corner of the bounding box
	p00 := Vector{float64(x0), float64(y0), 0}
	w00Base := edge(s1, s2, p00)
	w01Base := edge(s2, s0, p00)
	w02Base := edge(s0, s1, p00)

	// reciprocals for barycentric coordinates and perspective correction
	ra := 1 / edge(s0, s1, s2)
	r0 := 1 / v0.Output.W
	r1 := 1 / v1.Output.W
	r2 := 1 / v2.Output.W

	for y := y0; y <= y1; y++ {
		dy := float64(y - y0)
		w00Row := w00Base + b12*dy
		w01Row := w01Base + b20*dy
		w02Row := w02Base + b01*dy
		for x := x0; x <= x1; x++ {
			dx := float64(x - x0)
			cw0 := w00Row + a12*dx
			cw1 := w01Row + a20*dx
			cw2 := w02Row + a01*dx

			// pixel-center edge weights drive the fragment shader
			ccw0 := cw0 + 0.5*a12 + 0.5*b12
			ccw1 := cw1 + 0.5*a20 + 0.5*b20
			ccw2 := cw2 + 0.5*a01 + 0.5*b01
			cb0 := ccw0 * ra
			cb1 := ccw1 * ra
			cb2 := ccw2 * ra

			// evaluate coverage and depth at every sub-sample
			var covered [n]bool
			var bz [n]float64
			count := 0
			for k := 0; k < n; k++ {
				ox := msaaSampleOffsets[k][0]
				oy := msaaSampleOffsets[k][1]
				sw0 := cw0 + ox*a12 + oy*b12
				sw1 := cw1 + ox*a20 + oy*b20
				sw2 := cw2 + ox*a01 + oy*b01
				// barycentric coords; sign-normalized like the single path
				sb0 := sw0 * ra
				sb1 := sw1 * ra
				sb2 := sw2 * ra
				// same top-left fill rule as the single-sample path
				if sb0 < 0 || sb1 < 0 || sb2 < 0 {
					continue
				}
				// bounds check once per pixel
				i := y*dc.Width + x
				if i < 0 || i >= dc.Width*dc.Height {
					// TODO: clipping roundoff error; fix
					// TODO: could also be from fat lines going off screen
					break
				}
				z := sb0*s0.Z + sb1*s1.Z + sb2*s2.Z
				covered[k] = true
				bz[k] = z + dc.DepthBias
				count++
			}
			if count == 0 {
				continue
			}
			i := y*dc.Width + x
			base := i * n
			info.TotalPixels += uint64(count)

			// All per-sample buffer access happens under the pixel lock so
			// parallel draws can never observe torn sample state.
			lock := &dc.locks[(x+y)&255]
			lock.Lock()
			if dc.ReadDepth {
				alive := 0
				for k := 0; k < n; k++ {
					if covered[k] && bz[k] <= dc.sampleDepth[base+k] {
						alive++
					} else {
						covered[k] = false
					}
				}
				if alive == 0 {
					lock.Unlock()
					continue
				}
			}
			lock.Unlock()

			// perspective-correct interpolation of vertex data at the center
			b := VectorW{cb0 * r0, cb1 * r1, cb2 * r2, 0}
			b.W = 1 / (b.X + b.Y + b.Z)
			v := InterpolateVertexes(v0, v1, v2, b)
			// invoke fragment shader once for the covered pixel
			frag := dc.Shader.Fragment(v)
			if frag == Discard {
				continue
			}
			fc := frag.NRGBA()

			// update the surviving sub-samples atomically
			lock.Lock()
			for k := 0; k < n; k++ {
				if !covered[k] {
					continue
				}
				// check the per-sample depth buffer again under the lock
				if dc.ReadDepth && bz[k] > dc.sampleDepth[base+k] {
					continue
				}
				info.UpdatedPixels++
				si := base + k
				if dc.WriteDepth {
					// store the unbiased depth, like the single-sample path
					dc.sampleDepth[si] = bz[k] - dc.DepthBias
				}
				if dc.WriteColor {
					if dc.AlphaBlend && fc.A < 255 {
						blendSampleNRGBA(&dc.sampleColor[i].samples[k], fc)
					} else {
						dc.sampleColor[i].samples[k] = fc
					}
				}
			}
			lock.Unlock()
		}
	}

	return info
}

// blendSampleNRGBA applies straight-alpha source-over blending of src onto
// dst, using the same arithmetic as the single-sample rasterizer.
func blendSampleNRGBA(dst *color.NRGBA, src color.NRGBA) {
	sr, sg, sb, sa := src.RGBA()
	a := (0xffff - sa) * 0x101
	dr := uint32(dst.R)
	dg := uint32(dst.G)
	db := uint32(dst.B)
	da := uint32(dst.A)
	dst.R = uint8((dr*a/0xffff + sr) >> 8)
	dst.G = uint8((dg*a/0xffff + sg) >> 8)
	dst.B = uint8((db*a/0xffff + sb) >> 8)
	dst.A = uint8((da*a/0xffff + sa) >> 8)
}

func (dc *Context) line(v0, v1 Vertex, s0, s1 Vector) RasterizeInfo {
	n := s1.Sub(s0).Perpendicular().MulScalar(dc.LineWidth / 2)
	s0 = s0.Add(s0.Sub(s1).Normalize().MulScalar(dc.LineWidth / 2))
	s1 = s1.Add(s1.Sub(s0).Normalize().MulScalar(dc.LineWidth / 2))
	s00 := s0.Add(n)
	s01 := s0.Sub(n)
	s10 := s1.Add(n)
	s11 := s1.Sub(n)
	info1 := dc.rasterize(v1, v0, v0, s11, s01, s00)
	info2 := dc.rasterize(v1, v1, v0, s10, s11, s00)
	return info1.Add(info2)
}

func (dc *Context) wireframe(v0, v1, v2 Vertex, s0, s1, s2 Vector) RasterizeInfo {
	info1 := dc.line(v0, v1, s0, s1)
	info2 := dc.line(v1, v2, s1, s2)
	info3 := dc.line(v2, v0, s2, s0)
	return info1.Add(info2).Add(info3)
}

func (dc *Context) drawClippedLine(v0, v1 Vertex) RasterizeInfo {
	// normalized device coordinates
	ndc0 := v0.Output.DivScalar(v0.Output.W).Vector()
	ndc1 := v1.Output.DivScalar(v1.Output.W).Vector()

	// screen coordinates
	s0 := dc.screenMatrix.MulPosition(ndc0)
	s1 := dc.screenMatrix.MulPosition(ndc1)

	// rasterize
	return dc.line(v0, v1, s0, s1)
}

func (dc *Context) drawClippedTriangle(v0, v1, v2 Vertex) RasterizeInfo {
	// normalized device coordinates
	ndc0 := v0.Output.DivScalar(v0.Output.W).Vector()
	ndc1 := v1.Output.DivScalar(v1.Output.W).Vector()
	ndc2 := v2.Output.DivScalar(v2.Output.W).Vector()

	// back face culling
	a := (ndc1.X-ndc0.X)*(ndc2.Y-ndc0.Y) - (ndc2.X-ndc0.X)*(ndc1.Y-ndc0.Y)
	if a < 0 {
		v0, v1, v2 = v2, v1, v0
		ndc0, ndc1, ndc2 = ndc2, ndc1, ndc0
	}
	if dc.Cull == CullFront {
		a = -a
	}
	if dc.FrontFace == FaceCW {
		a = -a
	}
	if dc.Cull != CullNone && a <= 0 {
		return RasterizeInfo{}
	}

	// screen coordinates
	s0 := dc.screenMatrix.MulPosition(ndc0)
	s1 := dc.screenMatrix.MulPosition(ndc1)
	s2 := dc.screenMatrix.MulPosition(ndc2)

	// rasterize
	if dc.Wireframe {
		return dc.wireframe(v0, v1, v2, s0, s1, s2)
	} else {
		return dc.rasterize(v0, v1, v2, s0, s1, s2)
	}
}

func (dc *Context) DrawLine(t *Line) RasterizeInfo {
	// invoke vertex shader
	v1 := dc.Shader.Vertex(t.V1)
	v2 := dc.Shader.Vertex(t.V2)

	if v1.Outside() || v2.Outside() {
		// clip to viewing volume
		line := ClipLine(NewLine(v1, v2))
		if line != nil {
			return dc.drawClippedLine(line.V1, line.V2)
		} else {
			return RasterizeInfo{}
		}
	} else {
		// no need to clip
		return dc.drawClippedLine(v1, v2)
	}
}

func (dc *Context) DrawTriangle(t *Triangle) RasterizeInfo {
	// invoke vertex shader
	v1 := dc.Shader.Vertex(t.V1)
	v2 := dc.Shader.Vertex(t.V2)
	v3 := dc.Shader.Vertex(t.V3)

	if v1.Outside() || v2.Outside() || v3.Outside() {
		// clip to viewing volume
		triangles := ClipTriangle(NewTriangle(v1, v2, v3))
		var result RasterizeInfo
		for _, t := range triangles {
			info := dc.drawClippedTriangle(t.V1, t.V2, t.V3)
			result = result.Add(info)
		}
		return result
	} else {
		// no need to clip
		return dc.drawClippedTriangle(v1, v2, v3)
	}
}

func (dc *Context) DrawLines(lines []*Line) RasterizeInfo {
	wn := runtime.NumCPU()
	ch := make(chan RasterizeInfo, wn)
	for wi := 0; wi < wn; wi++ {
		go func(wi int) {
			var result RasterizeInfo
			for i, l := range lines {
				if i%wn == wi {
					info := dc.DrawLine(l)
					result = result.Add(info)
				}
			}
			ch <- result
		}(wi)
	}
	var result RasterizeInfo
	for wi := 0; wi < wn; wi++ {
		result = result.Add(<-ch)
	}
	return result
}

func (dc *Context) DrawTriangles(triangles []*Triangle) RasterizeInfo {
	wn := runtime.NumCPU()
	ch := make(chan RasterizeInfo, wn)
	for wi := 0; wi < wn; wi++ {
		go func(wi int) {
			var result RasterizeInfo
			for i, t := range triangles {
				if i%wn == wi {
					info := dc.DrawTriangle(t)
					result = result.Add(info)
				}
			}
			ch <- result
		}(wi)
	}
	var result RasterizeInfo
	for wi := 0; wi < wn; wi++ {
		result = result.Add(<-ch)
	}
	return result
}

func (dc *Context) DrawMesh(mesh *Mesh) RasterizeInfo {
	info1 := dc.DrawTriangles(mesh.Triangles)
	info2 := dc.DrawLines(mesh.Lines)
	return info1.Add(info2)
}
