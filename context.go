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

// NoID is the primitive ID used by drawing calls that do not specify one. It
// is the value the ID buffer is cleared to and what Pick returns for geometry
// drawn without an explicit ID; use the separate hit result to tell such a
// pixel apart from an empty one.
const NoID = 0

type RasterizeInfo struct {
	TotalPixels   uint64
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
	// IDBuffer names the primitive that is visible at each pixel. It is
	// cleared to NoID and updated by the same depth test and fragment shader
	// that decide what the color and depth buffers show. Use Pick to query it.
	IDBuffer     []int
	ClearColor   Color
	Shader       Shader
	ReadDepth    bool
	WriteDepth   bool
	WriteColor   bool
	AlphaBlend   bool
	Wireframe    bool
	FrontFace    Face
	Cull         Cull
	LineWidth    float64
	DepthBias    float64
	screenMatrix Matrix
	locks        []sync.Mutex
	// idHit records whether any fragment owns the pixel, independent of the
	// ID value. It keeps hit detection correct even for geometry that was
	// drawn without an ID, and independent of the value the depth buffer was
	// cleared to.
	idHit []bool
}

func NewContext(width, height int) *Context {
	dc := &Context{}
	dc.Width = width
	dc.Height = height
	dc.ColorBuffer = image.NewNRGBA(image.Rect(0, 0, width, height))
	dc.DepthBuffer = make([]float64, width*height)
	dc.IDBuffer = make([]int, width*height)
	dc.idHit = make([]bool, width*height)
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
	return dc
}

func (dc *Context) Image() image.Image {
	return dc.ColorBuffer
}

func (dc *Context) DepthImage() image.Image {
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
	// A color clear starts a new frame, so stale primitive IDs must not
	// survive it.
	dc.ClearIDBuffer()
}

func (dc *Context) ClearColorBuffer() {
	dc.ClearColorBufferWith(dc.ClearColor)
}

func (dc *Context) ClearDepthBufferWith(value float64) {
	for i := range dc.DepthBuffer {
		dc.DepthBuffer[i] = value
	}
	// The ID buffer mirrors visibility. Clearing depth clears visibility,
	// so the visible primitive IDs are cleared with it.
	dc.ClearIDBuffer()
}

func (dc *Context) ClearDepthBuffer() {
	dc.ClearDepthBufferWith(math.MaxFloat64)
}

// ClearIDBufferWith resets every pixel's primitive ID to id and marks every
// pixel as not hit.
func (dc *Context) ClearIDBufferWith(id int) {
	for i := range dc.IDBuffer {
		dc.IDBuffer[i] = id
	}
	for i := range dc.idHit {
		dc.idHit[i] = false
	}
}

// ClearIDBuffer resets every pixel's primitive ID to NoID.
func (dc *Context) ClearIDBuffer() {
	dc.ClearIDBufferWith(NoID)
}

// Pick returns the primitive ID and the depth of the primitive that is visible
// at pixel (x, y), along with whether any geometry is visible there.
//
// The returned depth is the value stored in DepthBuffer for that pixel, i.e.
// the same value that won the depth test. An in-canvas pixel where no geometry
// is visible returns hit == false with the depth the buffer currently holds; a
// pixel outside the canvas returns hit == false, id == NoID and
// depth == math.MaxFloat64 without panicking.
//
// hit is true whenever a fragment owns the pixel, even if it was drawn without
// an explicit ID; in that case id is NoID and can be told apart from an empty
// pixel only by hit. A fragment the shader Discarded, one that failed the depth
// test, or one drawn with WriteDepth disabled never makes a pixel hit: the ID
// follows ownership of the depth buffer.
func (dc *Context) Pick(x, y int) (id int, depth float64, hit bool) {
	if x < 0 || x >= dc.Width || y < 0 || y >= dc.Height {
		return NoID, math.MaxFloat64, false
	}
	i := y*dc.Width + x
	if i < 0 || i >= len(dc.DepthBuffer) || i >= len(dc.IDBuffer) ||
		i >= len(dc.idHit) || !dc.idHit[i] {
		return NoID, dc.bufferDepth(i), false
	}
	return dc.IDBuffer[i], dc.DepthBuffer[i], true
}

func (dc *Context) bufferDepth(i int) float64 {
	if i >= 0 && i < len(dc.DepthBuffer) {
		return dc.DepthBuffer[i]
	}
	return math.MaxFloat64
}

func edge(a, b, c Vector) float64 {
	return (b.X-c.X)*(a.Y-c.Y) - (b.Y-c.Y)*(a.X-c.X)
}

func (dc *Context) rasterize(v0, v1, v2 Vertex, s0, s1, s2 Vector, id int) RasterizeInfo {
	var info RasterizeInfo

	// integer bounding box
	min := s0.Min(s1.Min(s2)).Floor()
	max := s0.Max(s1.Max(s2)).Ceil()
	x0 := int(min.X)
	x1 := int(max.X)
	y0 := int(min.Y)
	y1 := int(max.Y)

	// clamp the bounding box to the canvas. Rounding in the clipper can push
	// samples a pixel or two outside; those samples must not be wrapped onto
	// another row by the index math below.
	if x0 < 0 {
		x0 = 0
	}
	if y0 < 0 {
		y0 = 0
	}
	if x1 >= dc.Width {
		x1 = dc.Width - 1
	}
	if y1 >= dc.Height {
		y1 = dc.Height - 1
	}
	if x0 > x1 || y0 > y1 {
		return info
	}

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
			if x < 0 || x >= dc.Width || y < 0 || y >= dc.Height {
				// the clipper's roundoff can put samples just outside the
				// canvas; never let them wrap onto another row
				continue
			}
			i := y*dc.Width + x
			if i < 0 || i >= len(dc.DepthBuffer) {
				// TODO: clipping roundoff error; fix
				// TODO: could also be from fat lines going off screen
				continue
			}
			info.TotalPixels++
			z := b0*s0.Z + b1*s1.Z + b2*s2.Z
			bz := z + dc.DepthBias
			// early depth test under the pixel lock; another worker may be
			// writing this depth value concurrently
			lock := &dc.locks[(x+y)&255]
			if dc.ReadDepth {
				lock.Lock()
				depth := dc.DepthBuffer[i]
				lock.Unlock()
				if bz > depth {
					continue
				}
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
			lock.Lock()
			// check depth buffer again
			if bz <= dc.DepthBuffer[i] || !dc.ReadDepth {
				info.UpdatedPixels++
				if dc.WriteDepth {
					// update depth buffer
					dc.DepthBuffer[i] = z
				}
				// The ID buffer mirrors the depth buffer: it names the
				// primitive that owns the depth value at this pixel. It is
				// updated under the same lock and only for fragments that
				// passed the depth test, were not discarded, and actually
				// write depth. So the ID follows exactly the occlusion the
				// depth test resolves, and clearing depth clears IDs with it.
				if dc.WriteDepth && i < len(dc.IDBuffer) {
					dc.IDBuffer[i] = id
					if i < len(dc.idHit) {
						dc.idHit[i] = true
					}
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

func (dc *Context) line(v0, v1 Vertex, s0, s1 Vector, id int) RasterizeInfo {
	n := s1.Sub(s0).Perpendicular().MulScalar(dc.LineWidth / 2)
	s0 = s0.Add(s0.Sub(s1).Normalize().MulScalar(dc.LineWidth / 2))
	s1 = s1.Add(s1.Sub(s0).Normalize().MulScalar(dc.LineWidth / 2))
	s00 := s0.Add(n)
	s01 := s0.Sub(n)
	s10 := s1.Add(n)
	s11 := s1.Sub(n)
	info1 := dc.rasterize(v1, v0, v0, s11, s01, s00, id)
	info2 := dc.rasterize(v1, v1, v0, s10, s11, s00, id)
	return info1.Add(info2)
}

func (dc *Context) wireframe(v0, v1, v2 Vertex, s0, s1, s2 Vector, id int) RasterizeInfo {
	info1 := dc.line(v0, v1, s0, s1, id)
	info2 := dc.line(v1, v2, s1, s2, id)
	info3 := dc.line(v2, v0, s2, s0, id)
	return info1.Add(info2).Add(info3)
}

func (dc *Context) drawClippedLine(v0, v1 Vertex, id int) RasterizeInfo {
	// normalized device coordinates
	ndc0 := v0.Output.DivScalar(v0.Output.W).Vector()
	ndc1 := v1.Output.DivScalar(v1.Output.W).Vector()

	// screen coordinates
	s0 := dc.screenMatrix.MulPosition(ndc0)
	s1 := dc.screenMatrix.MulPosition(ndc1)

	// rasterize
	return dc.line(v0, v1, s0, s1, id)
}

func (dc *Context) drawClippedTriangle(v0, v1, v2 Vertex, id int) RasterizeInfo {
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
		return dc.wireframe(v0, v1, v2, s0, s1, s2, id)
	} else {
		return dc.rasterize(v0, v1, v2, s0, s1, s2, id)
	}
}

// DrawLine draws a line using the line's own ID.
func (dc *Context) DrawLine(t *Line) RasterizeInfo {
	return dc.DrawLineWithID(t, t.ID)
}

// DrawLineWithID draws a line and records id as the primitive ID of every
// pixel the line wins after the depth test.
func (dc *Context) DrawLineWithID(t *Line, id int) RasterizeInfo {
	// invoke vertex shader
	v1 := dc.Shader.Vertex(t.V1)
	v2 := dc.Shader.Vertex(t.V2)

	if v1.Outside() || v2.Outside() {
		// clip to viewing volume
		line := ClipLine(NewLine(v1, v2))
		if line != nil {
			return dc.drawClippedLine(line.V1, line.V2, id)
		} else {
			return RasterizeInfo{}
		}
	} else {
		// no need to clip
		return dc.drawClippedLine(v1, v2, id)
	}
}

// DrawTriangle draws a triangle using the triangle's own ID.
func (dc *Context) DrawTriangle(t *Triangle) RasterizeInfo {
	return dc.DrawTriangleWithID(t, t.ID)
}

// DrawTriangleWithID draws a triangle and records id as the primitive ID of
// every pixel it wins after the depth test.
func (dc *Context) DrawTriangleWithID(t *Triangle, id int) RasterizeInfo {
	// invoke vertex shader
	v1 := dc.Shader.Vertex(t.V1)
	v2 := dc.Shader.Vertex(t.V2)
	v3 := dc.Shader.Vertex(t.V3)

	if v1.Outside() || v2.Outside() || v3.Outside() {
		// clip to viewing volume. Every triangle produced by the clipper keeps
		// the original primitive ID.
		triangles := ClipTriangle(NewTriangle(v1, v2, v3))
		var result RasterizeInfo
		for _, t := range triangles {
			info := dc.drawClippedTriangle(t.V1, t.V2, t.V3, id)
			result = result.Add(info)
		}
		return result
	} else {
		// no need to clip
		return dc.drawClippedTriangle(v1, v2, v3, id)
	}
}

// DrawLines draws every line using each line's own ID.
func (dc *Context) DrawLines(lines []*Line) RasterizeInfo {
	return dc.drawLines(lines, NoID, false)
}

// DrawLinesWithID draws every line with the same primitive ID.
func (dc *Context) DrawLinesWithID(lines []*Line, id int) RasterizeInfo {
	return dc.drawLines(lines, id, true)
}

func (dc *Context) drawLines(lines []*Line, id int, override bool) RasterizeInfo {
	wn := runtime.NumCPU()
	ch := make(chan RasterizeInfo, wn)
	for wi := 0; wi < wn; wi++ {
		go func(wi int) {
			var result RasterizeInfo
			for i, l := range lines {
				if i%wn == wi {
					primitiveID := l.ID
					if override {
						primitiveID = id
					}
					info := dc.DrawLineWithID(l, primitiveID)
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

// DrawTriangles draws every triangle using each triangle's own ID.
func (dc *Context) DrawTriangles(triangles []*Triangle) RasterizeInfo {
	return dc.drawTriangles(triangles, 0, false)
}

// DrawTrianglesWithID draws every triangle with the same primitive ID.
func (dc *Context) DrawTrianglesWithID(triangles []*Triangle, id int) RasterizeInfo {
	return dc.drawTriangles(triangles, id, true)
}

func (dc *Context) drawTriangles(triangles []*Triangle, id int, override bool) RasterizeInfo {
	wn := runtime.NumCPU()
	ch := make(chan RasterizeInfo, wn)
	for wi := 0; wi < wn; wi++ {
		go func(wi int) {
			var result RasterizeInfo
			for i, t := range triangles {
				if i%wn == wi {
					primitiveID := t.ID
					if override {
						primitiveID = id
					}
					info := dc.DrawTriangleWithID(t, primitiveID)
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

// DrawMesh draws the mesh. If the mesh has an explicit ID it applies to every
// primitive; otherwise each triangle and line keeps its own ID.
func (dc *Context) DrawMesh(mesh *Mesh) RasterizeInfo {
	var info1, info2 RasterizeInfo
	if mesh.ID != NoID {
		info1 = dc.DrawTrianglesWithID(mesh.Triangles, mesh.ID)
		info2 = dc.DrawLinesWithID(mesh.Lines, mesh.ID)
	} else {
		info1 = dc.DrawTriangles(mesh.Triangles)
		info2 = dc.DrawLines(mesh.Lines)
	}
	return info1.Add(info2)
}

// DrawMeshWithID draws the mesh's triangles and lines with the same primitive
// ID, ignoring any IDs stored on the mesh or its primitives.
func (dc *Context) DrawMeshWithID(mesh *Mesh, id int) RasterizeInfo {
	info1 := dc.DrawTrianglesWithID(mesh.Triangles, id)
	info2 := dc.DrawLinesWithID(mesh.Lines, id)
	return info1.Add(info2)
}
