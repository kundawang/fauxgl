package fauxgl

import (
	"image"
	"math"
	"runtime"
	"sync"
	"testing"
)

// pixelAt returns the resolved NRGBA color of a pixel, resolving the
// multi-sample buffers first when the context uses 4x MSAA.
func pixelAt(dc *Context, x, y int) (r, g, b, a uint8) {
	dc.Resolve()
	j := dc.ColorBuffer.PixOffset(x, y)
	p := dc.ColorBuffer.Pix[j : j+4 : j+4]
	return p[0], p[1], p[2], p[3]
}

// halfCoveredTriangle rasterizes a white triangle whose vertical straight
// edge sits just to the right of screen column x=8, so pixel (8, y) is
// covered on exactly its two right-hand sub-samples (half coverage) while
// pixels x <= 7 are fully covered and pixels x >= 9 are not covered at all.
// z is the constant screen-space depth of the triangle.
func halfCoveredTriangle(dc *Context, z float64) RasterizeInfo {
	const edge = 8.5 + 1e-9 // avoid edge samples landing exactly on the rule
	v := Vertex{Output: VectorW{0, 0, z, 1}}
	s0 := Vector{edge, 2, z}
	s1 := Vector{edge, 13, z}
	s2 := Vector{0, 13, z}
	return dc.rasterize(v, v, v, s0, s1, s2)
}

func whiteContext(w, h, samples int) *Context {
	dc := NewContextWithSamples(w, h, samples)
	dc.ClearColorBufferWith(Black)
	dc.Shader = NewSolidColorShader(Identity(), White)
	dc.Cull = CullNone
	return dc
}

// TestMSAAHalfCoverage is the fixed reference scene: black background with a
// white straight edge covering exactly half of a pixel. With 4x MSAA the
// resolved pixel must be about half brightness; single-sample mode must keep
// its old hard-edged behavior with no intermediate gray.
func TestMSAAHalfCoverage(t *testing.T) {
	msaa := whiteContext(16, 16, 4)
	halfCoveredTriangle(msaa, 0.5)
	msaa.Resolve()

	r, g, b, _ := pixelAt(msaa, 8, 8)
	// two of four samples are white: average must land near 128
	if r < 120 || r > 136 || r != g || g != b {
		t.Fatalf("half-covered pixel = (%d,%d,%d), want ~128 gray", r, g, b)
	}
	// fully covered interior stays white, uncovered area stays black
	if r, g, b, _ := pixelAt(msaa, 4, 8); r != 255 || g != 255 || b != 255 {
		t.Fatalf("interior pixel = (%d,%d,%d), want white", r, g, b)
	}
	if r, g, b, _ := pixelAt(msaa, 12, 8); r != 0 || g != 0 || b != 0 {
		t.Fatalf("uncovered pixel = (%d,%d,%d), want black", r, g, b)
	}
	// straight edge must produce a smooth gradient of intermediate values,
	// not just the two binary levels of point sampling
	grays := map[uint8]bool{}
	for y := 0; y < 16; y++ {
		r, _, _, _ := pixelAt(msaa, 8, y)
		if r != 0 && r != 255 {
			grays[r] = true
		}
	}
	if len(grays) == 0 {
		t.Fatal("MSAA produced no intermediate edge pixels")
	}

	// single-sample output keeps the old behavior: no gray anywhere
	single := whiteContext(16, 16, 1)
	halfCoveredTriangle(single, 0.5)
	single.Resolve()
	for y := 0; y < 16; y++ {
		for x := 0; x < 16; x++ {
			r, g, b, _ := pixelAt(single, x, y)
			if r != g || g != b || (r != 0 && r != 255) {
				t.Fatalf("single-sample pixel (%d,%d) = (%d,%d,%d), want pure black or white", x, y, r, g, b)
			}
		}
	}
}

// TestMSAASampleCoverage inspects the raw per-sample state of the fixed
// half-coverage scene before resolution.
func TestMSAASampleCoverage(t *testing.T) {
	dc := whiteContext(16, 16, 4)
	halfCoveredTriangle(dc, 0.5)

	p := 8 + 8*dc.Width
	var white, black int
	for k := 0; k < 4; k++ {
		c := dc.sampleColor[p].samples[k]
		if c.R == 255 {
			white++
		} else if c.R == 0 {
			black++
		} else {
			t.Fatalf("sample %d = %v, want pure black or white", k, c)
		}
	}
	if white != 2 || black != 2 {
		t.Fatalf("pixel (8,8) coverage = %d white / %d black, want 2/2", white, black)
	}
}

// TestMSAAOcclusion compares per-sample occlusion of two overlapping
// triangles. Each triangle owns two of the four sub-samples at the edge
// pixel; the deeper triangle must never overwrite the nearer one, and the
// result must be independent of draw order.
func TestMSAAOcclusion(t *testing.T) {
	draw := func(nearFirst bool) *Context {
		dc := whiteContext(16, 16, 4)
		// near triangle covers the left half (samples at x offset 0.25)
		near := func() {
			v := Vertex{Output: VectorW{0, 0, 0.2, 1}}
			dc.rasterize(v, v, v,
				Vector{8.5 - 1e-9, 2, 0.2},
				Vector{8.5 - 1e-9, 13, 0.2},
				Vector{0, 13, 0.2})
		}
		// far triangle covers the right half (samples at x offset 0.75)
		far := func() {
			v := Vertex{Output: VectorW{0, 0, 0.8, 1}}
			dc.rasterize(v, v, v,
				Vector{8.5 + 1e-9, 2, 0.8},
				Vector{8.5 + 1e-9, 13, 0.8},
				Vector{15, 13, 0.8})
		}
		if nearFirst {
			near()
			far()
		} else {
			far()
			near()
		}
		return dc
	}

	for _, nearFirst := range []bool{true, false} {
		dc := draw(nearFirst)
		p := 8 + 8*dc.Width
		base := p * 4
		// sample ordering matches msaaSampleOffsets: indices 0,2 are at
		// x=0.25 (near), 1,3 at x=0.75 (far)
		for _, k := range []int{0, 2} {
			if dc.sampleDepth[base+k] != 0.2 {
				t.Fatalf("nearFirst=%v sample %d depth = %v, want 0.2", nearFirst, k, dc.sampleDepth[base+k])
			}
		}
		for _, k := range []int{1, 3} {
			if dc.sampleDepth[base+k] != 0.8 {
				t.Fatalf("nearFirst=%v sample %d depth = %v, want 0.8", nearFirst, k, dc.sampleDepth[base+k])
			}
		}
		r, _, _, _ := pixelAt(dc, 8, 8)
		if r != 255 {
			t.Fatalf("nearFirst=%v edge pixel r=%d, want fully white", nearFirst, r)
		}
	}

	// a third, deeper triangle covering the whole edge pixel must be
	// rejected at every sample that already has a nearer fragment
	dc := draw(true)
	v := Vertex{Output: VectorW{0, 0, 0.9, 1}}
	dc.rasterize(v, v, v,
		Vector{0, 2, 0.9}, Vector{15, 2, 0.9}, Vector{15, 13, 0.9})
	base := (8 + 8*dc.Width) * 4
	for k := 0; k < 4; k++ {
		if dc.sampleDepth[base+k] >= 0.9 {
			t.Fatalf("far triangle overwrote sample %d (depth %v)", k, dc.sampleDepth[base+k])
		}
	}
}

// TestMSAASharedEdge verifies that two triangles sharing an edge neither
// leave an uncovered sub-sample (seam) nor leave a sample at the clear
// depth along the join: every sub-sample on either side has a fragment.
func TestMSAASharedEdge(t *testing.T) {
	dc := whiteContext(16, 16, 4)
	v := Vertex{Output: VectorW{0, 0, 0.3, 1}}
	// left and right rectangles meet exactly at screen x = 8.5
	dc.rasterize(v, v, v,
		Vector{0, 2, 0.3}, Vector{8.5, 2, 0.3}, Vector{8.5, 13, 0.3})
	dc.rasterize(v, v, v,
		Vector{0, 2, 0.3}, Vector{8.5, 13, 0.3}, Vector{0, 13, 0.3})
	dc.rasterize(v, v, v,
		Vector{8.5, 2, 0.3}, Vector{15, 2, 0.3}, Vector{15, 13, 0.3})
	dc.rasterize(v, v, v,
		Vector{8.5, 2, 0.3}, Vector{15, 13, 0.3}, Vector{8.5, 13, 0.3})
	for y := 2; y < 13; y++ {
		p := 8 + y*dc.Width
		for k := 0; k < 4; k++ {
			if dc.sampleDepth[p*4+k] == math.MaxFloat64 {
				t.Fatalf("seam at pixel (8,%d) sample %d", y, k)
			}
			if c := dc.sampleColor[p].samples[k]; c.R != 255 {
				t.Fatalf("pixel (8,%d) sample %d = %v, want white", y, k, c)
			}
		}
		if r, _, _, _ := pixelAt(dc, 8, y); r != 255 {
			t.Fatalf("shared-edge pixel (8,%d) r=%d, want white", y, r)
		}
	}
}

// TestMSAATransparentBlend checks source-over alpha blending per sample:
// two 50%-transparent white triangles overlap on the left half samples.
func TestMSAATransparentBlend(t *testing.T) {
	dc := NewContextWithSamples(16, 16, 4)
	dc.ClearColorBufferWith(Black)
	dc.Shader = NewSolidColorShader(Identity(), Color{1, 1, 1, 0.5})
	dc.Cull = CullNone
	half := func() {
		v := Vertex{Output: VectorW{0, 0, 0.5, 1}}
		dc.rasterize(v, v, v,
			Vector{8.5 + 1e-9, 2, 0.5},
			Vector{8.5 + 1e-9, 13, 0.5},
			Vector{0, 13, 0.5})
	}
	half()
	half()
	dc.Resolve()
	// edge pixel: left samples blended twice (1-(1-0.5)^2 = 0.75 ~ 191),
	// right samples stay black -> average ~95
	r, _, _, _ := pixelAt(dc, 8, 8)
	if r < 90 || r > 100 {
		t.Fatalf("blended edge pixel r=%d, want ~95", r)
	}
	// fully interior pixel: every sample blended twice -> ~191
	if r, _, _, _ := pixelAt(dc, 4, 8); r < 185 || r > 200 {
		t.Fatalf("blended interior pixel r=%d, want ~191", r)
	}
}

// TestMSAADepthFlags verifies ReadDepth/WriteDepth are honored at the
// sample level.
func TestMSAADepthFlags(t *testing.T) {
	// WriteDepth=false: a later deeper fragment is not rejected
	dc := whiteContext(8, 8, 4)
	dc.WriteDepth = false
	v1 := Vertex{Output: VectorW{0, 0, 0.2, 1}}
	dc.rasterize(v1, v1, v1, Vector{0, 0, 0.2}, Vector{7, 7, 0.2}, Vector{7, 0, 0.2})
	v2 := Vertex{Output: VectorW{0, 0, 0.8, 1}}
	dc.rasterize(v2, v2, v2, Vector{0, 0, 0.8}, Vector{7, 7, 0.8}, Vector{7, 0, 0.8})
	for i := range dc.sampleDepth {
		if dc.sampleDepth[i] != math.MaxFloat64 {
			t.Fatal("depth buffer was written with WriteDepth=false")
		}
	}

	// ReadDepth=false: deeper fragment still overwrites the color
	dc = whiteContext(8, 8, 4)
	dc.ReadDepth = false
	dc.rasterize(v1, v1, v1, Vector{0, 0, 0.2}, Vector{7, 7, 0.2}, Vector{7, 0, 0.2})
	dc.Shader = NewSolidColorShader(Identity(), Color{1, 0, 0, 1})
	dc.rasterize(v2, v2, v2, Vector{0, 0, 0.8}, Vector{7, 7, 0.8}, Vector{7, 0, 0.8})
	dc.Resolve()
	// (5,2) is fully inside the triangle, away from the y=x diagonal
	if r, g, _, _ := pixelAt(dc, 5, 2); r != 255 || g != 0 {
		t.Fatalf("ReadDepth=false did not allow overwrite: r=%d g=%d", r, g)
	}
}

// TestMSAAClear resets every sub-sample, so a second frame starts clean.
func TestMSAAClear(t *testing.T) {
	dc := whiteContext(16, 16, 4)
	halfCoveredTriangle(dc, 0.5)
	dc.ClearColorBufferWith(Black)
	dc.ClearDepthBuffer()
	p := 8 + 8*dc.Width
	want := Black.NRGBA()
	for k := 0; k < 4; k++ {
		if c := dc.sampleColor[p].samples[k]; c != want {
			t.Fatalf("sample %d color = %v after clear, want %v", k, c, want)
		}
		if dc.sampleDepth[p*4+k] != math.MaxFloat64 {
			t.Fatalf("sample %d depth = %v after clear", k, dc.sampleDepth[p*4+k])
		}
	}
	dc.Resolve()
	if r, g, b, _ := pixelAt(dc, 8, 8); r != 0 || g != 0 || b != 0 {
		t.Fatalf("resolved pixel after clear = (%d,%d,%d), want black", r, g, b)
	}
}

// TestMSAAClipping draws a triangle that extends past the viewing volume;
// the clipped pieces must rasterize into the sample buffers consistently.
func TestMSAAClipping(t *testing.T) {
	dc := NewContextWithSamples(16, 16, 4)
	dc.ClearColorBufferWith(Black)
	dc.Shader = NewSolidColorShader(Identity(), White)
	dc.Cull = CullNone
	// identity-ish transform: positions are used directly as clip-space
	// output (x,y in [-1,1]); the triangle sticks out past x=1 and z=1.
	tri := NewTriangleForPoints(
		Vector{-1.5, -1.5, 0}, Vector{1.5, -1.5, 0}, Vector{-1.5, 1.5, 2})
	dc.DrawTriangle(tri)
	dc.Resolve()
	covered := 0
	for y := 0; y < 16; y++ {
		for x := 0; x < 16; x++ {
			r, _, _, _ := pixelAt(dc, x, y)
			if r != 0 {
				covered++
			}
		}
	}
	if covered == 0 {
		t.Fatal("clipped triangle produced no pixels")
	}
	// nothing should have run past the framebuffer bounds
	if len(dc.sampleColor) != 16*16 || len(dc.sampleDepth) != 16*16*4 {
		t.Fatal("sample buffer bounds violated")
	}
}

// TestMSAALine exercises the line path, which is built on the same
// triangle rasterizer, under 4x MSAA.
func TestMSAALine(t *testing.T) {
	dc := whiteContext(16, 16, 4)
	v1 := Vertex{Output: VectorW{0, 0, 0.5, 1}}
	v2 := Vertex{Output: VectorW{0, 0, 0.5, 1}}
	dc.line(v1, v2, Vector{2, 2, 0.5}, Vector{13, 13, 0.5})
	dc.Resolve()
	touched := 0
	gray := 0
	for y := 0; y < 16; y++ {
		for x := 0; x < 16; x++ {
			r, _, _, _ := pixelAt(dc, x, y)
			if r != 0 {
				touched++
				if r != 255 {
					gray++
				}
			}
		}
	}
	if touched == 0 {
		t.Fatal("line produced no pixels")
	}
	if gray == 0 {
		t.Fatal("MSAA line has no anti-aliased edge pixels")
	}
}

// TestMSAAParallel hammers the sample buffers from many goroutines at once;
// run with -race to validate the per-pixel locking.
func TestMSAAParallel(t *testing.T) {
	dc := whiteContext(32, 32, 4)
	tris := make([]*Triangle, 64)
	for i := range tris {
		z := float64(i%8) * 0.1
		tris[i] = NewTriangleForPoints(
			Vector{-2 + float64(i)*0.05, -2, z},
			Vector{2, -2, z},
			Vector{0, 2, z})
	}
	var wg sync.WaitGroup
	for w := 0; w < runtime.NumCPU()*2; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			dc.DrawTriangles(tris)
		}()
	}
	wg.Wait()
	dc.Resolve()
	if dc.ColorBuffer.Bounds() != image.Rect(0, 0, 32, 32) {
		t.Fatal("resolved image has wrong bounds")
	}
}

// TestMSAASampleConstructor rejects unsupported sample counts and reports
// the configured count.
func TestMSAASampleConstructor(t *testing.T) {
	if NewContext(8, 8).Samples() != 1 {
		t.Fatal("NewContext must default to single sampling")
	}
	if NewContextWithSamples(8, 8, 4).Samples() != 4 {
		t.Fatal("Samples() = 4 expected")
	}
	defer func() {
		if recover() == nil {
			t.Fatal("expected panic for unsupported sample count")
		}
	}()
	NewContextWithSamples(8, 8, 2)
}
