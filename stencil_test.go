package fauxgl

import (
	"image/color"
	"testing"
)

// ndcQuad returns two triangles covering the given rectangle in
// normalized device coordinates.
func ndcQuad(x0, y0, x1, y1 float64) []*Triangle {
	v := func(x, y float64) Vertex {
		return Vertex{Position: Vector{x, y, 0}}
	}
	return []*Triangle{
		NewTriangle(v(x0, y0), v(x1, y0), v(x1, y1)),
		NewTriangle(v(x0, y0), v(x1, y1), v(x0, y1)),
	}
}

func TestStencilMask(t *testing.T) {
	const w, h = 4, 4
	dc := NewContext(w, h)
	dc.ClearColor = Black
	dc.ClearColorBuffer()

	// pass 1: mark the left half of the canvas with stencil value 1,
	// without touching the color or depth buffers
	dc.Shader = NewSolidColorShader(Identity(), White)
	dc.WriteColor = false
	dc.WriteDepth = false
	dc.StencilTest = true
	dc.StencilFunc = StencilAlways
	dc.StencilRef = 1
	dc.StencilPassOp = StencilReplace
	dc.DrawTriangles(ndcQuad(-1, -1, 0, 1))

	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			want := uint8(0)
			if x < w/2 {
				want = 1
			}
			if got := dc.StencilBuffer[y*w+x]; got != want {
				t.Fatalf("stencil at (%d, %d): got %d, want %d", x, y, got, want)
			}
		}
	}

	// pass 2: draw a fullscreen red quad, keeping only fragments
	// where the stencil value is 1
	dc.WriteColor = true
	dc.Shader = NewSolidColorShader(Identity(), Color{1, 0, 0, 1})
	dc.StencilFunc = StencilEqual
	dc.StencilPassOp = StencilKeep
	dc.StencilFailOp = StencilKeep
	dc.DrawTriangles(ndcQuad(-1, -1, 1, 1))

	red := color.NRGBA{255, 0, 0, 255}
	black := color.NRGBA{0, 0, 0, 255}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			want := black
			if x < w/2 {
				want = red
			}
			if got := dc.ColorBuffer.NRGBAAt(x, y); got != want {
				t.Errorf("pixel at (%d, %d): got %v, want %v", x, y, got, want)
			}
		}
	}

	// stencil buffer must be unchanged by the second pass
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			want := uint8(0)
			if x < w/2 {
				want = 1
			}
			if got := dc.StencilBuffer[y*w+x]; got != want {
				t.Errorf("stencil at (%d, %d) after pass 2: got %d, want %d",
					x, y, got, want)
			}
		}
	}
}

type discardShader struct {
	*SolidColorShader
}

func (s discardShader) Fragment(v Vertex) Color {
	return Discard
}

func TestStencilDepthFailAndDiscard(t *testing.T) {
	const w, h = 4, 4
	dc := NewContext(w, h)

	// write a near depth value everywhere
	near := func(x, y float64) Vertex {
		return Vertex{Position: Vector{x, y, -1}}
	}
	dc.Shader = NewSolidColorShader(Identity(), White)
	dc.WriteColor = false
	dc.DrawTriangles([]*Triangle{
		NewTriangle(near(-1, -1), near(1, -1), near(1, 1)),
		NewTriangle(near(-1, -1), near(1, 1), near(-1, 1)),
	})

	// draw a farther quad: depth test fails, so StencilDepthFailOp applies
	dc.StencilTest = true
	dc.StencilFunc = StencilAlways
	dc.StencilRef = 3
	dc.StencilDepthFailOp = StencilReplace
	dc.StencilPassOp = StencilZero
	dc.DrawTriangles(ndcQuad(-1, -1, 1, 1))

	for i, got := range dc.StencilBuffer {
		if got != 3 {
			t.Fatalf("stencil at %d: got %d, want 3 (depth-fail op)", i, got)
		}
	}

	// discarded fragments must not modify the stencil buffer
	dc.StencilRef = 7
	dc.StencilDepthFailOp = StencilReplace
	dc.StencilPassOp = StencilReplace
	dc.Shader = discardShader{NewSolidColorShader(Identity(), White)}
	dc.DrawTriangles(ndcQuad(-1, -1, 1, 1))

	for i, got := range dc.StencilBuffer {
		if got != 3 {
			t.Fatalf("stencil at %d after discard: got %d, want 3", i, got)
		}
	}
}

func TestStencilDisabledMatchesLegacy(t *testing.T) {
	const w, h = 4, 4
	dc := NewContext(w, h)
	dc.Shader = NewSolidColorShader(Identity(), Color{1, 0, 0, 1})
	dc.DrawTriangles(ndcQuad(-1, -1, 1, 1))

	// stencil buffer untouched when the test is disabled
	for i, got := range dc.StencilBuffer {
		if got != 0 {
			t.Fatalf("stencil at %d: got %d, want 0", i, got)
		}
	}
	// every pixel drawn red
	red := color.NRGBA{255, 0, 0, 255}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if got := dc.ColorBuffer.NRGBAAt(x, y); got != red {
				t.Fatalf("pixel at (%d, %d): got %v, want %v", x, y, got, red)
			}
		}
	}
}
