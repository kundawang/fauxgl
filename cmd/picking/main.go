// Command picking renders a scene of three solid-color parts and prints the
// primitive ID that is visible under a handful of screen coordinates. It
// demonstrates that the ID of the nearest part is resolved independently of
// the colors, which are deliberately identical.
package main

import (
	"fmt"
	"image"

	. "github.com/fogleman/fauxgl"
)

const (
	width  = 400
	height = 400
)

func main() {
	// Two same-colored plates at different depths plus a third part beside
	// them. The IDs are stable and chosen by the caller. The camera sits at
	// negative Z looking toward +Z, so the near plate is at the more negative
	// world Z. It is smaller so the far plate remains pickable around it.
	near := NewPlane()
	near.Transform(Scale(V(0.5, 0.5, 0.5)).Translate(V(0, 0, -0.4)))
	near.ID = 100

	far := NewPlane()
	far.Transform(Translate(V(0, 0, 0.4)))
	far.ID = 200

	side := NewPlane()
	side.Transform(Translate(V(1.2, 0, 0)))
	side.ID = 300

	mesh := NewEmptyMesh()
	mesh.Add(near)
	mesh.Add(far)
	mesh.Add(side)

	dc := NewContext(width, height)
	dc.ClearColorBufferWith(Black)
	// Planes are single-sided; this example only cares about which primitive
	// is visible, so keep both windings.
	dc.Cull = CullNone

	eye := V(0, 0, -3)
	matrix := LookAt(eye, V(0, 0, 0), V(0, 1, 0)).Perspective(30, 1, 1, 10)
	shader := NewSolidColorShader(matrix, HexColor("#ffffff"))
	dc.Shader = shader

	// Draw the near plate first to prove draw order does not decide the pick.
	dc.DrawMesh(near)
	dc.DrawMesh(side)
	dc.DrawMesh(far)

	fmt.Println("image:", dc.Image().Bounds().Size())

	// The center is covered by both plates; the nearer one (100) must win
	// even though the far plate was drawn last. A point near the far plate's
	// border only hits the far plate (200), and a point on the left edge only
	// hits the side part (300).
	for _, p := range []image.Point{
		{X: 128, Y: 128},
		{X: 92, Y: 92},
		{X: 0, Y: 76},
		{X: -10, Y: -10},
	} {
		id, depth, hit := dc.Pick(p.X, p.Y)
		fmt.Printf("pick(%d, %d) id=%d depth=%v hit=%v\n", p.X, p.Y, id, depth, hit)
	}
}
