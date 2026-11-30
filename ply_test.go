package fauxgl

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// rgbVertices is the canonical three-vertex test fixture: one pure red, one
// pure green and one pure blue vertex.
var rgbVertices = []struct {
	p        Vector
	r, g, b  uint8
	alpha    uint8
	hasAlpha bool
}{
	{Vector{0, 0, 0}, 255, 0, 0, 0, false},
	{Vector{1, 0, 0}, 0, 255, 0, 0, false},
	{Vector{0, 1, 0}, 0, 0, 255, 0, false},
}

func writeTestPLY(t *testing.T, name, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, []byte(content), 0644); err != nil {
		t.Fatalf("write %s: %v", name, err)
	}
	return path
}

const asciiRGBPLY = `ply
format ascii 1.0
element vertex 3
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
element face 1
property list uchar int vertex_indices
end_header
0 0 0 255 0 0
1 0 0 0 255 0
0 1 0 0 0 255
3 0 1 2
`

// Same data, but properties are declared in a different order, an unknown
// property is interleaved, and alpha is present. The parsed result must match
// the canonical fixture field for field.
const asciiReorderedPLY = `ply
format ascii 1.0
element vertex 3
property uchar blue
property float z
property uchar red
property float x
property uchar green
property int quality
property uchar alpha
property float y
element face 1
property list uchar int vertex_indices
end_header
0 0 255 0 0 7 128 0
0 0 0 1 255 9 200 0
255 0 0 0 0 1 64 1
3 0 1 2
`

const asciiFloatColorPLY = `ply
format ascii 1.0
element vertex 3
property float x
property float y
property float z
property float red
property float green
property float blue
element face 1
property list uchar int vertex_indices
end_header
0 0 0 1 0 0
1 0 0 0 1 0
0 1 0 0 0 1
3 0 1 2
`

const asciiNoColorPLY = `ply
format ascii 1.0
element vertex 3
property float x
property float y
property float z
element face 1
property list uchar int vertex_indices
end_header
0 0 0
1 0 0
0 1 0
3 0 1 2
`

const asciiTruncatedPLY = `ply
format ascii 1.0
element vertex 3
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
0 0 0 255 0 0
1 0 0 0 255
`

const asciiBadIndexPLY = `ply
format ascii 1.0
element vertex 1
property float x
property float y
property float z
element face 1
property list uchar int vertex_indices
end_header
0 0 0
3 0 9 1
`

func approxColor(t *testing.T, got, want Color, label string) {
	t.Helper()
	if math.Abs(got.R-want.R) > 1e-9 ||
		math.Abs(got.G-want.G) > 1e-9 ||
		math.Abs(got.B-want.B) > 1e-9 ||
		math.Abs(got.A-want.A) > 1e-9 {
		t.Errorf("%s = %v, want %v", label, got, want)
	}
}

func checkRGBTriangle(t *testing.T, mesh *Mesh) {
	t.Helper()
	checkRGBTriangleAlpha(t, mesh, 1)
}

func checkRGBTriangleAlpha(t *testing.T, mesh *Mesh, alpha float64) {
	t.Helper()
	if len(mesh.Triangles) != 1 {
		t.Fatalf("got %d triangles, want 1", len(mesh.Triangles))
	}
	tri := mesh.Triangles[0]
	// positions follow the face index order
	wantPositions := [3]Vector{rgbVertices[0].p, rgbVertices[1].p, rgbVertices[2].p}
	gotPositions := [3]Vector{tri.V1.Position, tri.V2.Position, tri.V3.Position}
	for i := range wantPositions {
		if gotPositions[i] != wantPositions[i] {
			t.Errorf("vertex %d position = %v, want %v", i, gotPositions[i], wantPositions[i])
		}
	}
	wantColors := [3]Color{
		{1, 0, 0, alpha},
		{0, 1, 0, alpha},
		{0, 0, 1, alpha},
	}
	approxColor(t, tri.V1.Color, wantColors[0], "V1.Color")
	approxColor(t, tri.V2.Color, wantColors[1], "V2.Color")
	approxColor(t, tri.V3.Color, wantColors[2], "V3.Color")
}

func TestLoadPLYAsciiRGB(t *testing.T) {
	mesh, err := LoadPLY(writeTestPLY(t, "rgb.ply", asciiRGBPLY))
	if err != nil {
		t.Fatalf("LoadPLY: %v", err)
	}
	checkRGBTriangle(t, mesh)
}

func TestLoadPLYAsciiReorderedProperties(t *testing.T) {
	mesh, err := LoadPLY(writeTestPLY(t, "reordered.ply", asciiReorderedPLY))
	if err != nil {
		t.Fatalf("LoadPLY: %v", err)
	}
	// the interleaved alpha channel must be carried through too
	tri := mesh.Triangles[0]
	approxColor(t, tri.V1.Color, Color{1, 0, 0, 128.0 / 255}, "V1.Color")
	approxColor(t, tri.V2.Color, Color{0, 1, 0, 200.0 / 255}, "V2.Color")
	approxColor(t, tri.V3.Color, Color{0, 0, 1, 64.0 / 255}, "V3.Color")
}

func TestLoadPLYAsciiFloatColor(t *testing.T) {
	mesh, err := LoadPLY(writeTestPLY(t, "float.ply", asciiFloatColorPLY))
	if err != nil {
		t.Fatalf("LoadPLY: %v", err)
	}
	checkRGBTriangle(t, mesh)
}

func TestLoadPLYAsciiNoColorKeepsDefault(t *testing.T) {
	mesh, err := LoadPLY(writeTestPLY(t, "nocolor.ply", asciiNoColorPLY))
	if err != nil {
		t.Fatalf("LoadPLY: %v", err)
	}
	if len(mesh.Triangles) != 1 {
		t.Fatalf("got %d triangles, want 1", len(mesh.Triangles))
	}
	for i, v := range []Vertex{mesh.Triangles[0].V1, mesh.Triangles[0].V2, mesh.Triangles[0].V3} {
		if v.Color != (Color{}) {
			t.Errorf("vertex %d color = %v, want zero value default", i, v.Color)
		}
	}
}

func TestLoadPLYAsciiTruncated(t *testing.T) {
	if _, err := LoadPLY(writeTestPLY(t, "truncated.ply", asciiTruncatedPLY)); err == nil {
		t.Fatal("expected error for truncated PLY, got nil")
	}
}

func TestLoadPLYAsciiOutOfRangeIndex(t *testing.T) {
	if _, err := LoadPLY(writeTestPLY(t, "badindex.ply", asciiBadIndexPLY)); err == nil {
		t.Fatal("expected error for out-of-range face index, got nil")
	}
}

// binaryPLY builds an in-memory binary PLY. colorType is "uchar" or "float";
// reorder swaps the property declaration and data order.
func binaryPLY(t *testing.T, name, format string, order binary.ByteOrder, colorType string, reorder bool) string {
	t.Helper()
	header := "ply\nformat " + format + " 1.0\n"
	if !reorder {
		header += "element vertex 3\n" +
			"property float x\nproperty float y\nproperty float z\n" +
			"property " + colorType + " red\n" +
			"property " + colorType + " green\n" +
			"property " + colorType + " blue\n"
	} else {
		header += "element vertex 3\n" +
			"property " + colorType + " blue\n" +
			"property float z\n" +
			"property " + colorType + " red\n" +
			"property float x\n" +
			"property " + colorType + " green\n" +
			"property float y\n" +
			"property int quality\n"
	}
	header += "element face 1\nproperty list uchar int vertex_indices\nend_header\n"

	buf := make([]byte, 0, 256)
	buf = append(buf, header...)
	writeFloat := func(v float32) {
		b := make([]byte, 4)
		order.PutUint32(b, math.Float32bits(v))
		buf = append(buf, b...)
	}
	writeInt := func(v int32) {
		b := make([]byte, 4)
		order.PutUint32(b, uint32(v))
		buf = append(buf, b...)
	}
	writeColor := func(v float32) {
		if colorType == "uchar" {
			buf = append(buf, byte(v))
		} else {
			writeFloat(v)
		}
	}
	rgb := [3][3]float32{{255, 0, 0}, {0, 255, 0}, {0, 0, 255}}
	if colorType == "float" {
		rgb = [3][3]float32{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}
	}
	pos := [3][3]float32{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
	for i := 0; i < 3; i++ {
		if !reorder {
			writeFloat(pos[i][0])
			writeFloat(pos[i][1])
			writeFloat(pos[i][2])
			writeColor(rgb[i][0])
			writeColor(rgb[i][1])
			writeColor(rgb[i][2])
		} else {
			writeColor(rgb[i][2])  // blue
			writeFloat(pos[i][2])  // z
			writeColor(rgb[i][0])  // red
			writeFloat(pos[i][0])  // x
			writeColor(rgb[i][1])  // green
			writeFloat(pos[i][1])  // y
			writeInt(int32(i + 1)) // unknown quality property
		}
	}
	buf = append(buf, 3) // list count (uchar)
	writeInt(0)
	writeInt(1)
	writeInt(2)

	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, buf, 0644); err != nil {
		t.Fatalf("write %s: %v", name, err)
	}
	return path
}

func TestLoadPLYBinaryRGB(t *testing.T) {
	cases := []struct {
		name   string
		format string
		order  binary.ByteOrder
	}{
		{"little-endian", "binary_little_endian", binary.LittleEndian},
		{"big-endian", "binary_big_endian", binary.BigEndian},
	}
	for _, tc := range cases {
		for _, colorType := range []string{"uchar", "float"} {
			t.Run(tc.name+"-"+colorType, func(t *testing.T) {
				path := binaryPLY(t, "rgb.ply", tc.format, tc.order, colorType, false)
				mesh, err := LoadPLY(path)
				if err != nil {
					t.Fatalf("LoadPLY: %v", err)
				}
				checkRGBTriangle(t, mesh)
			})
			t.Run(tc.name+"-"+colorType+"-reordered", func(t *testing.T) {
				path := binaryPLY(t, "rgb.ply", tc.format, tc.order, colorType, true)
				mesh, err := LoadPLY(path)
				if err != nil {
					t.Fatalf("LoadPLY: %v", err)
				}
				checkRGBTriangle(t, mesh)
			})
		}
	}
}

func TestLoadPLYBinaryTruncated(t *testing.T) {
	path := binaryPLY(t, "truncated.ply", "binary_little_endian", binary.LittleEndian, "uchar", false)
	// chop off the final face index
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(path, info.Size()-3); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadPLY(path); err == nil {
		t.Fatal("expected error for truncated binary PLY, got nil")
	}
}

func TestLoadPLYBinaryOutOfRangeIndex(t *testing.T) {
	header := "ply\nformat binary_little_endian 1.0\n" +
		"element vertex 1\nproperty float x\nproperty float y\nproperty float z\n" +
		"element face 1\nproperty list uchar int vertex_indices\nend_header\n"
	buf := []byte(header)
	b := make([]byte, 4)
	binary.LittleEndian.PutUint32(b, math.Float32bits(0))
	buf = append(buf, b...)
	buf = append(buf, b...)
	buf = append(buf, b...)
	buf = append(buf, 3)
	for _, v := range []int32{0, 9, 1} {
		binary.LittleEndian.PutUint32(b, uint32(v))
		buf = append(buf, b...)
	}
	path := filepath.Join(t.TempDir(), "badindex.ply")
	if err := os.WriteFile(path, buf, 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadPLY(path); err == nil {
		t.Fatal("expected error for out-of-range face index, got nil")
	}
}

// Two faces share a vertex; the shared vertex color must reach every triangle
// that references it instead of being copied once and lost.
func TestLoadPLYSharedVertices(t *testing.T) {
	content := `ply
format ascii 1.0
element vertex 4
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
element face 2
property list uchar int vertex_indices
end_header
0 0 0 255 0 0
1 0 0 0 255 0
0 1 0 0 0 255
1 1 0 255 255 0
3 0 1 2
3 1 3 2
`
	mesh, err := LoadPLY(writeTestPLY(t, "shared.ply", content))
	if err != nil {
		t.Fatalf("LoadPLY: %v", err)
	}
	if len(mesh.Triangles) != 2 {
		t.Fatalf("got %d triangles, want 2", len(mesh.Triangles))
	}
	first := mesh.Triangles[0]
	second := mesh.Triangles[1]
	approxColor(t, first.V1.Color, Color{1, 0, 0, 1}, "t0.V1.Color")
	approxColor(t, second.V1.Color, Color{0, 1, 0, 1}, "t1.V1.Color")
	approxColor(t, second.V3.Color, Color{0, 0, 1, 1}, "t1.V3.Color")
	// vertex 2 (blue) is shared across both faces
	approxColor(t, first.V3.Color, second.V3.Color, "shared vertex color")
}

// ushort channels normalize against 65535, not 255.
func TestLoadPLYAsciiUshortColor(t *testing.T) {
	content := `ply
format ascii 1.0
element vertex 3
property float x
property float y
property float z
property ushort red
property ushort green
property ushort blue
element face 1
property list uchar int vertex_indices
end_header
0 0 0 65535 0 0
1 0 0 0 65535 0
0 1 0 0 0 65535
3 0 1 2
`
	mesh, err := LoadPLY(writeTestPLY(t, "ushort.ply", content))
	if err != nil {
		t.Fatalf("LoadPLY: %v", err)
	}
	checkRGBTriangle(t, mesh)
}

// Explicit alpha in a binary PLY must be carried to every triangle vertex.
func TestLoadPLYBinaryAlpha(t *testing.T) {
	header := "ply\nformat binary_little_endian 1.0\n" +
		"element vertex 3\n" +
		"property float x\nproperty float y\nproperty float z\n" +
		"property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\n" +
		"element face 1\nproperty list uchar int vertex_indices\nend_header\n"
	buf := []byte(header)
	f32 := func(v float32) {
		b := make([]byte, 4)
		binary.LittleEndian.PutUint32(b, math.Float32bits(v))
		buf = append(buf, b...)
	}
	positions := [3][3]float32{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}
	colors := [3][4]byte{{255, 0, 0, 10}, {0, 255, 0, 20}, {0, 0, 255, 30}}
	for i := range positions {
		f32(positions[i][0])
		f32(positions[i][1])
		f32(positions[i][2])
		buf = append(buf, colors[i][:]...)
	}
	buf = append(buf, 3)
	i32 := func(v int32) {
		b := make([]byte, 4)
		binary.LittleEndian.PutUint32(b, uint32(v))
		buf = append(buf, b...)
	}
	i32(0)
	i32(1)
	i32(2)
	path := filepath.Join(t.TempDir(), "alpha.ply")
	if err := os.WriteFile(path, buf, 0644); err != nil {
		t.Fatal(err)
	}
	mesh, err := LoadPLY(path)
	if err != nil {
		t.Fatalf("LoadPLY: %v", err)
	}
	tri := mesh.Triangles[0]
	approxColor(t, tri.V1.Color, Color{1, 0, 0, 10.0 / 255}, "V1.Color")
	approxColor(t, tri.V2.Color, Color{0, 1, 0, 20.0 / 255}, "V2.Color")
	approxColor(t, tri.V3.Color, Color{0, 0, 1, 30.0 / 255}, "V3.Color")
}

// Reordering property declarations must not change the parsed triangle: the
// canonical ASCII file and the reordered ASCII/binary files must all produce
// identical vertex colors.
func TestLoadPLYReorderedMatchesCanonical(t *testing.T) {
	canonical, err := LoadPLY(writeTestPLY(t, "canonical.ply", asciiRGBPLY))
	if err != nil {
		t.Fatalf("LoadPLY canonical: %v", err)
	}
	asciiReordered, err := LoadPLY(writeTestPLY(t, "ascii-reordered.ply", asciiReorderedPLY))
	if err != nil {
		t.Fatalf("LoadPLY ascii reordered: %v", err)
	}
	binReordered, err := LoadPLY(binaryPLY(t, "bin.ply", "binary_big_endian", binary.BigEndian, "uchar", true))
	if err != nil {
		t.Fatalf("LoadPLY binary reordered: %v", err)
	}
	for i, got := range []*Mesh{asciiReordered, binReordered} {
		a := canonical.Triangles[0]
		b := got.Triangles[0]
		for j, pair := range [][2]Color{
			{a.V1.Color, b.V1.Color},
			{a.V2.Color, b.V2.Color},
			{a.V3.Color, b.V3.Color},
		} {
			// reordered fixtures carry explicit alpha; compare RGB only
			if pair[1].R != pair[0].R || pair[1].G != pair[0].G || pair[1].B != pair[0].B {
				t.Errorf("mesh %d vertex %d RGB = %v, want %v (canonical)", i, j, pair[1], pair[0])
			}
		}
	}
}
