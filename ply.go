package fauxgl

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"os"
	"strconv"
	"strings"
)

type plyFormat int

const (
	_ plyFormat = iota
	plyAscii
	plyBinaryLittleEndian
	plyBinaryBigEndian
)

var plyFormatMapping = map[string]plyFormat{
	"ascii":                plyAscii,
	"binary_little_endian": plyBinaryLittleEndian,
	"binary_big_endian":    plyBinaryBigEndian,
}

type plyDataType int

const (
	plyNone plyDataType = iota
	plyInt8
	plyUint8
	plyInt16
	plyUint16
	plyInt32
	plyUint32
	plyFloat32
	plyFloat64
)

var plyDataTypeMapping = map[string]plyDataType{
	"char":    plyInt8,
	"uchar":   plyUint8,
	"short":   plyInt16,
	"ushort":  plyUint16,
	"int":     plyInt32,
	"uint":    plyUint32,
	"float":   plyFloat32,
	"double":  plyFloat64,
	"int8":    plyInt8,
	"uint8":   plyUint8,
	"int16":   plyInt16,
	"uint16":  plyUint16,
	"int32":   plyInt32,
	"uint32":  plyUint32,
	"float32": plyFloat32,
	"float64": plyFloat64,
}

type plyProperty struct {
	name      string
	countType plyDataType
	dataType  plyDataType
}

type plyElement struct {
	name       string
	count      int
	properties []plyProperty
}

// plyVertex holds the per-vertex data accumulated while reading a PLY file.
type plyVertex struct {
	position Vector
	color    Color
	hasColor bool
	hasAlpha bool
}

func LoadPLY(path string) (*Mesh, error) {
	// open file
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	// read header
	reader := bufio.NewReader(file)
	var elements []plyElement
	var element *plyElement
	format := plyAscii
	headerSize := 0
	for {
		line, err := reader.ReadString('\n')
		if err != nil {
			return nil, err
		}
		headerSize += len(line)
		f := strings.Fields(line)
		if len(f) == 0 {
			continue
		}
		switch f[0] {
		case "format":
			if len(f) < 2 {
				return nil, fmt.Errorf("ply: malformed format declaration")
			}
			form, ok := plyFormatMapping[f[1]]
			if !ok {
				return nil, fmt.Errorf("ply: unsupported format: %s", f[1])
			}
			format = form
		case "element":
			if len(f) < 3 {
				return nil, fmt.Errorf("ply: malformed element declaration: %q", line)
			}
			if element != nil {
				elements = append(elements, *element)
			}
			count, err := strconv.ParseInt(f[2], 10, 64)
			if err != nil || count < 0 {
				return nil, fmt.Errorf("ply: invalid element count: %q", f[2])
			}
			element = &plyElement{name: f[1], count: int(count)}
		case "property":
			if element == nil {
				return nil, fmt.Errorf("ply: property declared before any element")
			}
			property, err := parsePLYProperty(f)
			if err != nil {
				return nil, err
			}
			element.properties = append(element.properties, property)
		case "end_header":
			if element != nil {
				elements = append(elements, *element)
			}
			goto headerDone
		}
	}
headerDone:

	file.Seek(int64(headerSize), 0)

	switch format {
	case plyBinaryBigEndian:
		return loadPlyBinary(file, elements, binary.BigEndian)
	case plyBinaryLittleEndian:
		return loadPlyBinary(file, elements, binary.LittleEndian)
	default:
		return loadPlyAscii(file, elements)
	}
}

func parsePLYProperty(f []string) (plyProperty, error) {
	if len(f) >= 5 && f[1] == "list" {
		countType, ok := plyDataTypeMapping[f[2]]
		if !ok || countType == plyNone {
			return plyProperty{}, fmt.Errorf("ply: unknown list count type: %s", f[2])
		}
		dataType, ok := plyDataTypeMapping[f[3]]
		if !ok || dataType == plyNone {
			return plyProperty{}, fmt.Errorf("ply: unknown list data type: %s", f[3])
		}
		return plyProperty{f[4], countType, dataType}, nil
	}
	if len(f) < 3 {
		return plyProperty{}, fmt.Errorf("ply: malformed property declaration: %q", strings.Join(f, " "))
	}
	dataType, ok := plyDataTypeMapping[f[1]]
	if !ok || dataType == plyNone {
		return plyProperty{}, fmt.Errorf("ply: unknown property data type: %s", f[1])
	}
	return plyProperty{f[2], plyNone, dataType}, nil
}

// plyColorComponent normalizes a scalar value read from a PLY color channel.
// Integer channels are scaled by the full range of their type; floating point
// channels are clamped to [0, 1].
func plyColorComponent(value float64, dataType plyDataType) float64 {
	switch dataType {
	case plyInt8:
		return Clamp((value+128)/255, 0, 1)
	case plyUint8:
		return value / 255
	case plyInt16:
		return Clamp((value+32768)/65535, 0, 1)
	case plyUint16:
		return value / 65535
	case plyInt32:
		return Clamp((value+2147483648)/4294967295, 0, 1)
	case plyUint32:
		return value / 4294967295
	default:
		return Clamp(value, 0, 1)
	}
}

// applyPLYColor finalizes a vertex color once all vertex properties have been
// consumed. A color is only applied when red, green and blue are all present;
// otherwise the vertex keeps the zero-valued default, matching the behavior of
// colorless PLY files. Missing alpha defaults to 1.
func applyPLYColor(v *plyVertex) {
	if !v.hasColor {
		return
	}
	if !v.hasAlpha {
		v.color.A = 1
	}
}

// addPLYTriangles fans an n-gon described by vertex indices out into triangles,
// copying positions and per-vertex colors along with the indices.
func addPLYTriangles(triangles []*Triangle, vertexes []plyVertex, indices []int) []*Triangle {
	for i := 1; i+1 < len(indices); i++ {
		v1 := vertexes[indices[0]]
		v2 := vertexes[indices[i]]
		v3 := vertexes[indices[i+1]]
		t := Triangle{}
		t.V1.Position = v1.position
		t.V2.Position = v2.position
		t.V3.Position = v3.position
		if v1.hasColor {
			t.V1.Color = v1.color
		}
		if v2.hasColor {
			t.V2.Color = v2.color
		}
		if v3.hasColor {
			t.V3.Color = v3.color
		}
		t.FixNormals()
		triangles = append(triangles, &t)
	}
	return triangles
}

func checkPLYIndex(index, vertexCount int) error {
	if index < 0 || index >= vertexCount {
		return fmt.Errorf("ply: face index %d out of range [0, %d)", index, vertexCount)
	}
	return nil
}

func loadPlyAscii(file *os.File, elements []plyElement) (*Mesh, error) {
	scanner := bufio.NewScanner(file)
	// PLY lines (notably long polygon faces) can exceed the 64 KiB default.
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	var vertexes []plyVertex
	var triangles []*Triangle
	for _, element := range elements {
		for i := 0; i < element.count; i++ {
			if !scanner.Scan() {
				if err := scanner.Err(); err != nil {
					return nil, err
				}
				return nil, fmt.Errorf("ply: unexpected end of file while reading %s elements", element.name)
			}
			f := strings.Fields(scanner.Text())
			fi := 0
			var vertex plyVertex
			var indices []int
			for _, property := range element.properties {
				if property.countType != plyNone {
					if fi >= len(f) {
						return nil, fmt.Errorf("ply: truncated %s list count", property.name)
					}
					count, err := strconv.Atoi(f[fi])
					if err != nil {
						return nil, fmt.Errorf("ply: invalid list count %q: %w", f[fi], err)
					}
					fi++
					if count < 0 || fi+count > len(f) {
						return nil, fmt.Errorf("ply: truncated %s list: want %d values, have %d", property.name, count, len(f)-fi)
					}
					if (property.name == "vertex_indices" || property.name == "vertex_index") && element.name == "face" {
						indices = make([]int, 0, count)
						for j := 0; j < count; j++ {
							value, err := strconv.Atoi(f[fi+j])
							if err != nil {
								return nil, fmt.Errorf("ply: invalid face index %q: %w", f[fi+j], err)
							}
							if err := checkPLYIndex(value, len(vertexes)); err != nil {
								return nil, err
							}
							indices = append(indices, value)
						}
					}
					fi += count
					continue
				}
				if fi >= len(f) {
					return nil, fmt.Errorf("ply: truncated %s element, missing property %s", element.name, property.name)
				}
				token := f[fi]
				fi++
				if element.name != "vertex" {
					continue
				}
				switch property.name {
				case "x", "y", "z":
					value, err := strconv.ParseFloat(token, 64)
					if err != nil {
						return nil, fmt.Errorf("ply: invalid %s value %q: %w", property.name, token, err)
					}
					switch property.name {
					case "x":
						vertex.position.X = value
					case "y":
						vertex.position.Y = value
					case "z":
						vertex.position.Z = value
					}
				case "red", "green", "blue", "alpha":
					value, err := plyAsciiValue(token, property.dataType)
					if err != nil {
						return nil, fmt.Errorf("ply: invalid %s value %q: %w", property.name, token, err)
					}
					c := plyColorComponent(value, property.dataType)
					switch property.name {
					case "red":
						vertex.color.R = c
						vertex.hasColor = true
					case "green":
						vertex.color.G = c
						vertex.hasColor = true
					case "blue":
						vertex.color.B = c
						vertex.hasColor = true
					case "alpha":
						vertex.color.A = c
						vertex.hasAlpha = true
					}
				}
			}
			if fi < len(f) {
				return nil, fmt.Errorf("ply: %d unexpected trailing value(s) in %s element", len(f)-fi, element.name)
			}
			switch element.name {
			case "vertex":
				applyPLYColor(&vertex)
				vertexes = append(vertexes, vertex)
			case "face":
				if len(indices) < 3 {
					return nil, fmt.Errorf("ply: face must reference at least 3 vertices, got %d", len(indices))
				}
				triangles = addPLYTriangles(triangles, vertexes, indices)
			}
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	return NewTriangleMesh(triangles), nil
}

// plyAsciiValue parses an ASCII scalar using the property's declared type so
// integer channels are not silently interpreted as floating point.
func plyAsciiValue(token string, dataType plyDataType) (float64, error) {
	switch dataType {
	case plyFloat32, plyFloat64:
		value, err := strconv.ParseFloat(token, 64)
		return value, err
	default:
		value, err := strconv.ParseInt(token, 10, 64)
		return float64(value), err
	}
}

func loadPlyBinary(file *os.File, elements []plyElement, order binary.ByteOrder) (*Mesh, error) {
	var vertexes []plyVertex
	var triangles []*Triangle
	for _, element := range elements {
		for i := 0; i < element.count; i++ {
			var vertex plyVertex
			var indices []int
			for _, property := range element.properties {
				if property.countType == plyNone {
					value, err := readPlyFloat(file, order, property.dataType)
					if err != nil {
						return nil, err
					}
					if element.name != "vertex" {
						continue
					}
					switch property.name {
					case "x":
						vertex.position.X = value
					case "y":
						vertex.position.Y = value
					case "z":
						vertex.position.Z = value
					case "red":
						vertex.color.R = plyColorComponent(value, property.dataType)
						vertex.hasColor = true
					case "green":
						vertex.color.G = plyColorComponent(value, property.dataType)
						vertex.hasColor = true
					case "blue":
						vertex.color.B = plyColorComponent(value, property.dataType)
						vertex.hasColor = true
					case "alpha":
						vertex.color.A = plyColorComponent(value, property.dataType)
						vertex.hasAlpha = true
					}
					continue
				}
				count, err := readPlyInt(file, order, property.countType)
				if err != nil {
					return nil, err
				}
				if count < 0 {
					return nil, fmt.Errorf("ply: negative list count %d for %s", count, property.name)
				}
				isFaceIndex := (property.name == "vertex_indices" || property.name == "vertex_index") && element.name == "face"
				if isFaceIndex {
					indices = make([]int, 0, count)
				}
				for j := 0; j < count; j++ {
					value, err := readPlyInt(file, order, property.dataType)
					if err != nil {
						return nil, err
					}
					if isFaceIndex {
						if err := checkPLYIndex(value, len(vertexes)); err != nil {
							return nil, err
						}
						indices = append(indices, value)
					}
				}
			}
			switch element.name {
			case "vertex":
				applyPLYColor(&vertex)
				vertexes = append(vertexes, vertex)
			case "face":
				if len(indices) < 3 {
					return nil, fmt.Errorf("ply: face must reference at least 3 vertices, got %d", len(indices))
				}
				triangles = addPLYTriangles(triangles, vertexes, indices)
			}
		}
	}
	return NewTriangleMesh(triangles), nil
}

func readPlyInt(file *os.File, order binary.ByteOrder, dataType plyDataType) (int, error) {
	value, err := readPlyFloat(file, order, dataType)
	return int(value), err
}

func readPlyFloat(file *os.File, order binary.ByteOrder, dataType plyDataType) (float64, error) {
	switch dataType {
	case plyInt8:
		var value int8
		err := binary.Read(file, order, &value)
		return float64(value), err
	case plyUint8:
		var value uint8
		err := binary.Read(file, order, &value)
		return float64(value), err
	case plyInt16:
		var value int16
		err := binary.Read(file, order, &value)
		return float64(value), err
	case plyUint16:
		var value uint16
		err := binary.Read(file, order, &value)
		return float64(value), err
	case plyInt32:
		var value int32
		err := binary.Read(file, order, &value)
		return float64(value), err
	case plyUint32:
		var value uint32
		err := binary.Read(file, order, &value)
		return float64(value), err
	case plyFloat32:
		var value float32
		err := binary.Read(file, order, &value)
		return float64(value), err
	case plyFloat64:
		var value float64
		err := binary.Read(file, order, &value)
		return value, err
	default:
		return 0, fmt.Errorf("ply: unknown binary data type %d", dataType)
	}
}
