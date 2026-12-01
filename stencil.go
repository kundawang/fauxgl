package fauxgl

// StencilFunc is the comparison function used for stencil testing.
// The stored buffer value and the reference value are both masked
// with Context.StencilMask before comparison.
type StencilFunc int

const (
	StencilNever StencilFunc = iota
	StencilLess
	StencilLessEqual
	StencilEqual
	StencilNotEqual
	StencilGreaterEqual
	StencilGreater
	StencilAlways
)

// Test reports whether a fragment with the given masked reference and
// stored stencil values passes the stencil test.
func (f StencilFunc) Test(ref, stored uint8) bool {
	switch f {
	case StencilNever:
		return false
	case StencilLess:
		return ref < stored
	case StencilLessEqual:
		return ref <= stored
	case StencilEqual:
		return ref == stored
	case StencilNotEqual:
		return ref != stored
	case StencilGreaterEqual:
		return ref >= stored
	case StencilGreater:
		return ref > stored
	case StencilAlways:
		return true
	}
	return false
}

// StencilOp is the operation applied to the stored stencil value.
type StencilOp int

const (
	StencilKeep StencilOp = iota
	StencilZero
	StencilReplace
	StencilIncrement
	StencilDecrement
	StencilIncrementWrap
	StencilDecrementWrap
	StencilInvert
)

// Apply computes the new stencil value from the stored value and the
// (unmasked) reference value.
func (op StencilOp) Apply(stored, ref uint8) uint8 {
	switch op {
	case StencilKeep:
		return stored
	case StencilZero:
		return 0
	case StencilReplace:
		return ref
	case StencilIncrement:
		if stored < 0xff {
			return stored + 1
		}
		return stored
	case StencilDecrement:
		if stored > 0 {
			return stored - 1
		}
		return stored
	case StencilIncrementWrap:
		return stored + 1
	case StencilDecrementWrap:
		return stored - 1
	case StencilInvert:
		return ^stored
	}
	return stored
}
